"""Band-network satin and radial satin: the two constructions a digitizer uses for the parts of Indian
kurti/blouse work that a flat fill turns into a "graphic".

* Band networks: borders, rings, spokes, scalloped outlines and curved bands (e.g. the dark border round a
  flower and the dividers between its petals, a neckline band). The shape is thin everywhere but is not a
  simple column: it has holes (rings) and/or junctions (spokes meeting a ring). We split its centre line
  (skeleton) into branches and stitch a satin column along each branch, perpendicular to the branch at every
  point, so the stitches turn with the border the way a digitizer would place them.

* Radial satin: round flower heads/rosettes. Stitches point at the centre (or at the centre hole / mirror), with
  long-short staggering at the inner edge so needle holes do not pile up there.

Both are geometric constructions from the outline; they make no claim about how a particular machine sews them.
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

_K8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)
_INFO_CACHE: "OrderedDict[bytes, dict]" = OrderedDict()


def _largest(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    return geom if geom.geom_type == "Polygon" else None


def _smooth(pts: np.ndarray, win: int, closed: bool) -> np.ndarray:
    if win < 3 or len(pts) <= win:
        return pts
    k = np.ones(win) / win
    mode = "wrap" if closed else "edge"
    out = np.column_stack([np.convolve(np.pad(pts[:, i], win // 2, mode=mode), k, mode="valid") for i in (0, 1)])
    if not closed:
        out[0], out[-1] = pts[0], pts[-1]
    return out


def _resample(pts: np.ndarray, step: float, closed: bool) -> np.ndarray:
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < 1e-6:
        return pts[:1]
    n = max(2, int(round(cum[-1] / step)))
    s = np.linspace(0, cum[-1], n + 1)
    if closed:
        s = s[:-1]
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _tangents(pts: np.ndarray, k: int, closed: bool) -> np.ndarray:
    n = len(pts)
    idx = np.arange(n)
    if closed:
        a, b = pts[(idx - k) % n], pts[(idx + k) % n]
    else:
        a, b = pts[np.maximum(idx - k, 0)], pts[np.minimum(idx + k, n - 1)]
    t = b - a
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------- raster + skeleton
class _Raster:
    def __init__(self, poly: Polygon, res: float):
        self.res = res
        self.pad = 3
        minx, miny, maxx, maxy = poly.bounds
        self.minx, self.miny = minx, miny
        W = int(math.ceil((maxx - minx) / res)) + 2 * self.pad + 1
        H = int(math.ceil((maxy - miny) / res)) + 2 * self.pad + 1
        self.mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(self.mask, [self.px(poly.exterior.coords)], 1)
        for r in poly.interiors:
            cv2.fillPoly(self.mask, [self.px(r.coords)], 0)

    def px(self, coords) -> np.ndarray:
        c = np.asarray(coords, float)[:, :2]
        return np.round((c - [self.minx, self.miny]) / self.res + self.pad).astype(np.int32)

    def mm(self, yx: np.ndarray) -> np.ndarray:
        yx = np.asarray(yx, float)
        return np.column_stack([(yx[:, 1] - self.pad) * self.res + self.minx, (yx[:, 0] - self.pad) * self.res + self.miny])


def _skeleton(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize
    return skeletonize(mask > 0).astype(np.uint8)


def _order_branch(pix: set) -> Tuple[List[Tuple[int, int]], bool]:
    """Order the pixels of one skeleton branch by walking it (4-neighbours first, so staircase corners are kept)."""
    def nbrs(p):
        y, x = p
        out = [(y + dy, x + dx) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (y + dy, x + dx) in pix]
        out += [(y + dy, x + dx) for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)) if (y + dy, x + dx) in pix]
        return out

    ends = [p for p in pix if len(nbrs(p)) <= 1]
    closed = not ends
    start = min(ends) if ends else min(pix)
    path, seen, cur = [start], {start}, start
    while True:
        nxt = None
        for q in nbrs(cur):
            if q not in seen:
                nxt = q
                break
        if nxt is None:
            break
        cur = nxt
        path.append(cur)
        seen.add(cur)
    if not closed and len(path) < 0.7 * len(pix):  # odd pixel clusters: fall back to the farthest pixel pair
        far = max(pix, key=lambda q: (q[0] - start[0]) ** 2 + (q[1] - start[1]) ** 2)
        path = [start, far]
    return path, closed and len(path) >= 0.8 * len(pix)


def _centres(mask: np.ndarray, lab: np.ndarray, n: int) -> List[np.ndarray]:
    ys, xs = np.nonzero(mask)
    ids = lab[ys, xs]
    cnt = np.bincount(ids, minlength=n + 1).astype(float)
    cy = np.bincount(ids, weights=ys, minlength=n + 1) / np.maximum(cnt, 1)
    cx = np.bincount(ids, weights=xs, minlength=n + 1) / np.maximum(cnt, 1)
    return [np.array([cy[i], cx[i]]) for i in range(1, n + 1)]


def _graph(sk: np.ndarray):
    """Split a 1-px skeleton into branches between junctions. Returns (node_centres_yx, branches)."""
    nb = ndi.convolve(sk, _K8, mode="constant") * sk
    junc = (nb >= 3) & (sk > 0)
    jl, nj = ndi.label(junc, structure=np.ones((3, 3)))
    nodes = _centres(junc, jl, nj) if nj else []
    jd = ndi.grey_dilation(jl, size=(3, 3))
    rest = (sk > 0) & ~junc
    el, ne = ndi.label(rest, structure=np.ones((3, 3)))
    branches = []
    for i, sl in enumerate(ndi.find_objects(el), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(el[sl] == i)
        pix = set(zip((ys + sl[0].start).tolist(), (xs + sl[1].start).tolist()))
        path, closed = _order_branch(pix)
        if len(path) < 2 and not closed and nj == 0:
            continue
        a = int(jd[path[0]]) - 1
        b = int(jd[path[-1]]) - 1
        if closed:
            a = b = -1
        branches.append({"px": np.array(path), "ends": (a, b), "closed": closed})
    return nodes, branches


def _prune(sk: np.ndarray, dt: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Remove short spurs (skeleton artefacts of bumps in the outline), vectorised: a spur is a junction-free piece
    with exactly one end pixel that touches a junction and is shorter than ~1.6x the local half width."""
    for _ in range(rounds):
        nb = ndi.convolve(sk, _K8, mode="constant") * sk
        junc = (nb >= 3) & (sk > 0)
        if not junc.any():
            break
        rest = (sk > 0) & ~junc
        el, ne = ndi.label(rest, structure=np.ones((3, 3)))
        if ne == 0:
            break
        idx = np.arange(1, ne + 1)
        size = ndi.sum_labels(np.ones_like(el), el, idx)
        ends = ndi.sum_labels(((nb == 1) & rest).astype(np.int32), el, idx)
        touch = ndi.sum_labels(ndi.binary_dilation(junc, structure=np.ones((3, 3))) & rest, el, idx)
        rmax = ndi.maximum(dt, el, idx)
        spur = (ends >= 1) & (touch >= 1) & (size < 1.6 * np.asarray(rmax) + 3)
        if not spur.any():
            break
        kill = np.zeros(ne + 1, bool)
        kill[1:] = spur
        sk = sk.copy()
        sk[kill[el]] = 0
    return sk


def band_info(geom) -> Optional[dict]:
    """Analyse a closed shape as a network of bands. Cached by geometry."""
    poly = _largest(geom)
    if poly is None or poly.area < 0.5:
        return None
    key = shapely.to_wkb(poly) if hasattr(shapely, "to_wkb") else poly.wkb
    hit = _INFO_CACHE.get(key)
    if hit is not None:
        _INFO_CACHE.move_to_end(key)
        return hit
    mw = 2 * poly.area / max(poly.length, 1e-6)
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny)
    res = float(np.clip(max(mw / 7.0, span / 600.0), 0.02, 0.6))  # ~7 px across the band, <= 600 px across the shape
    R = _Raster(poly, res)
    dt = cv2.distanceTransform(R.mask, cv2.DIST_L2, 5)
    sk = _prune(_skeleton(R.mask), dt)
    nodes, branches = _graph(sk)
    ys, xs = np.nonzero(sk)
    if len(ys) < 3:
        info = {"isBand": False}
    else:
        widths = np.maximum(2 * dt[ys, xs] - 1.0, 1.0) * res  # DT counts from pixel centres: remove the half-pixel bias
        w_med, w_p90 = float(np.median(widths)), float(np.percentile(widths, 90))
        length = len(ys) * res * 1.06  # 8-connected pixel chains are ~6 % longer than they count
        loops = sum(1 for b in branches if b["closed"]) + len(poly.interiors)
        is_band = bool(w_med <= 8.0 and w_p90 <= max(2.4 * w_med, w_med + 1.5) and length >= 4.0 * w_med)
        info = {"isBand": is_band, "wMed": round(w_med, 2), "wP90": round(w_p90, 2), "length": round(length, 1),
                "branches": len(branches), "junctions": len(nodes), "holes": len(poly.interiors), "loops": loops,
                "_poly": poly, "_raster": R, "_dt": dt, "_nodes": nodes, "_branches": branches}
    _INFO_CACHE[key] = info
    if len(_INFO_CACHE) > 300:
        _INFO_CACHE.popitem(last=False)
    return info


def public_info(info: Optional[dict]) -> Optional[dict]:
    return None if not info else {k: v for k, v in info.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------------------- band satin
def _extend_to_edge(p0: np.ndarray, p1: np.ndarray, poly: Polygon, span: float) -> np.ndarray:
    d = p0 - p1
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return p0
    d /= n
    hit = LineString([p0, p0 + d * span]).intersection(poly.boundary)
    if hit.is_empty:
        return p0
    cands = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit]) if not g.is_empty]
    if not cands:
        return p0
    q = min(cands, key=lambda c: float(np.linalg.norm(c - p0)))
    if not poly.buffer(0.3).contains(LineString([p0, q])):
        return p0  # the end already touches the outline: the ray would cross a gap to the next part of the shape
    return q


def _branch_spines(info: dict, step: float) -> List[dict]:
    """Centre line of every branch (mm), with its end nodes: junction ids >= 0, free ends get unique ids < -1."""
    R, poly, nodes = info["_raster"], info["_poly"], info["_nodes"]
    span = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])
    win = max(3, int(round(0.9 / R.res)) | 1)
    out = []
    for bi, b in enumerate(info["_branches"]):
        pts = R.mm(b["px"])
        closed = b["closed"]
        a, c = b["ends"]
        if closed:
            pts = _smooth(pts, win, True)
        else:
            head = [R.mm(nodes[a][None])[0]] if a >= 0 else []
            tail = [R.mm(nodes[c][None])[0]] if c >= 0 else []
            pts = np.vstack(head + [pts] + tail) if (head or tail) else pts
            if len(pts) < 2:
                continue
            pts = _smooth(pts, win, False)
            k = max(1, min(len(pts) // 6, int(1.0 / R.res)))
            if a < 0:
                pts = np.vstack([_extend_to_edge(pts[0], pts[min(k, len(pts) - 1)], poly, span), pts])
            if c < 0:
                pts = np.vstack([pts, _extend_to_edge(pts[-1], pts[max(len(pts) - 1 - k, 0)], poly, span)])
        seg = np.hypot(*np.diff(pts, axis=0).T).sum() if len(pts) > 1 else 0.0
        if seg < max(3 * step, 0.6) and (a < 0 or c < 0 or closed):
            continue  # tiny free stub: covered by its neighbours
        out.append({"sp": _resample(pts, step, closed), "closed": closed,
                    "a": a if a >= 0 else -2 - 2 * bi, "b": c if c >= 0 else -3 - 2 * bi})
    return out


def _network_plan(brs: List[dict], start_pt) -> List[Tuple[str, int, bool]]:
    """Branching order: walk out along each branch with a centre run (travel + underlay), recurse into the branches
    at its far end, then cover it with satin on the way back. A connected network then sews without jumps."""
    from collections import defaultdict
    adj = defaultdict(list)
    for i, b in enumerate(brs):
        if not b["closed"]:
            adj[b["a"]].append((i, b["b"], True))
            adj[b["b"]].append((i, b["a"], False))
    done: set = set()
    plan: List[Tuple[str, int, bool]] = []

    def end_pt(i, fwd_start):
        sp = brs[i]["sp"]
        return sp[0] if fwd_start else sp[-1]

    def dfs(root):
        stack = [(root, iter(sorted(adj[root], key=lambda t: -len(brs[t[0]]["sp"]))), None)]
        while stack:
            node, it, pending = stack[-1]
            nxt = None
            for (i, v, fwd) in it:
                if i not in done:
                    nxt = (i, v, fwd)
                    break
            if nxt is None:
                stack.pop()
                if pending is not None:
                    plan.append(("satin", pending[0], not pending[1]))
                continue
            i, v, fwd = nxt
            done.add(i)
            plan.append(("run", i, fwd))
            stack.append((v, iter(sorted(adj[v], key=lambda t: -len(brs[t[0]]["sp"]))), (i, fwd)))

    pos = np.asarray(start_pt, float)
    while len(done) < len(brs):
        cands = []
        for i, b in enumerate(brs):
            if i in done:
                continue
            if b["closed"]:
                cands.append((float(np.min(np.hypot(*(b["sp"] - pos).T))), i, None))
            else:
                for node, p in ((b["a"], b["sp"][0]), (b["b"], b["sp"][-1])):
                    deg_pen = 0.0 if len([t for t in adj[node] if t[0] not in done]) == 1 else 0.5  # prefer free ends
                    cands.append((float(np.hypot(*(p - pos))) + deg_pen, i, node))
        _, i, node = min(cands, key=lambda t: t[0])
        if node is None:  # a ring with no junctions: run round it, then satin back
            done.add(i)
            plan.append(("run", i, True))
            plan.append(("satin", i, False))
            sp = brs[i]["sp"]
            pos = sp[0]
            continue
        dfs(node)
        pos = brs[i]["sp"][0] if brs[i]["a"] == node else brs[i]["sp"][-1]
    return plan


def _sections(poly, R: "_Raster", dt: np.ndarray, spine: np.ndarray, closed: bool, step: float, pull: float):
    """Cross-section of the band at every spine point. Returns (A, B, C, bad): the two edge points (pull comp
    added on unclipped sides), the centre point, and whether the section had to be clipped on both sides (it
    runs along the band or through a wide area, i.e. it is not a satin row of this branch), and the row length."""
    nrm_t = _tangents(spine, max(1, int(round(0.8 / step))), closed)
    nrm = np.column_stack([-nrm_t[:, 1], nrm_t[:, 0]])
    H, W = dt.shape
    ij = R.px(spine)
    ij[:, 0] = np.clip(ij[:, 0], 0, W - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, H - 1)
    r_loc = np.maximum(dt[ij[:, 1], ij[:, 0]] - 0.5, 0.5) * R.res
    r_loc = np.maximum(ndi.maximum_filter1d(r_loc, size=5, mode="wrap" if closed else "nearest"), R.res)
    reach = float(r_loc.max()) * 3 + 1.0
    lines = shapely.linestrings(np.stack([spine - nrm * reach, spine + nrm * reach], axis=1))
    lx0, ly0 = spine.min(0) - reach
    lx1, ly1 = spine.max(0) + reach
    local = poly.intersection(shapely.box(lx0, ly0, lx1, ly1))  # only the part of the outline near this branch
    if local.is_empty:
        local = poly
    shapely.prepare(local)
    inter = shapely.intersection(local, lines)
    A, B, C, bad, span = [], [], [], [], []
    for p, n, g, r in zip(spine, nrm, inter, r_loc):
        if g.is_empty:
            continue
        parts = [g] if g.geom_type == "LineString" else [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString"]
        if not parts:
            continue
        P = Point(p)
        part = min(parts, key=lambda q: q.distance(P))
        c = np.array(part.coords)
        proj = (c - p) @ n
        lo, hi = float(proj.min()), float(proj.max())
        lim = max(1.5 * r, r + 0.6)
        lo_c, hi_c = lo < -lim, hi > lim
        lo, hi = max(lo, -lim), min(hi, lim)
        if hi - lo < 0.2:
            continue
        span.append(hi - lo)
        lo -= 0 if lo_c else pull
        hi += 0 if hi_c else pull
        A.append(p + n * lo)
        B.append(p + n * hi)
        C.append(p)
        bad.append(lo_c and hi_c)
    return (np.array(A, float).reshape(-1, 2), np.array(B, float).reshape(-1, 2),
            np.array(C, float).reshape(-1, 2), np.array(bad, bool), np.array(span, float))


def _wide_mask(info: dict) -> np.ndarray:
    """Pixels of the shape where a disc clearly wider than the band fits: blobs, not bands."""
    R, w_med = info["_raster"], float(info["wMed"])
    d_wide = max(2.0 * w_med, w_med + 2.5)
    rad = 0.5 * d_wide / R.res
    if rad < 1.5:
        return np.zeros(R.mask.shape, bool)
    k = int(2 * round(rad) + 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(R.mask, cv2.MORPH_OPEN, ker) > 0


def _runs(flags: np.ndarray) -> List[Tuple[int, int]]:
    """(start, end_exclusive) of every run of True."""
    out, k, n = [], 0, len(flags)
    while k < n:
        if flags[k]:
            j = k
            while j < n and flags[j]:
                j += 1
            out.append((k, j))
            k = j
        else:
            k += 1
    return out


def _select_rows(info: dict, brs: List[dict], secs: list) -> List[np.ndarray]:
    """Which cross-sections are real satin rows. A digitizer satins the bands and fills the blobs, and never lays
    two satin columns over each other: rows through wide areas, rows that run along the band, and rows lying
    on a longer column that was already placed are dropped (their area is filled instead). Longer branches win."""
    R = info["_raster"]
    H, W = R.mask.shape
    wide = _wide_mask(info)
    cov = np.zeros((H, W), np.uint8)
    keep: List[np.ndarray] = [np.zeros(0, bool)] * len(brs)
    t = np.linspace(0.15, 0.85, 5)
    max_span = max(1.2 * float(info["wP90"]), float(info["wMed"]) + 2.0)  # rows far longer than the band: a fan or a blob
    for i in sorted(range(len(brs)), key=lambda i: -len(brs[i]["sp"])):
        A, B, C, bad, span = secs[i]
        n = len(A)
        if n == 0:
            continue
        ok = ~bad & (span <= max_span)
        ij = R.px(C)
        ij[:, 0] = np.clip(ij[:, 0], 0, W - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, H - 1)
        ok &= ~wide[ij[:, 1], ij[:, 0]]
        S = A[:, None, :] + (B - A)[:, None, :] * t[None, :, None]  # 5 samples along every row
        sij = R.px(S.reshape(-1, 2))
        sij[:, 0] = np.clip(sij[:, 0], 0, W - 1)
        sij[:, 1] = np.clip(sij[:, 1], 0, H - 1)
        ok &= cov[sij[:, 1], sij[:, 0]].reshape(n, len(t)).mean(1) < 0.4
        if n > 1:  # rows that cross their neighbour: the centre line turns tighter than the band is wide (a fan)
            d1, d2 = B[:-1] - A[:-1], B[1:] - A[1:]
            den = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            w = A[1:] - A[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (w[:, 0] * d2[:, 1] - w[:, 1] * d2[:, 0]) / den
                v = (w[:, 0] * d1[:, 1] - w[:, 1] * d1[:, 0]) / den
            cross = (np.abs(den) > 1e-9) & (u > 0.08) & (u < 0.92) & (v > 0.08) & (v < 0.92)
            ok[1:] &= ~cross
        for s, e in _runs(ok):
            if e - s < 3:
                ok[s:e] = False  # isolated rows are noise
        if n and ok.mean() < 0.25:
            ok[:] = False  # mostly blob: the whole branch is filled instead
        keep[i] = ok
        for s, e in _runs(ok):
            for k in range(s, e - 1):
                q = R.px(np.array([A[k], B[k], B[k + 1], A[k + 1]]))
                cv2.fillConvexPoly(cov, q.astype(np.int32), 1)
        if brs[i]["closed"] and ok[0] and ok[-1] and n > 2:
            q = R.px(np.array([A[-1], B[-1], B[0], A[0]]))
            cv2.fillConvexPoly(cov, q.astype(np.int32), 1)
    return keep


def _covered(secs: list, keep: List[np.ndarray]):
    quads = []
    for (A, B, C, bad, _s), ok in zip(secs, keep):
        for s, e in _runs(ok):
            for k in range(s, e - 1):
                quads.append([A[k], B[k], B[k + 1], A[k + 1]])
    if not quads:
        return None
    polys = shapely.polygons(np.array(quads, float))
    polys = shapely.make_valid(polys)
    return shapely.union_all(polys)


def _residue_pieces(poly, covered, w_med: float) -> List[Polygon]:
    """Parts of the shape no satin row covers (blobs, junction pockets), large enough to be filled."""
    res = poly if covered is None else poly.difference(covered)
    if res.is_empty:
        return []
    res = res.buffer(-0.45).buffer(0.65).intersection(poly)  # drop slivers along satin edges; tuck the fill 0.2 mm under the satin
    a_min = max(2.0, 0.5 * w_med * w_med)
    out = []
    for g in getattr(res, "geoms", [res]):
        if g.geom_type != "Polygon" or g.area < a_min:
            continue
        out.append(g)
    return out


def _walk(path: np.ndarray, run_len: float) -> List[List[float]]:
    """Run stitches along a path, about run_len long and never shorter than 1 mm (a shorter path is skipped)."""
    if len(path) < 2:
        return []
    seg = np.hypot(*np.diff(path, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < 1.0:
        return []
    n = max(1, int(round(cum[-1] / run_len)))
    t = np.linspace(0, cum[-1], n + 1)
    return [[round(float(x), 2), round(float(y), 2), 0] for x, y in zip(np.interp(t, cum, path[:, 0]), np.interp(t, cum, path[:, 1]))]


def _zigzag(A, B, C, ok, rev: bool, run_len: float, closed: bool) -> List[List[float]]:
    """True satin zig-zag over the kept rows: one needle point per row, alternating sides. Gaps between runs of
    kept rows (filled areas) are crossed with a short centre run, not a long stitch."""
    n = len(A)
    order = np.arange(n)[::-1] if rev else np.arange(n)
    ok = ok & (np.hypot(*(B - A).T) >= 0.9)  # rows narrower than that would be sub-millimetre stitches
    flags = ok[order]
    pts: List[List[float]] = []
    prev_end = None
    for s, e in _runs(flags):
        idx = order[s:e]
        if prev_end is not None:
            j0, j1 = prev_end, idx[0]
            lo, hi = (j0, j1) if j0 <= j1 else (j1, j0)
            path = C[lo:hi + 1] if j0 <= j1 else C[lo:hi + 1][::-1]
            if len(path) > 1:
                for x, y in _resample(path, run_len, False)[1:]:
                    pts.append([round(float(x), 2), round(float(y), 2), 0])
        cur = np.array(pts[-1][:2]) if pts else None
        flip = 0
        if cur is not None and np.hypot(*(B[idx[0]] - cur)) < np.hypot(*(A[idx[0]] - cur)):
            flip = 1
        for t, k in enumerate(idx):
            q = A[k] if (t + flip) % 2 == 0 else B[k]
            pts.append([round(float(q[0]), 2), round(float(q[1]), 2), 0])
        k = idx[-1]
        q = B[k] if (len(idx) - 1 + flip) % 2 == 0 else A[k]
        pts.append([round(float(q[0]), 2), round(float(q[1]), 2), 0])
        prev_end = int(idx[-1])
    if pts and n:
        # start and finish on the branch's own centre line (where the walk arrives and leaves): the hand-overs
        # between branches then stay on the shape instead of jumping across a gap
        first = [i for i in range(n) if flags[i]][0]
        lead = C[order[:first + 1]]
        tail = C[order[[i for i in range(n) if flags[i]][-1]:]]
        head_pts = _walk(lead, run_len)[:-1]
        tail_pts = _walk(tail, run_len)[1:]
        while head_pts and math.hypot(head_pts[-1][0] - pts[0][0], head_pts[-1][1] - pts[0][1]) < 1.0:
            head_pts.pop()  # no stitch shorter than 1 mm at the hand-over
        while tail_pts and math.hypot(tail_pts[0][0] - pts[-1][0], tail_pts[0][1] - pts[-1][1]) < 1.0:
            tail_pts.pop(0)
        pts = head_pts + pts + tail_pts
    return pts


def band_satin(obj: dict, geom, info: Optional[dict] = None) -> Optional[Tuple[List[List[float]], List[List[float]]]]:
    """Satin columns along every branch of a band network, sequenced like a digitizer's 'branching': centre run out,
    satin back. Parts of the shape that are not band (blobs, overlapping junction pockets) are tatami-filled first
    and the satin is sewn over their edges. Returns (underlay, top) with the travel/underlay runs embedded in top."""
    from .turning import split_long
    from .stitches import gen_fill
    info = info or band_info(geom)
    if not info or not info.get("isBand"):
        return None
    poly, R, dt = info["_poly"], info["_raster"], info["_dt"]
    step = max(float(obj.get("density", 0.38)), 0.15)
    pull = float(obj.get("pullComp", 0.2))
    brs = _branch_spines(info, step)
    if not brs:
        return None
    secs = [_sections(poly, R, dt, b["sp"], b["closed"], step, pull) for b in brs]
    keep = _select_rows(info, brs, secs)
    pieces = _residue_pieces(poly, _covered(secs, keep), float(info.get("wMed", 2.0)))
    split = float(obj.get("satinSplit", 7.0))
    run_len = 2.0
    top: List[List[float]] = []
    jump_gap = 1.5  # longer hand-overs are jumps here; _heal_jumps turns those that stay on the shape into runs

    def add(pts):
        if not pts:
            return
        if top:
            gap = math.hypot(pts[0][0] - top[-1][0], pts[0][1] - top[-1][1])
            pts[0][2] = 1 if gap > jump_gap else 0
            if gap < 1.0 and len(top) > 1:
                gone = top.pop()  # hand-over shorter than a stitch: merge instead of a tiny stitch
                if gone[2] == 1 or math.hypot(pts[0][0] - top[-1][0], pts[0][1] - top[-1][1]) > jump_gap:
                    pts[0][2] = 1  # the merged point was reached by a jump: the move stays a jump
        top.extend(pts)

    minx, miny = poly.bounds[0], poly.bounds[1]
    pos = np.asarray(obj.get("entry") or (minx, miny), float)
    fill_obj = {**obj, "stitchType": "tatami", "density": min(max(step, 0.38), 0.45), "stitchLength": 3.0,
                "pullComp": min(pull, 0.3)}
    inside = poly.buffer(0.3)
    shapely.prepare(inside)
    # every fill piece hangs on the branch whose centre line passes closest; it is sewn when the walk gets there,
    # so the walk reaches it and leaves it inside the shape (no jump, no trim)
    att: Dict[int, List[Polygon]] = {}
    for g in pieces:
        d = [float(shapely.distance(g, shapely.points(b["sp"])).min()) for b in brs]
        att.setdefault(int(np.argmin(d)), []).append(g)

    def travel(p0, p1):
        """Stitches from p0 to p1: a hidden run when the straight path stays on the shape, else a jump."""
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if d < 0.3:
            return []
        if d <= 2.0 or inside.contains(LineString([p0, p1])):
            seg = _resample(np.array([p0, p1], float), run_len, False)[1:]
            return [[round(float(x), 2), round(float(y), 2), 0] for x, y in seg]
        return [[round(float(p1[0]), 2), round(float(p1[1]), 2), 1]]

    def emit_run(seg, gs):
        pts = [[round(float(x), 2), round(float(y), 2), 0] for x, y in seg]
        if not gs:
            return pts
        stops = sorted(((int(np.argmin(shapely.distance(g, shapely.points(seg)))), g) for g in gs), key=lambda t: t[0])
        out, k0 = [], 0
        for k, g in stops:
            out.extend(pts[k0:k + 1])
            here = out[-1][:2] if out else list(seg[k])
            f = gen_fill(fill_obj, g, "tatami")
            if f:
                out.extend(travel(here, f[0][:2]))
                f = [list(q) for q in f]
                f[0][2] = 0
                out.extend(f)
                out.extend(travel(f[-1][:2], seg[k]))
            k0 = k + 1
        out.extend(pts[k0:])
        return out

    if not any(len(k) and k.any() for k in keep) and not att:
        return None
    plan = _network_plan(brs, pos)
    for op, i, fwd in plan:
        b = brs[i]
        if op == "run":
            sp = b["sp"] if fwd else b["sp"][::-1]
            path = sp if not b["closed"] else np.vstack([sp, sp[:1]])
            seg = np.array([q[:2] for q in _walk(path, run_len)], float).reshape(-1, 2)
            gs = att.pop(i, [])
            if not len(seg):
                seg = path[[0, -1]]
            pts = emit_run(seg, gs)
        else:
            A, B, C = secs[i][:3]
            if not len(A) or not keep[i].any():
                continue
            pts = split_long(_zigzag(A, B, C, keep[i], not fwd, run_len, b["closed"]), split)
        add(pts)
    return ([], _heal_jumps(top, inside, run_len)) if top else None


def _heal_jumps(pts: List[List[float]], inside, run_len: float) -> List[List[float]]:
    """A jump whose straight path stays on the shape becomes a short run: it is sewn over by the satin that
    follows (digitizers travel under their columns) instead of costing a trim."""
    out: List[List[float]] = []
    for p in pts:
        if p[2] == 1 and out:
            a = out[-1]
            d = math.hypot(p[0] - a[0], p[1] - a[1])
            if d <= 2.0 or inside.contains(LineString([a[:2], p[:2]])):
                for x, y in _resample(np.array([a[:2], p[:2]], float), run_len, False)[1:-1]:
                    out.append([round(float(x), 2), round(float(y), 2), 0])
                out.append([p[0], p[1], 0])
                continue
        out.append(list(p))
    return out


# ----------------------------------------------------------------------------------------------- radial satin
def radial_center(poly: Polygon) -> Tuple[np.ndarray, Optional[Polygon]]:
    hole = None
    if poly.interiors:
        hole = max((Polygon(h) for h in poly.interiors), key=lambda h: h.area)
        c = hole.centroid
    else:
        try:
            from shapely.ops import polylabel
            c = polylabel(poly, tolerance=max(poly.length / 400, 0.05))
        except Exception:
            c = poly.representative_point()
    return np.array([c.x, c.y]), hole


def radial_metrics(geom) -> Optional[dict]:
    """Roundness about the radial centre: area / (pi R^2), where R is the farthest outline point."""
    poly = _largest(geom)
    if poly is None:
        return None
    c, hole = radial_center(poly)
    ext = np.asarray(poly.exterior.coords)[:, :2]
    d = np.hypot(*(ext - c).T)
    Rmax = float(d.max())
    area = poly.area + (hole.area if hole is not None else 0.0)
    return {"R": Rmax, "roundness": float(area / (math.pi * Rmax * Rmax + 1e-9)), "hole": hole is not None,
            "holeR": float(math.sqrt(hole.area / math.pi)) if hole is not None else 0.0}


def radial_satin(obj: dict, geom) -> Optional[List[List[float]]]:
    """Stitches from the outline towards the centre (or the centre hole), stitched satin-fashion (one needle point
    per row, alternating outer/inner). Inner ends are staggered (long-short) so holes don't pile up at the centre."""
    from .turning import split_long
    poly = _largest(geom)
    if poly is None:
        return None
    c, hole = radial_center(poly)
    step = max(float(obj.get("density", 0.4)), 0.15)
    pull = float(obj.get("pullComp", 0.15))
    inner_frac = float(obj.get("radialInner", 0.22))
    long_short = obj.get("longShort", True)
    ext = np.asarray(poly.exterior.coords)[:, :2]
    if Polygon(ext).exterior.is_ccw:
        ext = ext[::-1]
    n = max(12, int(round(poly.exterior.length / step)))
    outer = _resample(ext, poly.exterior.length / n, True)
    rows = []
    for q in outer:
        v = q - c
        L = float(np.hypot(*v))
        if L < 0.3:
            continue
        d = v / L
        g = LineString([c, q + d * 0.02]).intersection(poly)
        parts = [g] if g.geom_type == "LineString" else [p for p in getattr(g, "geoms", []) if p.geom_type == "LineString"]
        parts = [p for p in parts if p.length > 1e-6]
        if not parts:
            continue
        part = min(parts, key=lambda p: p.distance(Point(q)))
        cc = np.array(part.coords)
        t = (cc - c) @ d
        t_in, t_out = float(t.min()), float(t.max())
        if hole is None and t_in < 1e-3:
            t_in = max(inner_frac * t_out, 0.6)
        rows.append((c + d * (t_out + pull), c, d, t_in, t_out))
    if len(rows) < 6:
        return None
    # stagger inner ends: enough levels that inner needle points are >= ~0.55 mm apart
    t_ins = np.array([r[3] for r in rows])
    t_outs = np.array([r[4] for r in rows])
    frac = float(np.median(t_ins / np.maximum(t_outs, 1e-6)))
    levels = 1 if not long_short else int(np.clip(math.ceil(0.55 / max(2 * step * frac, 1e-6)), 1, 4))
    pts: List[List[float]] = []
    for k, (po, cc, d, t_in, t_out) in enumerate(rows):
        if k % 2 == 0:
            p = po
        else:
            lev = (k // 2) % levels
            t = t_in + (t_out - t_in) * (0.28 * lev / max(levels - 1, 1) if levels > 1 else 0.0)
            p = cc + d * t
        pts.append([round(float(p[0]), 2), round(float(p[1]), 2), 0])
    pts.append(list(pts[0]))  # close the ring
    return split_long(pts, float(obj.get("satinSplit", 7.0)))
