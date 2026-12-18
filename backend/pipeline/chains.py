"""Chains: rows of one repeated unit along a line (fishbone/leaf chains, diamond chains, cross-stitch borders, ladders,
zigzag necklines, bead rows).

Colour segmentation sees such a row as one blob of thread (touching units fuse; the gaps between them are a mix of
thread and cloth). A digitizer stitches it as one small unit (a leaf, a diamond, a bar) repeated along the line. This
module finds the repeat in the photo and rebuilds the row that way:

1. centre line of each long, narrow element (one thread colour);
2. the photo straightened along that line (a strip: along x arc length, across y the normal);
3. repeat length = first strong peak of the strip's autocorrelation along the line (high-passed grey);
4. the repeats are aligned one by one (hand embroidery drifts by +-25 %), the median of the aligned repeats is the unit:
   noise, sheen and blurred stitches of single repeats cancel out;
5. the unit's thread pixels (closer to this thread than to the cloth or any other thread) are split into its parts
   (leaves / petals: watershed from their bright centres);
6. each part is placed at every aligned repeat that matches the unit, bent along the centre line, with the outline that
   repeat really has in the photo (the repeat's own thread pixels shared out between the unit's parts) - hand-stitched
   leaves keep their own size and lean; where a repeat is unclear the unit's outline is used.

Rows whose units would be narrower than a satin (knots, cross-stitch arms) are left as they were.

Everything is measured on the photo itself; nothing depends on a particular design.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

MIN_LEN_MM = 20.0        # shorter rows are digitized as they are
MIN_ELONG = 5.0          # length / width
MIN_PERIOD_MM, MAX_PERIOD_MM = 1.5, 12.0   # below 1.5 mm the "repeat" is the stitch rib of a satin column
MIN_REPEATS = 5
# evidence needed before a row is rebuilt (auto-digitizing: no one checks each row, so all must hold):
#   peak / contrast - autocorrelation peak, and peak minus the valley before it
#   structure       - share of the unit's thread pattern that varies along the row (plain lines measure 0.01-0.18)
#   unit_width      - median width of the units: narrower units (knots, cross-stitch arms) would become hundreds of
#                     single stitches with trims between them; the pipeline's own satin limit (0.9 mm)
AUTO = {"peak": 0.25, "contrast": 0.5, "structure": 0.3, "unit_width": 0.9}
HALF_K = 1.0             # strip half width = HALF_K x the element's half width + 0.5 mm
MIN_MATCH = 0.3          # a repeat counts when it correlates with the unit at least this much
LW = np.array([0.6, 1.0, 1.0])  # lightness counts less (shading / sheen)


def longest_path(sk: np.ndarray) -> Optional[np.ndarray]:
    """Longest geodesic path through a skeleton (two BFS passes), as (N, 2) x, y."""
    ys, xs = np.nonzero(sk)
    if len(xs) < 2:
        return None
    H, W = sk.shape
    idx = -np.ones(sk.shape, np.int32)
    idx[ys, xs] = np.arange(len(xs))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def bfs(s):
        dist = np.full(len(xs), -1.0)
        prev = np.full(len(xs), -1)
        dist[s] = 0
        q = deque([s])
        while q:
            i = q.popleft()
            y, x = ys[i], xs[i]
            for dy, dx in nb:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W:
                    j = idx[yy, xx]
                    if j >= 0 and dist[j] < 0:
                        dist[j] = dist[i] + (1.414 if dy and dx else 1.0)
                        prev[j] = i
                        q.append(j)
        return dist, prev

    d0, _ = bfs(0)
    a = int(np.argmax(d0))
    d1, prev = bfs(a)
    b = int(np.argmax(d1))
    path = [b]
    while path[-1] != a:
        path.append(int(prev[path[-1]]))
    return np.stack([xs[path], ys[path]], 1).astype(float)


def resample(p: np.ndarray, step: float = 1.0) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0, d[-1], step)
    return np.stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], 1)


def smooth_open(p: np.ndarray, sigma: float) -> np.ndarray:
    pad = int(3 * sigma) + 1
    q = np.vstack([np.repeat(p[:1], pad, 0), p, np.repeat(p[-1:], pad, 0)])
    q = np.stack([ndimage.gaussian_filter1d(q[:, 0], sigma), ndimage.gaussian_filter1d(q[:, 1], sigma)], 1)
    return q[pad:-pad]


def frames(c: np.ndarray):
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    return t, np.stack([-t[:, 1], t[:, 0]], 1)


def strip(img: np.ndarray, c: np.ndarray, half: int, u0: float = 0.0, n: Optional[int] = None, os_: int = 1) -> np.ndarray:
    """img sampled along the centre line c from arc length u0 (px, fractional), n px long, os_ samples per px:
    (2*half*os_+1, n*os_[, ch]). Rows = across the line (normal), columns = along it."""
    n = len(c) if n is None else n
    idx = np.arange(len(c), dtype=float)
    u = u0 + np.arange(n * os_, dtype=float) / os_
    cx, cy = np.interp(u, idx, c[:, 0]), np.interp(u, idx, c[:, 1])
    _, nrm = frames(c)
    nx, ny = np.interp(u, idx, nrm[:, 0]), np.interp(u, idx, nrm[:, 1])
    v = np.arange(-half * os_, half * os_ + 1, dtype=float) / os_
    mx = (cx[None] + v[:, None] * nx[None]).astype(np.float32)
    my = (cy[None] + v[:, None] * ny[None]).astype(np.float32)
    return cv2.remap(np.ascontiguousarray(img, np.float32), mx, my, cv2.INTER_CUBIC if os_ > 1 else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def autocorr(S: np.ndarray, max_lag: int) -> np.ndarray:
    S = S - S.mean(axis=1, keepdims=True)
    out = np.zeros(max_lag + 1)
    out[0] = 1.0
    for lag in range(1, max_lag + 1):
        a, b = S[:, :-lag], S[:, lag:]
        out[lag] = (a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-9)
    return out


def find_period(r: np.ndarray, min_lag: int):
    """First strong autocorrelation peak: (lag px, peak, peak minus the valley before it) or None."""
    pk = [i for i in range(max(min_lag, 2), len(r) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1]]
    if not pk:
        return None
    top = max(r[i] for i in pk)
    for i in pk:
        if r[i] >= 0.7 * top:
            den = r[i - 1] - 2 * r[i] + r[i + 1]
            off = 0.5 * (r[i - 1] - r[i + 1]) / den if den < 0 else 0.0
            return i + off, float(r[i]), float(r[i] - r[1:i].min())
    return None


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def align_repeats(sig: np.ndarray, P: float, iters: int = 3):
    """Start of each repeat along the strip (monotone, each step P +- 25 %) and its match with the median unit."""
    N = sig.shape[1]
    span = int(round(P))
    starts = np.arange(0.0, N - span, P)
    if len(starts) < MIN_REPEATS:
        return None, None, None
    sig = np.concatenate([sig, sig[:, -1:]], 1)

    def block(u):
        i = int(math.floor(u))
        f = u - i
        return (1 - f) * sig[:, i:i + span] + f * sig[:, i + 1:i + 1 + span]

    T = np.median(np.stack([block(u) for u in starts]), 0)
    for _ in range(iters):
        out = [starts[0]]
        # the first repeat: best phase against the template near its first guess
        for k in range(1, len(starts) + 4):
            guess = out[-1] + P
            if guess + span > N:
                break
            cand = guess + np.arange(-0.25 * P, 0.25 * P + 0.01, 0.5)
            cand = cand[(cand >= 0) & (cand + span <= N)]
            if not len(cand):
                break
            sc = [_ncc(block(u), T) for u in cand]
            out.append(float(cand[int(np.argmax(sc))]))
        starts = np.array(out)
        T = np.median(np.stack([block(u) for u in starts]), 0)
    match = np.array([_ncc(block(u), T) for u in starts])
    return starts, T, match


def _best_run(ok: np.ndarray):
    best, cur, bs = (0, 0), 0, 0
    for i, v in enumerate(ok):
        if v:
            if cur == 0:
                bs = i
            cur += 1
            if cur > best[1] - best[0]:
                best = (bs, i + 1)
        else:
            cur = 0
    return best


def thread_membership(lab: np.ndarray, k: int, threads: List, fabric: List) -> np.ndarray:
    """0..1: how much closer each pixel is to thread k than to the cloth and every other thread (0.5 = equal)."""
    tk = np.asarray(threads[k], float)
    dk = np.sqrt((((lab - tk) * LW) ** 2).sum(-1))
    others = [np.asarray(c, float) for j, c in enumerate(threads) if j != k] + [np.asarray(f, float) for f in fabric]
    if not others:
        return np.ones(lab.shape[:2], np.float32)
    do = np.min([np.sqrt((((lab - o) * LW) ** 2).sum(-1)) for o in others], axis=0)
    return (do / (do + dk + 1e-6)).astype(np.float32)


def _signal(gray: np.ndarray, c: np.ndarray, half: int, px_mm: float) -> np.ndarray:
    """Strip whose repeats are compared: brightness with the slow changes along the row (light falling off) removed."""
    S = strip(gray, c, half)
    return S - ndimage.gaussian_filter1d(S, 1.5 * px_mm, axis=1)


def find_chains(masks: Dict[int, np.ndarray], gray: np.ndarray, lab: np.ndarray, threads: List, fabric: List,
                px_mm: float, gates: Optional[dict] = None) -> List[dict]:
    """masks: thread index -> pixels of that thread (fills + lines). Returns one dict per row of repeated units."""
    g = gates or AUTO
    H, W = gray.shape
    out = []
    r = max(1, int(round(0.75 * px_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for k, m in masks.items():
        if m.sum() < MIN_LEN_MM * px_mm:
            continue
        mc = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, ker)
        n, cc, st, _ = cv2.connectedComponentsWithStats(mc, 8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            if max(w, h) < MIN_LEN_MM * px_mm * 0.7:
                continue
            x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), min(x + w + 2, W), min(y + h + 2, H)
            comp = (cc[y0:y1, x0:x1] == i)
            p = longest_path(skeletonize(comp))
            if p is None or len(p) < MIN_LEN_MM * px_mm * 0.7:
                continue
            c = resample(smooth_open(resample(p), 2.0 * px_mm)) + np.array([x0, y0], float)
            length = len(c) / px_mm
            # half width = how far the element reaches out from its centre line (leaves of a fishbone reach well
            # past the stem, so the thickness AT the centre line is not enough)
            line = np.full(comp.shape, 255, np.uint8)
            cv2.polylines(line, [np.round(c - [x0, y0]).astype(np.int32)], False, 0, 1)
            dist = cv2.distanceTransform(line, cv2.DIST_L2, 3)
            hw = max(1.0, float(np.percentile(dist[comp], 95)))
            if length < MIN_LEN_MM or length / max(2 * hw / px_mm, 0.1) < MIN_ELONG:
                continue
            half = int(math.ceil(hw * HALF_K + 0.5 * px_mm))
            sg = _signal(gray, c, half, px_mm)
            ac = autocorr(sg, int(min(MAX_PERIOD_MM * px_mm, len(c) / 4)))
            fp = find_period(ac, int(round(MIN_PERIOD_MM * px_mm)))
            if not fp:
                continue
            P, peak, contrast = fp
            if not (peak >= g["peak"] and contrast >= g["contrast"] and MIN_PERIOD_MM * px_mm <= P and len(c) / P >= MIN_REPEATS):
                continue
            starts, _T, match = align_repeats(sg, P)
            if starts is None:
                continue
            a, b = _best_run(match >= MIN_MATCH)
            if b - a < MIN_REPEATS:
                continue
            out.append({"k": k, "c": c, "half": half, "hw": hw, "P": float(P), "peak": peak, "contrast": contrast,
                        "starts": starts[a:b], "match": match[a:b], "lengthMm": length, "gates": g,
                        "memb": lambda S, k=k: thread_membership(S, k, threads, fabric), "lab": lab})
    return out


EXT = 0.5  # the unit is taken half a repeat wider on each side: a leaf reaching into the next repeat stays whole
OS = 3  # the unit is rebuilt at 3 samples per px: repeats sit at different sub-pixel phases, their median is sharper


def _split_unit(unit: np.ndarray, G: np.ndarray, pxo: float, depth: float = 0.12) -> np.ndarray:
    """Leaves / petals of one unit touch at the spine; each is a bright lobe with a darker edge. Watershed from the
    brightness peaks; neighbouring lobes merge unless the dip between them is deeper than `depth` (0..1 brightness)."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    lo, hi = np.percentile(G[unit], 5), np.percentile(G[unit], 95)
    F = np.clip((G - lo) / max(hi - lo, 1e-3), 0, 1).astype(np.float32)
    F = cv2.GaussianBlur(F, (0, 0), 0.35 * pxo)
    F[~unit] = 0
    peaks = peak_local_max(F, min_distance=max(2, int(0.5 * pxo)), threshold_abs=0.2, labels=unit.astype(np.int32),
                           exclude_border=False)
    if len(peaks) < 2:
        return unit.astype(np.int32)
    mk = np.zeros(unit.shape, np.int32)
    for i, (y, x) in enumerate(peaks):
        mk[y, x] = i + 1
    wl = watershed(-F, mk, mask=unit)
    n = len(peaks) + 1
    pk = np.zeros(n)
    np.maximum.at(pk, wl[unit], F[unit])
    sad: Dict[tuple, float] = {}
    for A, B, FA, FB in ((wl[:, :-1], wl[:, 1:], F[:, :-1], F[:, 1:]), (wl[:-1], wl[1:], F[:-1], F[1:])):
        sel = (A != B) & (A > 0) & (B > 0)
        for a, b, v in zip(np.minimum(A[sel], B[sel]), np.maximum(A[sel], B[sel]), np.minimum(FA[sel], FB[sel])):
            sad[(int(a), int(b))] = max(sad.get((int(a), int(b)), 0.0), float(v))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for (a, b), v in sorted(sad.items(), key=lambda t: -t[1]):
        ra, rb = find(a), find(b)
        if ra != rb and v >= min(pk[ra], pk[rb]) - depth:
            parent[rb] = ra
            pk[ra] = max(pk[ra], pk[rb])
    lut = np.array([find(i) if i else 0 for i in range(n)])
    return lut[wl]


def _mask_poly(pm: np.ndarray, eps: float) -> Optional[np.ndarray]:
    cnts, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), eps, True).reshape(-1, 2).astype(float)
    return poly if len(poly) >= 3 else None


def unit_parts(ch: dict, gray: np.ndarray, px_mm: float, min_area_mm2: float = 0.6) -> List[dict]:
    """The unit of a chain: median over the aligned repeats (oversampled; extended by half a repeat each side, so a
    leaf that reaches into the next repeat stays whole). Thread = membership > 0.5. Parts = its lobes whose centre lies
    in [0, P). Each part also gets its outline in every repeat: the repeat's own thread pixels, split
    between the unit's lobes (watershed seeded by them), so a hand-stitched leaf keeps its own size and lean.
    Empty list when the median shows no repeated structure (a plain line whose texture repeats)."""
    c, half, P, starts = ch["c"], ch["half"], ch["P"], ch["starts"]
    ext = int(round(EXT * P))
    span = int(round(P)) + 2 * ext
    Ms = [ch["memb"](strip(ch["lab"], c, half, u - ext, span, OS)) for u in starts]
    Gs = [strip(gray, c, half, u - ext, span, OS) for u in starts]
    M = np.median(np.stack(Ms), 0)
    G = np.median(np.stack(Gs), 0)
    unit = M > 0.5
    unit = ndimage.binary_opening(unit, np.ones((3, 3)))
    unit = ndimage.binary_fill_holes(unit)
    if not unit.any():
        return []
    # structure along the row: how much of the unit is NOT explained by its average cross-section
    Mf = M.astype(float)
    flat = np.repeat(Mf.mean(1, keepdims=True), Mf.shape[1], 1)
    ch["structure"] = float(((Mf - flat) ** 2).sum() / max(((Mf - Mf.mean()) ** 2).sum(), 1e-9))
    if ch["structure"] < ch.get("gates", AUTO)["structure"]:
        return []
    pxo = px_mm * OS
    eps = max(0.5, 0.05 * pxo)
    off = np.array([ext, half], float)
    wl = _split_unit(unit, G, pxo)
    a_min = min_area_mm2 * pxo * pxo
    lobes = [r for r in np.unique(wl[wl > 0]) if (wl == r).sum() >= a_min]
    keep = [r for r in lobes if 0 <= np.nonzero(wl == r)[1].mean() / OS - ext < P]
    gx = cv2.Sobel(G.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(G.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    parts = []
    for r in keep:
        pm = wl == r
        pm = ndimage.binary_opening(pm, np.ones((2, 2)))
        poly = _mask_poly(pm, eps)
        if poly is None:
            continue
        jxx, jyy, jxy = float((gx[pm] ** 2).sum()), float((gy[pm] ** 2).sum()), float((gx[pm] * gy[pm]).sum())
        theta = 0.5 * math.atan2(2 * jxy, jxx - jyy) + math.pi / 2
        coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(jxx + jyy, 1e-9)
        # strip px -> image px relative to the repeat start (x) and the centre line (y)
        parts.append({"label": int(r), "poly": poly / OS - off, "thread": theta, "coh": float(coh),
                      "areaPx": float(pm.sum()) / (OS * OS), "polys": [None] * len(starts)})
    if not parts:
        return parts
    from skimage.segmentation import watershed
    seeds = np.zeros(wl.shape, np.int32)
    er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.5 * pxo) | 1),) * 2)
    for r in lobes:
        lm = cv2.erode((wl == r).astype(np.uint8), er) > 0
        if not lm.any():
            ys_, xs_ = np.nonzero(wl == r)
            lm = np.zeros(wl.shape, bool)
            lm[int(ys_.mean()), int(xs_.mean())] = True
        seeds[lm] = r
    near = cv2.dilate(unit.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.8 * pxo) | 1),) * 2)) > 0
    for j in range(len(starts)):
        act = ndimage.binary_opening(Ms[j] > 0.5, np.ones((3, 3))) & near
        lo, hi = np.percentile(Gs[j], 5), np.percentile(Gs[j], 95)
        F = cv2.GaussianBlur(np.clip((Gs[j] - lo) / max(hi - lo, 1e-3), 0, 1).astype(np.float32), (0, 0), 0.35 * pxo)
        ws = watershed(-F, np.where(act, seeds, 0), mask=act)
        for p in parts:
            pm = ws == p["label"]
            n_, cc_ = cv2.connectedComponents(pm.astype(np.uint8), connectivity=4)
            if n_ > 2:
                sizes = np.bincount(cc_.ravel())[1:]
                pm = cc_ == (1 + int(np.argmax(sizes)))
            area = float(pm.sum()) / (OS * OS)
            if not (0.5 * p["areaPx"] <= area <= 1.8 * p["areaPx"]):
                continue  # this repeat is smudged / hidden here: the unit's own outline is used
            pm = ndimage.binary_fill_holes(pm)
            poly = _mask_poly(pm, eps)
            if poly is not None:
                p["polys"][j] = poly / OS - off
    return parts


def place_part(ch: dict, part: dict, u: float, poly: Optional[np.ndarray] = None) -> np.ndarray:
    """Part polygon (strip coords, x from the repeat start) bent onto the centre line at repeat start u -> image px."""
    c = ch["c"]
    t_, nrm = frames(c)
    idx = np.arange(len(c), dtype=float)
    poly = part["poly"] if poly is None else poly
    uu = np.clip(u + poly[:, 0], 0, len(c) - 1)
    cx, cy = np.interp(uu, idx, c[:, 0]), np.interp(uu, idx, c[:, 1])
    nx, ny = np.interp(uu, idx, nrm[:, 0]), np.interp(uu, idx, nrm[:, 1])
    v = poly[:, 1]
    return np.stack([cx + v * nx, cy + v * ny], 1)


def part_angle(ch: dict, part: dict, u: float) -> float:
    """Thread direction of a placed part in the image, degrees 0..180 (same convention as _tex_orient)."""
    c = ch["c"]
    t_, _ = frames(c)
    j = int(np.clip(round(u + float(part["poly"][:, 0].mean())), 0, len(c) - 1))
    base = math.atan2(t_[j, 1], t_[j, 0])
    th = part["thread"]
    # strip x = tangent, strip y = normal (= tangent rotated +90 deg in image coordinates)
    dx, dy = math.cos(th), math.sin(th)
    ix = dx * math.cos(base) - dy * math.sin(base)
    iy = dx * math.sin(base) + dy * math.cos(base)
    return math.degrees(math.atan2(-iy, ix)) % 180


def band_polygon(ch: dict, margin_px: float) -> np.ndarray:
    """Outline of the strip covered by the accepted repeats (image px)."""
    c = ch["c"]
    _, nrm = frames(c)
    u0 = max(0, int(ch["starts"][0] - 0.25 * ch["P"]))
    u1 = min(len(c), int(ch["starts"][-1] + 1.25 * ch["P"]) + 1)
    w = ch["hw"] * 1.15 + margin_px
    left = c[u0:u1] + w * nrm[u0:u1]
    right = c[u0:u1] - w * nrm[u0:u1]
    return np.vstack([left, right[::-1]])


def _largest(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Polygon":
        return g
    polys = [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    return max(polys, key=lambda p: p.area) if polys else None


def chain_units(ch: dict, gray: np.ndarray, px_mm: float, to_mm, colour: str, fab: dict, src: str, name: str) -> List[dict]:
    """Stitch objects of one chain: every part of the unit at every aligned repeat (its own outline there when the
    photo shows it clearly). Empty when the chain is not worth rebuilding (no unit structure, too few repeats, or units
    narrower than a satin can be)."""
    from shapely.geometry import Polygon
    from engine.autoparams import choose_body
    from engine.quality import shape_metrics

    parts = unit_parts(ch, gray, px_mm)
    if not parts:
        return []
    new, widths = [], []
    for j, u in enumerate(ch["starts"]):
        for pi, part in enumerate(parts):
            q = place_part(ch, part, float(u), part["polys"][j])
            poly = _largest(Polygon(to_mm(q)).buffer(0))
            if poly is None or poly.area < 0.4:
                continue
            poly = poly.simplify(0.05)
            ang = part_angle(ch, part, float(u))
            pts = [[round(x, 3), round(y, 3)] for x, y in list(poly.exterior.coords)[:-1]]
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.asarray(pts, np.float32))
            elong = max(rw, rh) / max(min(rw, rh), 1e-3)
            o = {"id": "", "name": "", "category": "leaf" if elong >= 1.8 else "shape", "points": pts, "closed": True,
                 "holes": [], "color": colour, "visible": True, "locked": False, "stitchType": "satin", "angle": 45.0,
                 "density": 0.4, "underlay": "none", "stitchLength": 3.0, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
                 "meta": {"source": src, "kind": "body", "confidence": round(0.5 + 0.4 * float(np.clip(ch["match"].mean(), 0, 1)), 2),
                          "reason": f"unit {pi + 1}/{len(parts)} of a repeated chain: {len(ch['starts'])} repeats every "
                                    f"{ch['P'] / px_mm:.1f} mm, unit = median of the aligned repeats in the photo",
                          "chain": name, "textureAngle": round(ang, 1), "textureCoherence": round(part["coh"], 2),
                          "_c": (float(q[:, 0].mean()), float(q[:, 1].mean()))}}
            m = shape_metrics(o)
            if m is None:
                continue
            choose_body(o, m, fab, ang, part["coh"])
            new.append(o)
            widths.append(m["meanWidth"])
    # units narrower than a satin can be would become single stitches with trims between them: the row stays as it was
    if len(new) < MIN_REPEATS or float(np.median(widths)) < ch.get("gates", AUTO)["unit_width"]:
        return []
    ch["parts"] = len(parts)
    return new


def rebuild(objects: List[dict], chs: List[dict], gray: np.ndarray, px_mm: float, to_mm, hexes: List[str], fab: dict,
            src: str, min_obj_mm2: float) -> dict:
    """Replace the fused blobs of each chain by its unit repeated at every aligned repeat. Objects of the chain's thread
    inside the chain's band are removed (mostly inside) or trimmed (partly inside); other threads are not touched."""
    from shapely.geometry import LineString, Polygon
    from engine.autoparams import choose_body
    from engine.quality import shape_metrics
    from engine.stitches import build_geometry

    stats = {"chains": 0, "units": 0, "removed": 0, "trimmed": 0, "detail": []}
    done = []  # bands of chains already rebuilt: one row is found once (two candidate paths can share it)
    for ci, ch in enumerate(chs):
        band = _largest(Polygon(to_mm(band_polygon(ch, 0.3 * px_mm))).buffer(0))
        if band is None or any(band.intersection(d).area > 0.3 * min(band.area, d.area) for d in done):
            continue
        colour = hexes[ch["k"]]
        new = chain_units(ch, gray, px_mm, to_mm, colour, fab, src, f"chain{ci + 1}")
        if not new:
            continue
        keep = []
        for o in objects:
            if (o.get("color") or "").lower() != colour.lower():
                keep.append(o)
                continue
            if o.get("closed"):
                g = build_geometry(o)
                if g is None or g.is_empty or g.area <= 0:
                    keep.append(o)
                    continue
                inside = g.intersection(band).area / g.area
                if inside >= 0.6:
                    stats["removed"] += 1
                    continue
                if inside > 0.05:
                    rest = _largest(g.difference(band))
                    if rest is None or rest.area < min_obj_mm2:
                        stats["removed"] += 1
                        continue
                    o["points"] = [[round(x, 3), round(y, 3)] for x, y in list(rest.exterior.coords)[:-1]]
                    o["holes"] = [[[round(x, 3), round(y, 3)] for x, y in list(r.coords)[:-1]] for r in rest.interiors]
                    m = shape_metrics(o)
                    if m is None:
                        stats["removed"] += 1
                        continue
                    choose_body(o, m, fab, o["meta"].get("textureAngle"), o["meta"].get("textureCoherence", 0.0))
                    stats["trimmed"] += 1
                keep.append(o)
            else:
                P_ = o.get("points") or []
                if len(P_) >= 2:
                    ln = LineString(P_)
                    if ln.length > 0 and ln.intersection(band).length / ln.length >= 0.6:
                        stats["removed"] += 1
                        continue
                keep.append(o)
        objects[:] = keep + new
        done.append(band)
        stats["chains"] += 1
        stats["units"] += len(new)
        stats["detail"].append(f"{colour} {ch['lengthMm']:.0f} mm: {len(ch['starts'])} x {ch['parts']} part(s) every {ch['P'] / px_mm:.1f} mm")
    return stats
