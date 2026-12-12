"""Shape-following ("turning") satin and fishbone.

Professional digitizers make satin stitches turn with the shape: on a curved leaf every stitch is
perpendicular to the leaf's centre line at that point, not to one fixed angle. We approximate that by
computing the shape's centre line (spine = longest skeleton path), sampling it at the row spacing and
stitching across the shape along the local normal.
"""
from __future__ import annotations

import math
from collections import deque
from typing import List, Optional

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon


def _largest(geom):
    if isinstance(geom, MultiPolygon):
        return max(geom.geoms, key=lambda g: g.area)
    return geom


def _chord_mid(poly, p, n, reach, prefer):
    """Midpoint of the chord through p along direction n (the chord piece nearest `prefer`)."""
    g = LineString([p - n * reach, p + n * reach]).intersection(poly)
    parts = [g] if g.geom_type == "LineString" else [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString"]
    parts = [q for q in parts if q.length > 1e-6]
    if not parts:
        return None
    P = shapely.points(prefer)
    q = min(parts, key=lambda q: q.distance(P))
    c = np.array(q.coords)
    return (c[0] + c[-1]) / 2


def _smooth(pts: np.ndarray, win: int) -> np.ndarray:
    if len(pts) <= win or win < 3:
        return pts
    k = np.ones(win) / win
    sm = np.column_stack([np.convolve(np.pad(pts[:, i], win // 2, mode="edge"), k, mode="valid") for i in (0, 1)])
    return sm


def spine_of(geom, step: float) -> Optional[np.ndarray]:
    """Centre line of an elongated shape from chord midpoints (always centred, follows curves after one refinement),
    falling back to the skeleton for strongly bent shapes."""
    poly = _largest(geom)
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return None
    r = poly.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return None
    c = np.array(r.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    u = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    Lax = float(np.linalg.norm(u))
    u = u / (Lax + 1e-12)
    nrm = np.array([-u[1], u[0]])
    ctr = c.mean(0)
    reach = Lax + 5
    ds = max(min(0.5, Lax / 40), 0.05)
    mids, prev = [], ctr
    for t in np.arange(-Lax / 2 + ds / 2, Lax / 2, ds):
        m = _chord_mid(poly, ctr + u * t, nrm, reach, prev)
        if m is not None:
            mids.append(m)
            prev = m
    if len(mids) < 5:
        return _spine_skeleton(geom, step)
    mids = _smooth(np.array(mids), max(3, int(2.0 / ds) | 1))
    # refinement along local normals (lets the centre line follow a curved shape)
    tan = np.gradient(mids, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
    ref = []
    for p, t in zip(mids, tan):
        m = _chord_mid(poly, p, np.array([-t[1], t[0]]), reach, p)
        ref.append(m if m is not None else p)
    pts = _smooth(np.array(ref), max(3, int(2.0 / ds) | 1))
    # sanity: the centre line must stay inside the shape, otherwise use the skeleton
    inside = shapely.contains_xy(poly.buffer(0.05), pts[:, 0], pts[:, 1]).mean()
    if inside < 0.9:
        return _spine_skeleton(geom, step)
    return _finish_spine(poly, pts, step, span=reach)


def _finish_spine(poly, pts: np.ndarray, step: float, span: float) -> Optional[np.ndarray]:
    def extend(p0, p1):
        d = p0 - p1
        n = np.linalg.norm(d)
        if n < 1e-9:
            return p0
        d /= n
        hit = LineString([p0, p0 + d * span]).intersection(poly.exterior)
        if hit.is_empty:
            return p0
        cands = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit])]
        return min(cands, key=lambda c: np.linalg.norm(c - p0))
    tail = max(1, len(pts) // 8)
    pts = np.vstack([extend(pts[0], pts[tail]), pts, extend(pts[-1], pts[-1 - tail])])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < step * 3:
        return None
    s = np.arange(0, cum[-1], step)
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _spine_skeleton(geom, step: float) -> Optional[np.ndarray]:
    """Centre line of an elongated shape, resampled every `step` mm, extended to the shape's tips."""
    from skimage.morphology import skeletonize
    poly = _largest(geom)
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return None
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny)
    res = max(span / 360.0, 0.03)  # mm per pixel
    W, H = int((maxx - minx) / res) + 7, int((maxy - miny) / res) + 7
    to_px = lambda c: np.round((np.asarray(c)[:, :2] - [minx, miny]) / res + 3).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [to_px(poly.exterior.coords)], 1)
    for r in poly.interiors:
        cv2.fillPoly(mask, [to_px(r.coords)], 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))  # avoid spurs from boundary noise
    sk = skeletonize(mask > 0)
    ys, xs = np.nonzero(sk)
    if len(ys) < 4:
        return None
    pix = set(zip(ys.tolist(), xs.tolist()))

    def bfs(start):
        prev, q, last = {start: None}, deque([start]), start
        while q:
            p = q.popleft()
            last = p
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    n = (p[0] + dy, p[1] + dx)
                    if n in pix and n not in prev:
                        prev[n] = p
                        q.append(n)
        return last, prev

    a, _ = bfs(next(iter(pix)))
    b, prev = bfs(a)
    path = []
    while b is not None:
        path.append(b)
        b = prev[b]
    pts = np.array([((x - 3) * res + minx, (y - 3) * res + miny) for y, x in path], float)
    if len(pts) < 3:
        return None
    # smooth (moving average over ~1.5 mm) to get stable tangents
    win = max(3, int(1.5 / res) | 1)
    if len(pts) > win:
        k = np.ones(win) / win
        sm = np.column_stack([np.convolve(np.pad(pts[:, i], win // 2, mode="edge"), k, mode="valid") for i in (0, 1)])
        sm[0], sm[-1] = pts[0], pts[-1]
        pts = sm
    # extend both ends along their tangent to the boundary (skeletons stop short of the tips)
    def extend(p0, p1):
        d = p0 - p1
        n = np.linalg.norm(d)
        if n < 1e-9:
            return p0
        d /= n
        ray = LineString([p0, p0 + d * span])
        hit = ray.intersection(poly.exterior)
        if hit.is_empty:
            return p0
        cands = [np.array(g.coords[0]) for g in getattr(hit, "geoms", [hit])]
        return min(cands, key=lambda c: np.linalg.norm(c - p0))
    tail = max(1, min(len(pts) // 6, int(1.0 / res)))
    start = extend(pts[0], pts[tail])
    end = extend(pts[-1], pts[-1 - tail])
    pts = np.vstack([start, pts, end])
    # resample at `step`
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < step * 3:
        return None
    s = np.arange(0, cum[-1], step)
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _normals(spine: np.ndarray, smooth_mm: float, step: float) -> np.ndarray:
    k = max(1, int(round(smooth_mm / step)))
    t = np.zeros_like(spine)
    for i in range(len(spine)):
        a, b = spine[max(0, i - k)], spine[min(len(spine) - 1, i + k)]
        t[i] = b - a
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return np.column_stack([-t[:, 1], t[:, 0]])


def _cross_sections(geom, spine: np.ndarray, normals: np.ndarray, reach: float):
    """For each spine sample, the two boundary points along its normal: (minus_side, plus_side) or None."""
    lines = shapely.linestrings(np.stack([spine - normals * reach, spine + normals * reach], axis=1))
    inter = shapely.intersection(geom, lines)
    out = []
    for p, n, g in zip(spine, normals, inter):
        if g.is_empty:
            out.append(None)
            continue
        parts = [g] if g.geom_type == "LineString" else [q for q in getattr(g, "geoms", []) if q.geom_type == "LineString"]
        if not parts:
            out.append(None)
            continue
        P = shapely.points(p)
        part = min(parts, key=lambda q: q.distance(P))
        c = np.array(part.coords)
        proj = (c - p) @ n
        out.append((c[proj.argmin()], c[proj.argmax()]))
    return out


def elongated(geom, min_ratio: float = 1.6) -> bool:
    r = _largest(geom).minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return False
    c = list(r.exterior.coords)
    a, b = math.dist(c[0], c[1]), math.dist(c[1], c[2])
    return max(a, b) / max(min(a, b), 1e-6) >= min_ratio


def turning_satin(obj: dict, geom) -> Optional[List[List[float]]]:
    if not elongated(geom):
        return None
    spacing = max(float(obj.get("density", 0.4)), 0.15)
    spine = spine_of(geom, spacing)
    if spine is None:
        return None
    nrm = _normals(spine, 1.2, spacing)
    reach = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
    secs = _cross_sections(geom, spine, nrm, reach)
    pull = float(obj.get("pullComp", 0.2))
    pts: List[List[float]] = []
    k = 0
    for (sec, n) in zip(secs, nrm):
        if sec is None:
            continue
        a, b = sec[0] - n * pull, sec[1] + n * pull
        if np.linalg.norm(b - a) < 0.25:
            continue
        p = a if k % 2 == 0 else b  # true zig-zag: one needle point per row, alternating sides
        pts.append([round(float(p[0]), 2), round(float(p[1]), 2), 0])
        last = (a, b, k)
        k += 1
    if pts:
        a, b, kk = last
        q = b if kk % 2 == 0 else a
        pts.append([round(float(q[0]), 2), round(float(q[1]), 2), 0])
    return split_long(pts, float(obj.get("satinSplit", 7.0))) if pts else None


def turning_fishbone(obj: dict, geom) -> Optional[List[List[float]]]:
    """Fishbone whose vein follows the curved centre line; each half is satin-stitched from the vein to the edge,
    slanting forward (towards the tip) by `fishboneSlant` degrees."""
    if not elongated(geom, 1.35):
        return None
    spacing = max(float(obj.get("density", 0.45)), 0.15)
    slant = math.radians(float(obj.get("fishboneSlant", 35)))
    spine = spine_of(geom, spacing)
    if spine is None:
        return None
    nrm = _normals(spine, 1.2, spacing)
    reach = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
    secs = _cross_sections(geom, spine, nrm, reach)
    n = len(spine)
    out: List[List[float]] = []
    for side in (1, 0):  # plus side first, then minus side
        half: List[List[float]] = []
        last_j = -1
        raw = np.array([float(np.linalg.norm(secs[i][side] - spine[i])) if secs[i] is not None else np.nan for i in range(n)])
        hws = raw.copy()  # robust (median-smoothed) half width along the vein
        for i in range(n):
            w = raw[max(0, i - 4): i + 5]
            w = w[~np.isnan(w)]
            hws[i] = float(np.median(w)) if len(w) else np.nan
        for i in range(n):
            if secs[i] is None or np.isnan(hws[i]):
                continue
            v = spine[i]
            hw = hws[i]
            if hw < 0.15 or raw[i] > 1.8 * hw + 0.5:  # outlier cross-section (normal hit a far boundary)
                continue
            j = min(n - 1, i + int(round(hw * math.tan(slant) / spacing)))
            j = max(j, last_j)  # edge point only moves forward -> all stitches keep the same slant (no criss-cross)
            while j > i and secs[j] is None:
                j -= 1
            if j < last_j:
                continue
            last_j = j
            e = secs[j][side]
            if float(np.linalg.norm(e - v)) > 2.2 * hw / max(math.cos(slant), 0.3) + 0.5:
                continue
            e = e + (e - spine[j]) / (np.linalg.norm(e - spine[j]) + 1e-9) * float(obj.get("pullComp", 0.15))
            half.append([round(float(v[0]), 2), round(float(v[1]), 2), 0])
            half.append([round(float(e[0]), 2), round(float(e[1]), 2), 0])
        if half:
            if out:
                # second half from the tip back to the base: the same stitch lines, but it starts where the first half
                # ended (no tip -> base jump, which on a leaf is usually long enough to become a trim)
                half = [[p[0], p[1], 0] for p in half[::-1]]
                if math.hypot(half[0][0] - out[-1][0], half[0][1] - out[-1][1]) > 1.5:
                    half[0][2] = 1
            out.extend(half)
    return split_long(out, float(obj.get("satinSplit", 7.0))) if out else None


def split_long(pts: List[List[float]], max_len: float) -> List[List[float]]:
    """Split satin: stitches longer than max_len are broken into equal pieces; the break points are staggered
    from stitch to stitch (like Wilcom 'split satin' / auto-split) so no visible line forms."""
    if not pts or max_len <= 0:
        return pts
    out = [pts[0]]
    k = 0
    for a, b in zip(pts, pts[1:]):
        if b[2] == 1:
            out.append(b)
            continue
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d > max_len:
            n = int(math.ceil(d / max_len))
            phase = ((k * 0.382) % 1.0)  # golden-ratio stagger
            ts = [(m + phase) / n for m in range(n)]
            ts = [t for t in ts if 0.08 < t < 0.92]
            for t in ts:
                out.append([round(a[0] + (b[0] - a[0]) * t, 2), round(a[1] + (b[1] - a[1]) * t, 2), 0])
            k += 1
        out.append(b)
    return out


def spine_walk(obj: dict, geom) -> Optional[List[List[float]]]:
    """Centre-walk underlay along the curved spine."""
    spine = spine_of(geom, 2.0)
    if spine is None or len(spine) < 2:
        return None
    return [[round(float(x), 2), round(float(y), 2), 0] for x, y in spine]
