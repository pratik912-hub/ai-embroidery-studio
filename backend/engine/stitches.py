"""Stitch generators: running, satin, tatami (fill), zigzag, plus underlay.

All coordinates are millimetres in design space (origin = hoop centre, x right, y down).
Stitch angle convention: `angle` degrees, 0 = stitches run left->right, positive = counter-clockwise on screen.

A stitch list is a list of [x, y, flag] where flag 0 = needle penetration (stitch)
and flag 1 = jump (move to this point without stitching).

These are *basic algorithmic* generators (scanline fill, perpendicular satin columns).
They do not do pull-compensation modelling, push/pull physics, or corner handling of
a professional digitizing engine.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon

from . import bands, turning

Pt = Tuple[float, float]


# ----------------------------------------------------------------------------- geometry helpers
def build_geometry(obj: dict):
    """Return shapely geometry (Polygon/MultiPolygon) for closed fill-able objects, else None."""
    pts = obj.get("points") or []
    if obj.get("closed", True):
        if len(pts) < 3:
            return None
        holes = [h for h in (obj.get("holes") or []) if len(h) >= 3]
        try:
            g = Polygon(pts, holes)
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            return None
        if g.is_empty or g.area < 1e-6:
            return None
        return g
    # open path -> stroke polygon with strokeWidth (used when a fill type is chosen on a path)
    if len(pts) < 2:
        return None
    w = max(float(obj.get("strokeWidth", 2.0)), 0.3)
    g = LineString(pts).buffer(w / 2.0, cap_style=2, join_style=1)
    return None if g.is_empty else g


def resample(points: Sequence[Pt], step: float, closed: bool = False) -> np.ndarray:
    """Resample a polyline at (approximately) equal arc-length steps."""
    p = np.asarray(points, dtype=float)
    if closed and len(p) > 1 and not np.allclose(p[0], p[-1]):
        p = np.vstack([p, p[0]])
    if len(p) < 2:
        return p
    seg = np.hypot(*np.diff(p, axis=0).T)
    total = seg.sum()
    if total < 1e-9:
        return p[:1]
    n = max(int(math.ceil(total / max(step, 0.05))), 1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, total, n + 1)
    x = np.interp(s, cum, p[:, 0])
    y = np.interp(s, cum, p[:, 1])
    return np.column_stack([x, y])


def _rot(pts: np.ndarray, deg: float) -> np.ndarray:
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.column_stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c])


def _flag(points: np.ndarray, flags: Optional[Sequence[int]] = None) -> List[List[float]]:
    out = []
    for i, (x, y) in enumerate(points):
        out.append([round(float(x), 2), round(float(y), 2), int(flags[i]) if flags is not None else 0])
    return out


def _dedupe(stitches: List[List[float]], min_len: float = 0.05) -> List[List[float]]:
    out: List[List[float]] = []
    for s in stitches:
        if out and s[2] == 0 and abs(out[-1][0] - s[0]) < min_len and abs(out[-1][1] - s[1]) < min_len:
            continue
        out.append(s)
    return out


# ----------------------------------------------------------------------------- scanline fill core
def scan_rows(geom, angle: float, spacing: float, phase: float = 0.5):
    """Intersect geom with parallel scanlines. Returns (rows, rotated_geom_bounds).

    rows: list of (row_index, y, [(x0, x1), ...]) in the *rotated* frame where stitches run along +x.
    """
    rg = affinity.rotate(geom, angle, origin=(0, 0))
    minx, miny, maxx, maxy = rg.bounds
    spacing = max(spacing, 0.08)
    ys = np.arange(miny + spacing * phase, maxy, spacing)
    if len(ys) == 0:
        ys = np.array([(miny + maxy) / 2])
    if len(ys) > 20000:  # safety against absurd densities
        ys = ys[:: int(math.ceil(len(ys) / 20000))]
    lines = shapely.linestrings(
        np.stack([np.column_stack([np.full(len(ys), minx - 1), ys]), np.column_stack([np.full(len(ys), maxx + 1), ys])], axis=1)
    )
    inter = shapely.intersection(rg, lines)
    rows = []
    for i, (y, g) in enumerate(zip(ys, inter)):
        segs = []
        if g.is_empty:
            continue
        parts = [g] if g.geom_type == "LineString" else [p for p in getattr(g, "geoms", []) if p.geom_type == "LineString"]
        for part in parts:
            xs = [c[0] for c in part.coords]
            x0, x1 = min(xs), max(xs)
            if x1 - x0 > 0.15:
                segs.append((x0, x1))
        segs.sort()
        if segs:
            rows.append((i, float(y), segs))
    return rows


def build_chains(rows):
    """Link overlapping segments in consecutive rows into chains (so concave shapes fill branch by branch)."""
    chains: List[List[Tuple[int, float, float, float]]] = []  # each: list of (row_i, y, x0, x1)
    active: List[int] = []  # chain indices that continue from previous row
    prev_row_idx = None
    for ri, y, segs in rows:
        new_active = []
        used = set()
        contiguous = prev_row_idx is not None and ri - prev_row_idx <= 2
        for (x0, x1) in segs:
            match = None
            if contiguous:
                for ci in active:
                    if ci in used:
                        continue
                    lx0, lx1 = chains[ci][-1][2], chains[ci][-1][3]
                    if min(x1, lx1) - max(x0, lx0) > 0.05:
                        match = ci
                        break
            if match is None:
                chains.append([(ri, y, x0, x1)])
                match = len(chains) - 1
            else:
                chains[match].append((ri, y, x0, x1))
            used.add(match)
            new_active.append(match)
        active = new_active
        prev_row_idx = ri
    return chains


def _edge_travel(geom, a, b, step: float = 2.0, inset: float = 0.25) -> Optional[List[Tuple[float, float]]]:
    """Run stitches from a to b along the (slightly inset) boundary of geom, the way digitizers hide travel under
    the fill instead of jumping. Returns intermediate points (excluding a and b) or None if no short route exists."""
    try:
        ring_poly = geom.buffer(-inset) if geom.area > 4 * inset * inset else geom
        polys = [ring_poly] if ring_poly.geom_type == "Polygon" else list(getattr(ring_poly, "geoms", []))
        from shapely.geometry import Point
        pa, pb = Point(a), Point(b)
        best = None
        for poly in polys:
            for ring in [poly.exterior] + list(poly.interiors):
                if ring.distance(pa) > 1.0 or ring.distance(pb) > 1.0:
                    continue
                L = ring.length
                da, db = ring.project(pa), ring.project(pb)
                fwd = (db - da) % L
                bwd = (da - db) % L
                d, sgn = (fwd, 1) if fwd <= bwd else (bwd, -1)
                if best is None or d < best[0]:
                    best = (d, ring, da, sgn)
        if best is None:
            return None
        d, ring, da, sgn = best
        direct = math.dist(a, b)
        if d > max(3.0 * direct, direct + 6.0):  # too long a detour: a jump (with trim) is better
            return None
        n = max(1, int(math.ceil(d / step)))
        L = ring.length
        return [tuple(ring.interpolate((da + sgn * d * k / n) % L).coords[0]) for k in range(0, n + 1)]
    except Exception:
        return None


def _emit_chains(chains, angle, mode, stitch_len, pull, inverse_rot=True, start_flag_dist=1.5, geom=None):
    pts: List[List[float]] = []
    last = None
    for chain in chains:
        row_pts: List[Tuple[float, float]] = []
        n_rows = 0  # rows actually sewn in this chain (tatami alternates direction on these)
        for k, (ri, y, x0, x1) in enumerate(chain):
            a, b = x0, x1
            if mode == "satin":  # true zig-zag: one needle point per row, alternating sides (no tiny edge stitches)
                a -= pull
                b += pull
                seq = [(a, y)] if k % 2 == 0 else [(b, y)]
                if k == len(chain) - 1:
                    seq.append((b, y) if k % 2 == 0 else (a, y))
            else:  # tatami: break the row into staggered stitches
                x0, x1 = x0 - pull, x1 + pull
                L = max(stitch_len, 0.8)
                shift = ((ri % 3) / 3.0) * L
                if x1 - x0 < 0.9 and 0 < k < len(chain) - 1:
                    continue  # a sliver row: a sub-millimetre stitch that the rows either side already cover
                edge = 0.9  # no needle point closer than this to the row end: no sub-millimetre edge stitches
                first = math.ceil((x0 + edge - shift) / L)
                xs = []
                m = first
                while shift + m * L < x1 - edge:
                    xs.append(shift + m * L)
                    m += 1
                xs = [x for x in xs if x > x0 + edge and x < x1 - edge]
                line = [x0] + xs + [x1]
                if n_rows % 2 == 1:
                    line = line[::-1]
                n_rows += 1
                seq = [(x, y) for x in line]
                if row_pts:  # rows of an irregular shape can end far from where the next one starts: no long stitch
                    px_, py_ = row_pts[-1]
                    gap = math.hypot(seq[0][0] - px_, seq[0][1] - py_)
                    if gap > 1.2 * L:
                        n_in = int(math.ceil(gap / L))
                        seq = [(px_ + (seq[0][0] - px_) * j / n_in, py_ + (seq[0][1] - py_) * j / n_in) for j in range(1, n_in)] + seq
            row_pts.extend(seq)
        arr = _rot(np.asarray(row_pts), -angle) if inverse_rot else np.asarray(row_pts)
        for j, (x, y) in enumerate(arr):
            flag = 0
            if j == 0 and last is not None and math.hypot(x - last[0], y - last[1]) > start_flag_dist:
                route = _edge_travel(geom, last, (float(x), float(y))) if geom is not None else None
                if route:
                    for tx, ty in route[1:-1]:
                        pts.append([round(float(tx), 2), round(float(ty), 2), 0])
                else:
                    flag = 1
            pts.append([round(float(x), 2), round(float(y), 2), flag])
        last = (arr[-1][0], arr[-1][1])
    return pts


# ----------------------------------------------------------------------------- stitch types
def gen_running(obj: dict) -> List[List[float]]:
    pts = obj.get("points") or []
    step = max(float(obj.get("stitchLength", 2.5)), 0.4)
    closed = obj.get("closed", True)
    out: List[List[float]] = []
    paths = []
    if closed and len(pts) >= 3:
        paths.append((pts, True))
        for h in obj.get("holes") or []:
            if len(h) >= 3:
                paths.append((h, True))
    elif len(pts) >= 2:
        paths.append((pts, False))
    for k, (p, cl) in enumerate(paths):
        rs = resample(p, step, cl)
        fl = [1 if (i == 0 and k > 0) else 0 for i in range(len(rs))]
        out.extend(_flag(rs, fl))
    return _dedupe(out)


def gen_triple(obj: dict) -> List[List[float]]:
    """Triple run (bean stitch): every stitch is sewn forward-back-forward, giving a bold outline."""
    base = gen_running(obj)
    out: List[List[float]] = []
    for i, p in enumerate(base):
        if i == 0 or p[2] == 1:
            out.append(p)
            continue
        q = out[-1]
        out.extend([[p[0], p[1], 0], [q[0], q[1], 0], [p[0], p[1], 0]])
    return out


MOTIFS = {
    # unit motifs in a (u along path, v across) frame, u in 0..1, v in -1..1 (scaled by motifSize)
    "vine": [(0.0, 0.0), (0.25, 0.8), (0.5, 0.0), (0.75, -0.8), (1.0, 0.0)],
    "diamond": [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0), (0.5, -1.0), (0.0, 0.0), (1.0, 0.0)],
    "leaf": [(0.0, 0.0), (0.3, 0.7), (0.7, 0.7), (1.0, 0.0), (0.7, -0.7), (0.3, -0.7), (0.0, 0.0), (1.0, 0.0)],
    "zigzag": [(0.0, -1.0), (0.5, 1.0), (1.0, -1.0)],
    "loop": [(0.0, 0.0), (0.35, 0.9), (0.65, 0.9), (0.5, 0.0), (0.35, -0.2), (1.0, 0.0)],
}


def gen_motif(obj: dict) -> List[List[float]]:
    """Motif run: a small stitched unit pattern repeated along the path (closed objects: along the outline)."""
    pts = obj.get("points") or []
    closed = obj.get("closed", True)
    if len(pts) < 2:
        return []
    size = max(float(obj.get("motifSize", 3.0)), 0.8)
    unit = MOTIFS.get(obj.get("motif", "vine"), MOTIFS["vine"])
    base = resample(pts, size / 16.0, closed and len(pts) >= 3)
    seg = np.hypot(*np.diff(base, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total < size * 0.5:
        return gen_running(obj)
    reps = max(1, int(round(total / size)))
    step = total / reps

    def at(s_):
        x = np.interp(s_, cum, base[:, 0]); y = np.interp(s_, cum, base[:, 1])
        s2 = min(s_ + 0.2, total); s1 = max(s_ - 0.2, 0)
        tx = np.interp(s2, cum, base[:, 0]) - np.interp(s1, cum, base[:, 0]); ty = np.interp(s2, cum, base[:, 1]) - np.interp(s1, cum, base[:, 1])
        n = math.hypot(tx, ty) or 1
        return x, y, -ty / n, tx / n

    out: List[List[float]] = []
    half = size * 0.45
    for r in range(reps):
        for u, v in unit:
            x, y, nx, ny = at(r * step + u * step)
            p = [round(float(x + nx * v * half), 2), round(float(y + ny * v * half), 2), 0]
            if not out or abs(out[-1][0] - p[0]) > 0.05 or abs(out[-1][1] - p[1]) > 0.05:
                out.append(p)
    return out


def gen_manual(obj: dict) -> List[List[float]]:
    """Manual stitch: every digitized point IS a needle penetration (no generation). Long ones are split at export."""
    pts = obj.get("points") or []
    out = [[round(float(x), 2), round(float(y), 2), 0] for x, y in pts]
    if obj.get("closed", False) and len(out) > 2:
        out.append(list(out[0]))
    return out


def gen_applique(obj: dict, geom) -> List[List[float]]:
    """Applique: placement run -> (machine stops; operator places fabric) -> tack-down zigzag -> satin cover border.
    Colour stops between the phases are produced by the compiler from obj['applique'] phases (see compile.py)."""
    return []


def applique_phases(obj: dict, geom) -> List[List[List[float]]]:
    if geom is None:
        return []
    poly = _longest_polygon(geom)
    if poly is None:
        return []
    ring = list(poly.exterior.coords)
    place = _flag(resample(ring, 2.5, True))
    tack = _dedupe(_flag(_offset_alternating(resample(list(poly.buffer(-0.3).exterior.coords) if not poly.buffer(-0.3).is_empty else ring, 1.6, True)[:-1], 1.4, True)))
    if tack:
        tack.append(list(tack[0]))
    width = max(float(obj.get("strokeWidth", 3.0)), 1.0) + 2 * float(obj.get("pullComp", 0.2))
    cover = _dedupe(_flag(_offset_alternating(resample(ring, max(float(obj.get("density", 0.4)), 0.25), True)[:-1], width, True)))
    if cover:
        cover.append(list(cover[0]))
    return [place, tack, cover]


def gen_zigzag(obj: dict) -> List[List[float]]:
    pts = obj.get("points") or []
    closed = obj.get("closed", True)
    spacing = max(float(obj.get("density", 0.4)), 0.15)
    w = max(float(obj.get("strokeWidth", 2.0)), 0.4)
    if closed and len(pts) >= 3:
        base = resample(pts, spacing, True)[:-1]
    elif len(pts) >= 2:
        base = resample(pts, spacing, False)
    else:
        return []
    return _dedupe(_flag(_offset_alternating(base, w, closed and len(pts) >= 3)))


def _offset_alternating(base: np.ndarray, width: float, closed: bool) -> np.ndarray:
    n = len(base)
    if n < 2:
        return base
    tang = np.zeros_like(base)
    tang[1:-1] = base[2:] - base[:-2]
    if closed:
        tang[0] = base[1] - base[-1]
        tang[-1] = base[0] - base[-2]
    else:
        tang[0] = base[1] - base[0]
        tang[-1] = base[-1] - base[-2]
    ln = np.hypot(tang[:, 0], tang[:, 1])
    ln[ln < 1e-9] = 1
    nrm = np.column_stack([-tang[:, 1] / ln, tang[:, 0] / ln])
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
    return base + nrm * sign * (width / 2.0)


def gen_satin_column(obj: dict) -> List[List[float]]:
    """Satin along an open path: stitches perpendicular to the path across strokeWidth."""
    pts = obj.get("points") or []
    if len(pts) < 2:
        return []
    spacing = max(float(obj.get("density", 0.4)), 0.15)
    w = max(float(obj.get("strokeWidth", 2.0)), 0.4) + 2 * float(obj.get("pullComp", 0.2))
    base = resample(pts, spacing, False)
    return _dedupe(_flag(_offset_alternating(base, w, False)))


def gen_fill(obj: dict, geom, mode: str) -> List[List[float]]:
    angle = float(obj.get("angle", 45))
    spacing = float(obj.get("density", 0.4))
    rows = scan_rows(geom, angle, spacing)
    chains = build_chains(rows)
    pull = float(obj.get("pullComp", 0.2))
    if mode != "satin":
        pull = min(pull, 0.4) * 0.5  # tatami: rows are extended by half the pull comp at each end
    return _dedupe(_emit_chains(chains, angle, mode, float(obj.get("stitchLength", 3.5)), pull, geom=geom))


def gen_fishbone(obj: dict, geom) -> List[List[float]]:
    """Fishbone / leaf satin: the shape is split along a central vein (direction = obj.angle) and each half is
    satin-stitched with stitches slanting towards the vein, like hand-worked petals and leaves."""
    vein = float(obj.get("angle", 0))
    slant = float(obj.get("fishboneSlant", 35))
    c = geom.centroid
    d = math.radians(vein)
    L = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1]) * 2 + 2
    dx, dy = math.cos(d) * L, -math.sin(d) * L
    nx, ny = -dy, dx  # normal (points to one side of the vein)
    side_a = Polygon([(c.x - dx, c.y - dy), (c.x + dx, c.y + dy), (c.x + dx + nx, c.y + dy + ny), (c.x - dx + nx, c.y - dy + ny)])
    out: List[List[float]] = []
    for k, half in enumerate((geom.intersection(side_a), geom.difference(side_a))):
        if half.is_empty or half.area < 0.05:
            continue
        ang = vein + 90 - slant if k == 0 else vein + 90 + slant
        pts = gen_fill({**obj, "angle": ang}, half, "satin")
        if pts and out:
            rev = _reverse_run(pts)  # start the second half at whichever end is nearer to where the first one ended
            if math.hypot(rev[0][0] - out[-1][0], rev[0][1] - out[-1][1]) < math.hypot(pts[0][0] - out[-1][0], pts[0][1] - out[-1][1]):
                pts = rev
            pts[0][2] = 1 if math.hypot(pts[0][0] - out[-1][0], pts[0][1] - out[-1][1]) > 1.5 else 0
        out.extend(pts)
    return out


def _longest_polygon(g):
    if g.is_empty:
        return None
    if isinstance(g, MultiPolygon):
        g = max(g.geoms, key=lambda q: q.area)
    return g if g.geom_type == "Polygon" else None


def gen_underlay(obj: dict, geom) -> List[List[float]]:
    kind = obj.get("underlay", "none")
    if kind in (None, "none") or geom is None:
        return []
    angle = float(obj.get("angle", 45))
    st = obj.get("stitchType")
    closed = obj.get("closed", True)
    if not closed and st == "satin":  # satin column: underlay follows the path itself
        pts = obj.get("points") or []
        return _dedupe(_flag(resample(pts, 2.5, False))) if kind in ("center", "edge") else []
    if kind == "center":
        # longest chord through the centroid across the stitch direction (i.e. along the column)
        c = geom.centroid
        d = math.radians(angle + 90 if st == "satin" else angle)
        L = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1]) * 2 + 2
        dx, dy = math.cos(d) * L, -math.sin(d) * L
        chord = LineString([(c.x - dx, c.y - dy), (c.x + dx, c.y + dy)]).intersection(geom)
        parts = [chord] if chord.geom_type == "LineString" else [p for p in getattr(chord, "geoms", []) if p.geom_type == "LineString"]
        if not parts:
            return []
        best = max(parts, key=lambda p: p.length)
        return _dedupe(_flag(resample(list(best.coords), 2.5, False)))
    if kind == "edge":
        inner = _longest_polygon(geom.buffer(-0.35))
        if inner is None:
            inner = _longest_polygon(geom.buffer(-0.12))
        if inner is None:
            return gen_underlay({**obj, "underlay": "center"}, geom)
        return _dedupe(_flag(resample(list(inner.exterior.coords), 2.5, True)))
    if kind == "zigzag":
        inner = geom.buffer(-0.3)
        if inner.is_empty:
            inner = geom
        ua = angle if st == "satin" else angle + 90
        rows = scan_rows(inner, ua, 2.4 if st == "satin" else 2.8)
        chains = build_chains(rows)
        return _dedupe(_emit_chains(chains, ua, "tatami", 4.0, 0.0, geom=inner))
    if kind == "tatami":  # open tatami underlay rows across the top stitch direction
        inner = geom.buffer(-0.4)
        if inner.is_empty:
            return gen_underlay({**obj, "underlay": "edge"}, geom)
        ua = angle + 90
        rows = scan_rows(inner, ua, 2.0)
        chains = build_chains(rows)
        return _dedupe(_emit_chains(chains, ua, "tatami", 3.0, 0.0, geom=inner))
    if "+" in str(kind):  # combined underlay, e.g. "edge+zigzag", "edge+tatami": first edge run, then the second layer
        out: List[List[float]] = []
        for part in str(kind).split("+"):
            seg = gen_underlay({**obj, "underlay": part}, geom)
            if seg and out:
                seg[0][2] = 1 if math.hypot(seg[0][0] - out[-1][0], seg[0][1] - out[-1][1]) > 1.5 else 0
            out.extend(seg)
        return out
    return []


def _band_network(obj: dict) -> bool:
    """Closed satin that is a network of bands (ring, border with spokes, curved band) rather than one column."""
    if not obj.get("closed", True):
        return False
    geom = build_geometry(obj)
    if geom is None or 2 * geom.area / max(geom.length, 1e-6) > 8.0:
        return False
    info = bands.band_info(geom)
    return bool(info and info.get("isBand"))


# ----------------------------------------------------------------------------- public entry point
def generate_object_stitches(obj: dict) -> dict:
    """Generate underlay + top stitches for one embroidery object."""
    st = obj.get("stitchType", "tatami")
    closed = obj.get("closed", True)
    underlay: List[List[float]] = []
    top: List[List[float]] = []
    geom = None
    phases = None
    try:
        if st == "running":
            top = gen_running(obj)
        elif st == "triple":
            top = gen_triple(obj)
        elif st == "motif":
            top = gen_motif(obj)
        elif st == "manual":
            top = gen_manual(obj)
        elif st == "applique":
            geom = build_geometry({**obj, "closed": True})
            phases = applique_phases(obj, geom)
            top = [p for ph in phases for p in ph]
        elif st == "zigzag":
            top = gen_zigzag(obj)
        elif st == "satin" and not closed:
            geom = build_geometry(obj)
            underlay = gen_underlay(obj, geom)
            top = gen_satin_column(obj)
        elif st == "fishbone":
            geom = build_geometry(obj)
            if geom is not None:
                ul = obj.get("underlay", "none")
                follow = obj.get("followShape", True)
                if ul == "center" and follow:
                    underlay = turning.spine_walk(obj, geom) or gen_underlay({**obj, "stitchType": "tatami"}, geom)
                elif ul in ("center", "edge"):
                    underlay = gen_underlay({**obj, "stitchType": "tatami"}, geom)
                top = (turning.turning_fishbone(obj, geom) if follow else None) or gen_fishbone(obj, geom)
        elif st == "radial":
            geom = build_geometry({**obj, "closed": True})
            if geom is not None:
                top = bands.radial_satin(obj, geom) or gen_fill(obj, geom, "satin")
                if obj.get("underlay", "none") not in (None, "none"):
                    underlay = gen_underlay({**obj, "stitchType": "tatami", "underlay": "edge"}, geom)
        elif st == "satin" and obj.get("followShape", True):
            geom = build_geometry(obj)
            band = bands.band_satin(obj, geom) if (geom is not None and _band_network(obj)) else None
            if band:
                underlay, top = band
            elif geom is not None:
                top = turning.turning_satin(obj, geom)
                if top is None:
                    top = gen_fill(obj, geom, "satin")
                    underlay = gen_underlay(obj, geom)
                elif obj.get("underlay", "none") == "center":
                    underlay = turning.spine_walk(obj, geom) or []
                else:
                    underlay = gen_underlay(obj, geom)
        elif st in ("satin", "tatami"):
            geom = build_geometry(obj)
            if geom is not None:
                underlay = gen_underlay(obj, geom)
                top = gen_fill(obj, geom, st)
    except Exception as e:  # never let one bad object break the whole design
        return {"underlay": [], "top": [], "error": str(e), "count": 0, "length": 0.0}
    if st not in ("manual", "applique"):
        top = _dedupe(top)
        underlay, top = apply_entry_exit(obj, underlay, top)
    if underlay and top and math.hypot(underlay[-1][0] - top[0][0], underlay[-1][1] - top[0][1]) > 1.5:
        top[0][2] = 1  # underlay -> top is a travel move, not a (long) stitch
    all_pts = underlay + top
    count = sum(1 for s in all_pts if s[2] == 0)
    length = 0.0
    for a, b in zip(all_pts, all_pts[1:]):
        if b[2] == 0:
            length += math.hypot(b[0] - a[0], b[1] - a[1])
    res = {"underlay": underlay, "top": top, "count": count, "length": round(length, 2)}
    if phases:
        res["stops"] = [len(phases[0]), len(phases[0]) + len(phases[1])]  # indices in top where the machine stops (applique)
    if top:
        res["entry"] = [float(v) for v in (underlay or top)[0][:2]]
        res["exit"] = [float(v) for v in top[-1][:2]]
    return res


def _reverse_run(pts: List[List[float]]) -> List[List[float]]:
    """Reverse a stitch list keeping jump flags attached to the move INTO a point."""
    if not pts:
        return pts
    r = [list(p) for p in pts[::-1]]
    flags = [p[2] for p in pts]
    for i in range(len(r)):
        r[i][2] = flags[len(pts) - i] if i > 0 else 0  # move into r[i] was the move out of pts[n-i] -> flag of pts[n-i]
    return r


def apply_entry_exit(obj: dict, underlay: List[List[float]], top: List[List[float]]):
    """Honour entry/exit points: pick the stitch direction (forward/reversed) and, for closed running outlines, the
    start point, so the object starts near `entry` and ends near `exit` (fewer/shorter jumps between objects)."""
    entry, exit_ = obj.get("entry"), obj.get("exit")
    if not top or (not entry and not exit_):
        return underlay, top
    d = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1]) if p and q else 0.0
    st = obj.get("stitchType")
    if st in ("running", "triple", "motif") and obj.get("closed", True) and not underlay and entry and not any(p[2] for p in top[1:]):
        # closed outline: rotate the loop so it starts at the stitch nearest to entry
        ring = top[:-1] if len(top) > 2 and d(top[0], top[-1]) < 0.05 else top
        k = min(range(len(ring)), key=lambda i: d(ring[i], entry))
        top = ring[k:] + ring[:k] + [list(ring[k])]
        top[0][2] = 0
        return underlay, top
    first = (underlay or top)[0]
    last = top[-1]
    keep = d(first, entry) + d(last, exit_)
    rt = _reverse_run(top)
    ru = _reverse_run(underlay) if underlay else []
    alt_first = (ru or rt)[0] if not underlay else underlay[0]
    if underlay:
        # underlay stays first; underlay and top may each be reversed. The hand-over underlay -> top is a jump INSIDE
        # the object (e.g. a centre-walk underlay ending at a leaf tip, top starting at the base): weighted higher.
        cost = lambda U, T: d(U[0], entry) + 1.5 * math.hypot(U[-1][0] - T[0][0], U[-1][1] - T[0][1]) + d(T[-1], exit_)
        c0 = cost(underlay, top)
        best = min(((cost(U, T), i) for i, (U, T) in enumerate(((underlay, top), (underlay, rt), (ru, top), (ru, rt)))),
                   key=lambda t: t[0])
        if best[0] + 0.5 < c0:
            return ((underlay, top), (underlay, rt), (ru, top), (ru, rt))[best[1]]
        return underlay, top
    alt = d(alt_first, entry) + d(rt[-1], exit_)
    return (underlay, rt) if alt + 0.5 < keep else (underlay, top)
