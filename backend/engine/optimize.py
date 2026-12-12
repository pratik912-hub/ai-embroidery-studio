"""Sequence optimisation: fewer colour changes and shorter jumps while keeping stacking order
of overlapping objects (an object that was stitched before an overlapping one stays before it)."""
from __future__ import annotations

import math
from typing import List

from shapely.geometry import LineString

from .compile import get_stitches, ordered, compile_stream, stream_stats, machine_of
from .stitches import build_geometry


def footprint(obj: dict):
    g = build_geometry(obj)
    if g is not None:
        return g
    pts = obj.get("points") or []
    if len(pts) >= 2:
        return LineString(pts).buffer(0.4)
    return None


def overlap_pairs(objects: List[dict], min_area: float = 0.2, min_frac: float = 0.0):
    """Pairs of objects whose footprints overlap by >= min_area mm2 and >= min_frac of the smaller footprint
    (min_frac > 0 ignores mere edge contact between neighbouring fills that were grown into each other)."""
    fps = [(o, footprint(o)) for o in objects]
    out = []
    for i in range(len(fps)):
        a, ga = fps[i]
        if ga is None:
            continue
        for j in range(i + 1, len(fps)):
            b, gb = fps[j]
            if gb is None or not ga.intersects(gb):
                continue
            try:
                area = ga.intersection(gb).area
            except Exception:
                area = 0
            if area >= min_area and (min_frac <= 0 or area >= min_frac * min(ga.area, gb.area)):
                out.append((a, b, area))
    return out


def optimize_order(objects: List[dict], min_frac: float = 0.0) -> List[str]:
    objs = [o for o in ordered(objects) if get_stitches(o)["count"] > 0]
    idx = {o["id"]: i for i, o in enumerate(objs)}
    preds = {o["id"]: set() for o in objs}
    for a, b, _ in overlap_pairs(objs, min_frac=min_frac):
        first, second = (a, b) if idx[a["id"]] < idx[b["id"]] else (b, a)
        preds[second["id"]].add(first["id"])
    done, order = set(), []
    cur_pos, cur_col = (0.0, 0.0), None
    remaining = {o["id"]: o for o in objs}

    def start_of(o):
        pts = get_stitches(o)["underlay"] + get_stitches(o)["top"]
        return pts[0][:2]

    def end_of(o):
        pts = get_stitches(o)["underlay"] + get_stitches(o)["top"]
        return pts[-1][:2]

    while remaining:
        avail = [o for oid, o in remaining.items() if preds[oid] <= done]
        if not avail:  # cycle guard (cannot happen with index-ordered edges)
            avail = list(remaining.values())
        same = [o for o in avail if (o.get("color") or "").lower() == cur_col] if cur_col else []
        pool = same or avail
        if not same and cur_col:
            # moving to a new colour: choose the colour with the most currently-available objects
            by_col = {}
            for o in avail:
                by_col.setdefault((o.get("color") or "").lower(), []).append(o)
            best_col = max(by_col, key=lambda c: len(by_col[c]))
            pool = by_col[best_col]
        # an object can be sewn in either direction (auto start/end flips it): distance to its nearer end
        dist = lambda o, p: math.hypot(p[0] - cur_pos[0], p[1] - cur_pos[1])
        nxt = min(pool, key=lambda o: min(dist(o, start_of(o)), dist(o, end_of(o))))
        order.append(nxt["id"])
        done.add(nxt["id"])
        remaining.pop(nxt["id"])
        cur_pos = end_of(nxt) if dist(nxt, start_of(nxt)) <= dist(nxt, end_of(nxt)) else start_of(nxt)
        cur_col = (nxt.get("color") or "").lower()
    # objects with no stitches keep trailing positions
    order += [o["id"] for o in ordered(objects) if o["id"] not in order]
    return order


def auto_entry_exit(objects: List[dict], order: List[str]) -> dict:
    """Auto start/end (like 'auto start and end' in digitizing software): each object should start where the previous
    one ended and end towards the next one, so connections become short (stitched or trimmed less often).
    Returns {id: {"entry": [x,y], "exit": [x,y]}}; the stitch generator picks direction/start point from them."""
    by_id = {o["id"]: o for o in objects}
    seq = [by_id[i] for i in order if i in by_id and get_stitches(by_id[i])["count"] > 0]
    out = {}
    prev_end = None
    for k, o in enumerate(seq):
        nxt = seq[k + 1] if k + 1 < len(seq) else None
        g = footprint(o)
        entry = None
        if prev_end is not None and g is not None:
            from shapely.geometry import Point
            from shapely.ops import nearest_points
            entry = list(nearest_points(g, Point(prev_end))[0].coords[0])
        exit_ = None
        if nxt is not None:
            gn = footprint(nxt)
            if gn is not None and g is not None:
                from shapely.ops import nearest_points
                exit_ = list(nearest_points(g, gn)[0].coords[0])
        rec = {"entry": [round(v, 2) for v in entry] if entry else None, "exit": [round(v, 2) for v in exit_] if exit_ else None}
        out[o["id"]] = rec
        r = get_stitches({**o, **{k2: v for k2, v in rec.items() if v}})
        prev_end = r["top"][-1][:2] if r["top"] else prev_end
    return out


def evaluate_order(design: dict, order: List[str], entry_exit: dict = None):
    machine = machine_of(design)
    by_id = {o["id"]: dict(o) for o in design["objects"]}
    cur = [dict(o) for o in design["objects"]]
    base = stream_stats(compile_stream(cur, machine), machine)
    for oid, rec in (entry_exit or {}).items():
        if oid in by_id:
            by_id[oid].update({k: v for k, v in rec.items() if v})
    for i, oid in enumerate(order):
        by_id[oid]["sequence"] = i
    new = stream_stats(compile_stream(list(by_id.values()), machine), machine)
    return base, new
