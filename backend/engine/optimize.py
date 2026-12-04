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


def overlap_pairs(objects: List[dict], min_area: float = 0.2):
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
            if area >= min_area:
                out.append((a, b, area))
    return out


def optimize_order(objects: List[dict]) -> List[str]:
    objs = [o for o in ordered(objects) if get_stitches(o)["count"] > 0]
    idx = {o["id"]: i for i, o in enumerate(objs)}
    preds = {o["id"]: set() for o in objs}
    for a, b, _ in overlap_pairs(objs):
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
        nxt = min(pool, key=lambda o: math.hypot(start_of(o)[0] - cur_pos[0], start_of(o)[1] - cur_pos[1]))
        order.append(nxt["id"])
        done.add(nxt["id"])
        remaining.pop(nxt["id"])
        cur_pos = end_of(nxt)
        cur_col = (nxt.get("color") or "").lower()
    # objects with no stitches keep trailing positions
    order += [o["id"] for o in ordered(objects) if o["id"] not in order]
    return order


def evaluate_order(design: dict, order: List[str]):
    machine = machine_of(design)
    by_id = {o["id"]: dict(o) for o in design["objects"]}
    cur = [dict(o) for o in design["objects"]]
    base = stream_stats(compile_stream(cur, machine), machine)
    for i, oid in enumerate(order):
        by_id[oid]["sequence"] = i
    new = stream_stats(compile_stream(list(by_id.values()), machine), machine)
    return base, new
