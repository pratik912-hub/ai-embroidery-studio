"""Automatic, machine-safe corrections applied after auto-digitizing (no human in the loop).

Only fixes a professional digitizer would always make and that cannot make a design worse:
  * delete line pieces too short to form a visible line (they only add trims)
  * clamp fill spacing to 0.30-0.80 mm (denser breaks thread / puckers; sparser shows fabric)
  * satin wider than a satin can hold (mean width > 8 mm, fixed angle) -> tatami with underlay
  * fixed-angle satin whose stitches run ALONG an elongated shape   -> turn stitches across it
  * large fill without underlay                                     -> edge underlay
  * objects that produce no stitches                                -> delete (after stitch generation)
Returns a list of human-readable notes (one per kind of fix) so the user sees what was changed.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import List

from .quality import angle_diff, shape_metrics

FILL_TYPES = ("satin", "tatami", "fishbone", "radial")


def _line_length(o: dict) -> float:
    P = o.get("points") or []
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(P, P[1:]))


def auto_fix(objects: List[dict], min_line_mm: float = 1.5) -> List[str]:
    done: Counter = Counter()
    keep = []
    for o in objects:
        if not o.get("closed", True):
            if _line_length(o) < min_line_mm and o.get("category") != "bead-row":
                done["deleted line pieces shorter than %.1f mm" % min_line_mm] += 1
                continue
            keep.append(o)
            continue
        st = o.get("stitchType")
        if st in FILL_TYPES:
            d = float(o.get("density", 0.4))
            if d < 0.3:
                o["density"] = 0.3
                done["fill spacing raised to 0.30 mm (thread breaks / puckering)"] += 1
            elif d > 0.8:
                o["density"] = 0.6
                done["fill spacing lowered to 0.60 mm (fabric showing through)"] += 1
        m = shape_metrics(o) if st in FILL_TYPES else None
        if m and st == "satin" and o.get("followShape") is False and m["meanWidth"] > 8.0 and o.get("category") != "dot":
            o.update({"stitchType": "tatami", "underlay": "edge+tatami", "density": 0.4})
            done["satin wider than 8 mm changed to tatami"] += 1
        elif m and st == "satin" and o.get("followShape") is False and m["elongation"] > 2.2 \
                and angle_diff(float(o.get("angle", 0)), m["longAxis"]) < 25:
            o["angle"] = round((m["longAxis"] + 90) % 180, 1)
            done["satin stitches turned across the shape"] += 1
        if m and st in FILL_TYPES and o.get("underlay", "none") == "none" and m["area"] > 40 and m["meanWidth"] >= 2.5:
            o["underlay"] = "edge"
            done["edge underlay added to large fills"] += 1
        keep.append(o)
    objects[:] = keep
    return [f"{v} x {k}" for k, v in done.items()]


def drop_empty(objects: List[dict], get_stitches) -> int:
    """Delete objects whose generator produced no stitches (degenerate slivers)."""
    keep = [o for o in objects if get_stitches(o)["count"] > 0]
    n = len(objects) - len(keep)
    objects[:] = keep
    return n
