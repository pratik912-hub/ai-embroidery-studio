"""Rule-based quality checker + stitch recommendation. Every issue carries an optional machine-readable fix."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from .colors import reduce_palette
from .compile import design_stats, get_stitches, machine_of, ordered
from .optimize import evaluate_order, footprint, optimize_order, overlap_pairs
from .stitches import build_geometry


def shape_metrics(obj: dict) -> Optional[dict]:
    g = build_geometry(obj)
    if g is None:
        return None
    rect = g.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = list(rect.exterior.coords)
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    long_v, long_l, short_l = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
    long_axis = math.degrees(math.atan2(-long_v[1], long_v[0])) % 180
    mean_w = 2 * g.area / max(g.length, 1e-6)
    return {"area": g.area, "longAxis": long_axis, "length": long_l, "width": short_l,
            "meanWidth": mean_w, "elongation": long_l / max(short_l, 1e-6)}


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def recommend_stitch(obj: dict) -> dict:
    """Rule-based stitch recommendation (not an AI model)."""
    m = shape_metrics(obj) if obj.get("closed", True) else None
    if not obj.get("closed", True):
        sw = float(obj.get("strokeWidth", 2))
        if sw < 1.2:
            return {"stitchType": "running", "reason": "Open thin path: a running stitch follows it cleanly.", "params": {"stitchLength": 2.5}}
        return {"stitchType": "satin", "reason": f"Open path with {sw:.1f} mm stroke width: satin column along the path.",
                "params": {"density": 0.4, "underlay": "center" if sw > 2.5 else "none"}}
    if m is None:
        return {"stitchType": "running", "reason": "Geometry too small/degenerate for fills; use a running stitch outline.", "params": {}}
    w = m["meanWidth"]
    if w < 1.2:
        return {"stitchType": "running", "reason": f"Mean width {w:.1f} mm is too thin to satin/fill: use running stitch.", "params": {"stitchLength": 2.5}}
    if 2.0 < w <= 14 and m["elongation"] >= 1.4 and obj.get("category") in ("petal", "leaf", "bud"):
        return {"stitchType": "fishbone", "reason": f"Petal/leaf shape (~{w:.1f} mm wide, {m['elongation']:.1f}:1): fishbone (leaf) satin with a centre vein looks like hand-worked petals.",
                "params": {"angle": round(m["longAxis"], 1), "underlay": "center" if w > 3 else "none", "density": 0.45}}
    if w <= 6.5 and m["elongation"] >= 1.8:
        return {"stitchType": "satin", "reason": f"Narrow elongated shape (~{w:.1f} mm wide, {m['elongation']:.1f}:1): satin gives a smooth, raised column.",
                "params": {"angle": round((m["longAxis"] + 90) % 180, 1), "underlay": "center" if w > 2.5 else "none", "density": 0.4}}
    if w <= 3.0:
        return {"stitchType": "satin", "reason": f"Small shape (~{w:.1f} mm): satin is neater than a tatami fill.",
                "params": {"angle": round((m["longAxis"] + 90) % 180, 1), "underlay": "none", "density": 0.4}}
    return {"stitchType": "tatami", "reason": f"Wide area (~{w:.1f} mm mean width): too wide for satin (loose stitches); use tatami fill.",
            "params": {"angle": round(m["longAxis"], 1) if m["elongation"] > 1.5 else 45, "underlay": "edge" if m["area"] > 30 else "none", "density": 0.4}}


def _name(o):
    return o.get("name") or o.get("id")


def check_design(design: dict) -> dict:
    machine = machine_of(design)
    objs = design.get("objects", [])
    stats = design_stats(design)
    issues: List[dict] = []
    seq = [0]

    def add(sev, code, title, msg, ids=None, fix=None):
        seq[0] += 1
        issues.append({"id": f"{code}-{seq[0]}", "severity": sev, "code": code, "title": title, "message": msg,
                       "objectIds": ids or [], "fix": fix})

    # 1. hoop / max design area
    w, h = stats["widthMm"], stats["heightMm"]
    if w > machine["maxWidth"] or h > machine["maxHeight"] or w > machine["hoopWidth"] or h > machine["hoopHeight"]:
        add("error", "hoop", "Design exceeds embroidery area",
            f"Design is {w:.1f} x {h:.1f} mm; limit is {min(machine['maxWidth'], machine['hoopWidth']):.0f} x {min(machine['maxHeight'], machine['hoopHeight']):.0f} mm.",
            fix={"label": "Scale design to fit", "ops": [{"kind": "fitToHoop"}]})
    # 2. stitch count
    if stats["stitches"] > machine["maxStitches"]:
        add("error", "stitchcount", "Excessive stitch count",
            f"{stats['stitches']:,} stitches exceeds the configured limit of {machine['maxStitches']:,}. Reduce density or design size.",
            fix={"label": "Reduce density 20% (all fills)", "ops": [{"kind": "scaleProp", "prop": "density", "factor": 1.25, "types": ["tatami", "satin", "fishbone"]}]})
    # 3. colours
    if stats["threadColors"] > machine["needles"]:
        mapping = reduce_palette({c: sum(get_stitches(o)["count"] for o in objs if (o.get("color") or "").lower() == c) for c in stats["colors"]}, machine["needles"])
        ops = [{"kind": "set", "ids": [o["id"] for o in objs if (o.get("color") or "").lower() == old], "props": {"color": new}}
               for old, new in mapping.items() if old != new]
        add("error", "colors", "More colours than needles",
            f"{stats['threadColors']} thread colours but only {machine['needles']} needles configured.",
            fix={"label": f"Merge to {machine['needles']} colours", "ops": ops})
    elif stats["colorChanges"] > 12:
        add("warn", "colorchanges", "Many colour changes",
            f"{stats['colorChanges']} colour changes. Each costs roughly 30 s of production time (estimate).",
            fix={"label": "Optimise sequence", "ops": [{"kind": "setSequence", "order": optimize_order(objs)}]})
    # 4. jumps / trims
    if stats["jumps"] > machine["maxJumps"]:
        add("warn", "jumps", "Excessive jumps", f"{stats['jumps']} jumps (limit {machine['maxJumps']}). Re-ordering objects may reduce travel.",
            fix={"label": "Optimise sequence", "ops": [{"kind": "setSequence", "order": optimize_order(objs)}]})
    if stats["trims"] > machine["maxTrims"]:
        add("warn", "trims", "Excessive trims", f"{stats['trims']} trims (limit {machine['maxTrims']}).",
            fix={"label": "Optimise sequence", "ops": [{"kind": "setSequence", "order": optimize_order(objs)}]})
    # 5. per-object checks
    for o in ordered(objs):
        r = get_stitches(o)
        if r["count"] == 0:
            add("warn", "empty", "Object produces no stitches", f"'{_name(o)}' is too small/degenerate to stitch.", [o["id"]],
                {"label": "Delete object", "ops": [{"kind": "delete", "ids": [o["id"]]}]})
            continue
        closed = o.get("closed", True)
        m = shape_metrics(o)
        # small
        if closed and m and (m["width"] < 1.0 or m["area"] < 1.5):
            add("warn", "small", "Very small object",
                f"'{_name(o)}' is {m['length']:.1f} x {m['width']:.1f} mm; may not stitch cleanly.", [o["id"]],
                {"label": "Delete object", "ops": [{"kind": "delete", "ids": [o["id"]]}]})
        # density
        d = float(o.get("density", 0.4))
        if o.get("stitchType") in ("satin", "tatami", "fishbone") and d < 0.3:
            add("warn", "dense", "Stitch density too high",
                f"'{_name(o)}' row spacing {d:.2f} mm (<0.30) risks puckering and thread breaks.", [o["id"]],
                {"label": "Set spacing 0.40 mm", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"density": 0.4}}]})
        elif o.get("stitchType") in ("satin", "tatami", "fishbone") and d > 0.8:
            add("info", "sparse", "Stitch density very low", f"'{_name(o)}' row spacing {d:.2f} mm leaves visible gaps.", [o["id"]],
                {"label": "Set spacing 0.45 mm", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"density": 0.45}}]})
        # long stitches
        longest = 0.0
        pts = r["underlay"] + r["top"]
        for a, b in zip(pts, pts[1:]):
            if b[2] == 0:
                longest = max(longest, math.hypot(b[0] - a[0], b[1] - a[1]))
        if longest > machine["maxStitchLength"]:
            add("error", "longstitch", "Stitch too long",
                f"'{_name(o)}' has a {longest:.1f} mm stitch (machine max {machine['maxStitchLength']} mm); export splits it into shorter stitches, but the look/strength changes.", [o["id"]],
                {"label": "Switch to tatami (breaks stitches)", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"stitchType": "tatami"}}]} if o.get("stitchType") == "satin" else None)
        elif o.get("stitchType") == "satin" and closed and longest > 7.5 and o.get("followShape") is False:
            add("warn", "widesatin", "Satin too wide",
                f"'{_name(o)}' has stitches up to {longest:.1f} mm; wide satins snag. Tatami is safer above ~7 mm.", [o["id"]],
                {"label": "Switch to tatami", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"stitchType": "tatami"}}]})
        # direction
        if closed and m and o.get("stitchType") == "satin" and m["elongation"] > 2.2 and angle_diff(float(o.get("angle", 0)), m["longAxis"]) < 25:
            new_a = round((m["longAxis"] + 90) % 180, 1)
            add("warn", "direction", "Stitch direction runs along the shape",
                f"'{_name(o)}' satin stitches run along its length; across the width is stronger and smoother.", [o["id"]],
                {"label": f"Set angle {new_a}°", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"angle": new_a}}]})
        # type recommendation
        rec = recommend_stitch(o)
        if closed and rec["stitchType"] != o.get("stitchType") and o.get("stitchType") in ("satin", "tatami") and r["count"] > 0:
            if not (o.get("stitchType") == "satin" and rec["stitchType"] == "tatami" and longest <= 7.5):
                add("info", "stitchtype", "Suggested stitch type", f"'{_name(o)}': {rec['reason']}", [o["id"]],
                    {"label": f"Use {rec['stitchType']}", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"stitchType": rec["stitchType"], **rec["params"]}}]})
        # underlay
        if closed and m and o.get("stitchType") in ("satin", "tatami", "fishbone") and o.get("underlay", "none") == "none" and m["area"] > 40:
            add("info", "underlay", "Large area without underlay", f"'{_name(o)}' ({m['area']:.0f} mm²) usually needs edge/zigzag underlay for stability.", [o["id"]],
                {"label": "Add edge underlay", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"underlay": "edge"}}]})
    # 6. overlaps
    filled = [o for o in ordered(objs) if o.get("closed", True) and o.get("stitchType") in ("satin", "tatami", "fishbone") and get_stitches(o)["count"]]
    for a, b, area in overlap_pairs(filled, 1.0):
        small = min(a, b, key=lambda o: (build_geometry(o).area))
        smaller_area = build_geometry(small).area
        if area / max(smaller_area, 1e-6) < 0.1:
            continue
        same = (a.get("color") or "").lower() == (b.get("color") or "").lower()
        order_ids = [o["id"] for o in ordered(objs)]
        fix = None
        big = a if small is b else b
        if order_ids.index(small["id"]) < order_ids.index(big["id"]):
            order_ids.remove(small["id"])
            order_ids.insert(order_ids.index(big["id"]) + 1, small["id"])
            fix = {"label": "Stitch smaller object last", "ops": [{"kind": "setSequence", "order": order_ids}]}
        add("warn", "overlap", "Overlapping objects",
            f"'{_name(a)}' and '{_name(b)}' overlap by {area:.1f} mm²" + (" (same colour: double stitching)." if same else ". Stitch order controls which one shows."),
            [a["id"], b["id"]], fix)
    # 7. sequence optimisation benefit
    if len(objs) > 2:
        order = optimize_order(objs)
        base, new = evaluate_order(design, order)
        saved_j = base["jumps"] - new["jumps"]
        saved_c = base["colorChanges"] - new["colorChanges"]
        if saved_j + saved_c * 3 >= 3:
            add("info", "sequence", "Sequence can be optimised",
                f"Re-ordering would cut jumps {base['jumps']}→{new['jumps']}, trims {base['trims']}→{new['trims']}, colour changes {base['colorChanges']}→{new['colorChanges']}.",
                fix={"label": "Apply optimised sequence", "ops": [{"kind": "setSequence", "order": order}]})
    return {"stats": stats, "issues": issues}
