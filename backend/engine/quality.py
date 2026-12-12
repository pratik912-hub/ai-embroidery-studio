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


def recommend_stitch(obj: dict, fabric: Optional[str] = None) -> dict:
    """Rule-based stitch recommendation (not an AI model). Uses the same digitizing rules as the pipeline
    (engine/autoparams.py) so the checker never contradicts what auto-digitizing chose."""
    from .autoparams import auto_params
    keys = ("stitchType", "angle", "density", "underlay", "stitchLength", "strokeWidth", "pullComp", "followShape", "fishboneSlant", "satinSplit",
            "radialInner", "longShort")
    r = auto_params(dict(obj, meta=dict(obj.get("meta") or {})), fabric)
    params = {k: r[k] for k in keys if k in r and k != "stitchType" and r.get(k) is not None}
    reason = (r.get("meta") or {}).get("stitchReason") or "geometry too small/degenerate: running stitch"
    unc = (r.get("meta") or {}).get("uncertain") or []
    return {"stitchType": r.get("stitchType", "running"), "reason": reason + (f" (uncertain: {'; '.join(unc)})" if unc else ""), "params": params}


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
            fix={"label": "Reduce density 20% (all fills)", "ops": [{"kind": "scaleProp", "prop": "density", "factor": 1.25, "types": ["tatami", "satin", "fishbone", "radial"]}]})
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
        if o.get("stitchType") in ("satin", "tatami", "fishbone", "radial") and d < 0.3:
            add("warn", "dense", "Stitch density too high",
                f"'{_name(o)}' row spacing {d:.2f} mm (<0.30) risks puckering and thread breaks.", [o["id"]],
                {"label": "Set spacing 0.40 mm", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"density": 0.4}}]})
        elif o.get("stitchType") in ("satin", "tatami", "fishbone", "radial") and d > 0.8:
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
        rec = recommend_stitch(o, design.get("fabric"))
        if closed and rec["stitchType"] != o.get("stitchType") and o.get("stitchType") in ("satin", "tatami") and r["count"] > 0:
            if not (o.get("stitchType") == "satin" and rec["stitchType"] in ("tatami", "fishbone") and longest <= 7.5):
                add("info", "stitchtype", "Suggested stitch type", f"'{_name(o)}': {rec['reason']}", [o["id"]],
                    {"label": f"Use {rec['stitchType']}", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"stitchType": rec["stitchType"], **rec["params"]}}]})
        # underlay
        if closed and m and o.get("stitchType") in ("satin", "tatami", "fishbone", "radial") and o.get("underlay", "none") == "none" and m["area"] > 40 and m["meanWidth"] >= 2.5:
            add("info", "underlay", "Large area without underlay", f"'{_name(o)}' ({m['area']:.0f} mm²) usually needs edge/zigzag underlay for stability.", [o["id"]],
                {"label": "Add edge underlay", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"underlay": "edge"}}]})
    # 5b. design-wide stitch checks
    min_len = float(machine.get("minStitchLength", 0.3))
    short_by_obj = {}
    for o in ordered(objs):
        if o.get("stitchType") in ("manual",):
            continue
        r = get_stitches(o)
        pts = r["underlay"] + r["top"]
        n_short = sum(1 for a, b in zip(pts, pts[1:]) if b[2] == 0 and 0.05 < math.hypot(b[0] - a[0], b[1] - a[1]) < min_len)
        if n_short > max(8, 0.05 * max(r["count"], 1)):
            short_by_obj[o["id"]] = n_short
    if short_by_obj:
        add("warn", "shortstitch", "Many very short stitches",
            f"{len(short_by_obj)} object(s) have many stitches shorter than {min_len} mm (thread breaks, bird-nesting). Usually narrow satin ends: increase spacing or use running stitch for the thinnest parts.",
            list(short_by_obj), None)
    for o in ordered(objs):
        if o.get("stitchType") == "satin" and o.get("closed", True):
            m = shape_metrics(o)
            if m and m["meanWidth"] > 10 and m["elongation"] < 3:
                add("warn", "satinwidth", "Satin area too wide",
                    f"'{_name(o)}' is ~{m['meanWidth']:.0f} mm wide; even split satin looks loose there. Tatami is the usual choice.", [o["id"]],
                    {"label": "Use tatami", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"stitchType": "tatami", "underlay": "edge+tatami", "density": 0.4}}]})
        if o.get("stitchType") == "applique" and float(o.get("strokeWidth", 3)) < 2:
            add("warn", "applique", "Applique cover too narrow", f"'{_name(o)}' cover satin is {float(o.get('strokeWidth', 3)):.1f} mm; 2.5-4 mm hides the raw fabric edge.", [o["id"]],
                {"label": "Cover width 3 mm", "ops": [{"kind": "set", "ids": [o["id"]], "props": {"strokeWidth": 3.0}}]})
    plan = stats.get("needlePlan", [])
    by_needle = {}
    for b in plan:
        by_needle.setdefault(b["needle"], set()).add(b["color"])
    shared = {n: c for n, c in by_needle.items() if len(c) > 1}
    if shared:
        add("warn", "needleshare", "Needle shared by several colours",
            "Needle(s) " + ", ".join(str(n) for n in sorted(shared)) + " must be re-threaded during the run (more colours than needles, or a needle map conflict).")
    unc = [o for o in objs if (o.get("meta") or {}).get("uncertain")]
    if unc:
        kinds = {}
        for o in unc:
            for u in o["meta"]["uncertain"]:
                kinds[u] = kinds.get(u, 0) + 1
        top = sorted(kinds.items(), key=lambda kv: -kv[1])[:3]
        add("info", "uncertain", f"{len(unc)} object(s) need a designer's review",
            "The photo cannot show everything: " + "; ".join(f"{k} ({v})" for k, v in top) + ". Select them and check stitch type/angle.",
            [o["id"] for o in unc], {"label": "Select them", "ops": [{"kind": "select", "ids": [o["id"] for o in unc]}]})
    # 6. overlaps
    filled = [o for o in ordered(objs) if o.get("closed", True) and o.get("stitchType") in ("satin", "tatami", "fishbone", "radial") and get_stitches(o)["count"]]
    for a, b, area in overlap_pairs(filled, 1.0):
        small = min(a, b, key=lambda o: (build_geometry(o).area))
        smaller_area = build_geometry(small).area
        if area / max(smaller_area, 1e-6) < 0.1:
            continue
        try:  # thin boundary strips are intentional (fills are grown ~0.25 mm under neighbours/outlines so no fabric shows)
            inter = build_geometry(a).intersection(build_geometry(b))
            if inter.length > 0 and 2 * inter.area / inter.length < 0.8:
                continue
        except Exception:
            pass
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
