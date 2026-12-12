"""Digitizing rules: choose stitch type + parameters per object from its measured geometry and the fabric.

This is where the "digitizer knowledge" lives (rule-based, documented, editable). Every decision is written to
obj.meta.stitchReason, and anything that a photo cannot show reliably is listed in obj.meta.uncertain so the
editor can flag it for the designer.

Rules of thumb used (common industry practice, not measured on a machine here):
  * satin column width 1-7 mm (split satin up to ~10 mm); narrower than ~1 mm -> run/bean; wider -> tatami
  * satin spacing 0.30-0.45 mm (tighter for narrow columns), tatami spacing ~0.40 mm, stitch length 3-4 mm
  * underlay: none < 2 mm, centre walk 2-3.5 mm, edge walk (+zigzag) for wider satins, edge + tatami underlay for fills
  * pull compensation grows with column width and with fabric stretch
  * line work: running 2-2.5 mm (shorter on tight curves), triple run (bean) for bold outlines,
    satin column for lines wider than ~1.2 mm
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

# Fabric profiles: multipliers/offsets on the base rules. Editable starting points, NOT validated by stitch-outs.
FABRICS: Dict[str, dict] = {
    "Cotton (medium)": {"spacing": 1.00, "pull": 1.0, "length": 1.00, "underlay": "normal", "note": "Stable woven: baseline values."},
    "Silk / georgette (light)": {"spacing": 1.12, "pull": 0.8, "length": 0.90, "underlay": "light", "note": "Light fabric: less density, lighter underlay."},
    "Chiffon / net (very light)": {"spacing": 1.25, "pull": 0.7, "length": 0.85, "underlay": "light", "note": "Very light/sheer: open density; use tear-away/water-soluble stabiliser."},
    "Velvet / pile": {"spacing": 0.95, "pull": 1.4, "length": 1.00, "underlay": "heavy", "note": "Pile: heavier underlay to flatten pile, extra pull comp."},
    "Denim / canvas (heavy)": {"spacing": 0.90, "pull": 1.2, "length": 1.10, "underlay": "normal", "note": "Heavy woven: can take more density."},
    "Knit / lycra (stretch)": {"spacing": 1.05, "pull": 1.6, "length": 0.90, "underlay": "heavy", "note": "Stretch: strong pull comp + underlay, cut-away stabiliser."},
}
DEFAULT_FABRIC = "Cotton (medium)"


def fabric_profile(name: Optional[str]) -> dict:
    return FABRICS.get(name or DEFAULT_FABRIC, FABRICS[DEFAULT_FABRIC])


def _r(v: float, d: int = 2) -> float:
    return round(float(v), d)


def _path_stats(pts) -> dict:
    p = np.asarray(pts, float)
    if len(p) < 2:
        return {"length": 0.0, "turn": 0.0}
    seg = np.diff(p, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    d = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    return {"length": float(L.sum()), "turn": float(d.sum() / max(L.sum(), 1e-6))}  # radians per mm


def choose_line(o: dict, fab: dict) -> dict:
    """Open centre-line paths (outlines, stems, border rows)."""
    meta = o.setdefault("meta", {})
    w = float(meta.get("widthMm", o.get("strokeWidth", 0.8)) or 0.8)
    ps = _path_stats(o.get("points", []))
    curvy = ps["turn"] > 0.25
    run_len = 1.8 if curvy else 2.3
    unc = list(meta.get("uncertain", []))
    # professional files sew fine lines over ~1 mm (rope / stem-stitch look) as narrow satin; triple run below that
    if w > 1.0:
        sw = min(max(w, 1.1), 7.0)
        o.update({"stitchType": "satin", "strokeWidth": _r(sw), "density": _r((0.32 if sw < 2 else 0.38) * fab["spacing"]),
                  "underlay": "center" if sw >= 2.0 else "none", "pullComp": _r(min(0.4, (0.1 + 0.03 * sw) * fab["pull"])), "stitchLength": 2.5})
        meta["stitchReason"] = f"line ~{w:.1f} mm wide: satin column along the centre line (width measured from the photo)"
    elif w >= 0.75 or o.get("category") in ("border",):
        o.update({"stitchType": "triple", "stitchLength": _r(run_len * fab["length"]), "strokeWidth": _r(w), "underlay": "none"})
        meta["stitchReason"] = f"bold line (~{w:.1f} mm): triple run (bean stitch) so it reads like the hand outline"
    else:
        o.update({"stitchType": "running", "stitchLength": _r(run_len * fab["length"]), "strokeWidth": _r(max(w, 0.4)), "underlay": "none"})
        meta["stitchReason"] = f"fine line (~{w:.1f} mm): running stitch {run_len:.1f} mm" + (" (shortened for tight curves)" if curvy else "")
    if "widthMm" not in meta:
        unc.append("line width not measured: stitch type is a default")
    meta["uncertain"] = sorted(set(unc))
    return o


def _construction_metrics(o: dict, m: dict) -> dict:
    """Band-network and radial measurements (engine/bands.py) for the construction rules."""
    from .bands import band_info, public_info, radial_metrics
    from .stitches import build_geometry
    if "band" in m and "radial" in m:
        return m
    m = dict(m)
    g = build_geometry(o)
    w, area = m["meanWidth"], m["area"]
    m["band"] = public_info(band_info(g)) if (g is not None and w <= 8.0 and area / max(w * w, 1e-6) >= 5.0) else None
    m["radial"] = radial_metrics(g) if (g is not None and m["elongation"] <= 1.45) else None
    return m


def choose_body(o: dict, m: dict, fab: dict, tex_angle: Optional[float] = None, coherence: float = 0.0) -> dict:
    """Closed regions. m = shape metrics (area, meanWidth, elongation, longAxis)."""
    meta = o.setdefault("meta", {})
    m = _construction_metrics(o, m)
    band, rad = m.get("band") or {}, m.get("radial") or {}
    unc = [u for u in meta.get("uncertain", []) if "angle" not in u and "construction" not in u and "radial" not in u]
    meta.pop("construction", None)
    w, e, area, ax = m["meanWidth"], m["elongation"], m["area"], m["longAxis"]
    cat = o.get("category", "shape")
    leafy = cat in ("petal", "leaf", "bud")
    sp, pl = fab["spacing"], fab["pull"]
    heavy, light = fab["underlay"] == "heavy", fab["underlay"] == "light"
    pull = min(0.45, (0.12 + 0.035 * min(w, 8)) * pl)

    if w < 0.9 and area < 6:
        o.update({"stitchType": "satin", "angle": _r((ax + 90) % 180, 1), "density": _r(0.32 * sp), "underlay": "none", "pullComp": _r(0.1 * pl),
                  "followShape": True})
        meta["stitchReason"] = f"tiny region (~{w:.1f} mm): short satin"
    elif leafy and 2.2 <= w <= 14 and e >= 1.35:  # each half of a fishbone is ~w/2 wide
        o.update({"stitchType": "fishbone", "angle": _r(ax, 1), "density": _r(0.42 * sp), "fishboneSlant": 35 if w < 6 else 28,
                  "underlay": "center" if (w <= 4 or light) else "edge", "pullComp": _r(pull), "followShape": True, "satinSplit": 7.0})
        meta["stitchReason"] = f"{cat} ~{w:.1f} mm wide, {e:.1f}:1: fishbone (leaf satin), vein on the curved centre line"
    elif band.get("isBand") and (band["junctions"] > 0 or band["loops"] > 0 or e < 1.7) and not (
            rad and rad["roundness"] >= 0.5 and band["wMed"] >= 0.45 * rad["R"]):
        bw = band["wMed"]
        dens = 0.30 if bw < 2 else 0.36 if bw < 4 else 0.40
        o.update({"stitchType": "satin", "angle": _r((ax + 90) % 180, 1), "density": _r(dens * sp), "underlay": "center" if bw >= 1.8 else "none",
                  "pullComp": _r(min(0.45, (0.12 + 0.035 * min(bw, 8)) * pl)), "followShape": True, "satinSplit": 7.0})
        parts = [f"{band['branches']} branch(es)"] + ([f"{band['junctions']} junction(s)"] if band["junctions"] else []) + (
            ["ring"] if band["loops"] else [])
        meta["construction"] = "band"
        meta["stitchReason"] = (f"border/band ~{bw:.1f} mm wide ({', '.join(parts)}): a satin column along every branch, turning with it; "
                                "sewn by branching (centre run out, satin back) so it needs no jumps")
    elif rad and rad["roundness"] >= 0.5 and e <= 1.4 and 8.0 <= 2 * rad["R"] <= 50.0 and w > 2.5 and cat not in ("leaf", "stem", "vine"):
        o.update({"stitchType": "radial", "density": _r(0.42 * sp), "underlay": "edge" if rad["R"] > 6 and not light else "none",
                  "pullComp": _r(min(0.3, 0.15 * pl)), "radialInner": 0.22, "longShort": True, "satinSplit": 7.0})
        meta["construction"] = "radial"
        meta["stitchReason"] = (f"round {'flower head ' if cat in ('flower', 'petal', 'shape') else ''}~{2 * rad['R']:.0f} mm "
                                f"(roundness {rad['roundness']:.2f}): radial satin towards the "
                                + ("centre hole" if rad["hole"] else "centre") + ", long-short inner ends")
        if not rad["hole"]:
            unc.append("radial centre guessed (no centre detected): check the stitch direction")
    elif w <= 7.0 and e >= 1.7:
        dens = 0.30 if w < 2 else 0.36 if w < 4 else 0.42
        ul = "none" if w < 2 else "center" if w < 3.5 or light else ("edge+zigzag" if heavy or w > 5 else "edge")
        o.update({"stitchType": "satin", "angle": _r((ax + 90) % 180, 1), "density": _r(dens * sp), "underlay": ul, "pullComp": _r(pull),
                  "followShape": True, "satinSplit": 7.0})
        meta["stitchReason"] = f"column ~{w:.1f} mm wide ({e:.1f}:1): turning satin, spacing {dens:.2f} mm, {ul} underlay"
    elif w <= 3.2:
        o.update({"stitchType": "satin", "angle": _r((ax + 90) % 180, 1), "density": _r(0.34 * sp), "underlay": "none" if w < 2 else "center",
                  "pullComp": _r(pull), "followShape": e >= 1.4, "satinSplit": 7.0})
        meta["stitchReason"] = f"small compact region (~{w:.1f} mm): satin across the short axis"
    else:
        use_tex = tex_angle is not None and coherence > 0.35
        ang = tex_angle if use_tex else (ax if e > 1.4 else 45.0)
        ul = "edge+tatami" if (area > 60 and not light) or heavy else ("edge" if area > 20 else "none")
        o.update({"stitchType": "tatami", "angle": _r(ang % 180, 1), "density": _r(0.40 * sp), "stitchLength": _r(3.5 * fab["length"]),
                  "underlay": ul, "pullComp": _r(min(0.35, 0.2 * pl))})
        meta["stitchReason"] = f"wide area (~{w:.1f} mm, {area:.0f} mm²): tatami, {ul} underlay"
        meta["angleSource"] = f"thread direction in the photo (coherence {coherence:.2f})" if use_tex else ("long axis" if e > 1.4 else "default 45°")
        if not use_tex:
            unc.append("stitch angle estimated (thread direction not visible in the photo)")
    if o["stitchType"] in ("satin", "fishbone") and coherence < 0.2 and w > 3 and meta.get("construction") != "band":
        unc.append("construction guessed: photo does not show whether this is satin or fill")
    if float(meta.get("confidence", 1)) < 0.45:
        unc.append(f"category '{cat}' is a low-confidence guess")
    meta["uncertain"] = sorted(set(unc))
    return o


def choose_dot(o: dict, fab: dict) -> dict:
    meta = o.setdefault("meta", {})
    o.update({"stitchType": "satin", "density": _r(0.32 * fab["spacing"]), "underlay": "none", "pullComp": _r(0.1 * fab["pull"]), "followShape": False})
    meta["stitchReason"] = "small dot: satin dot (a real sequin/bead/stone needs a device or hand work: shown here as a stitched placeholder)"
    meta["uncertain"] = sorted(set(meta.get("uncertain", []) + ["may be a sequin/stone/bead, not thread"]))
    return o


def auto_params(o: dict, fabric: Optional[str] = None) -> dict:
    """Re-derive parameters for one object (used by the pipeline and by 'Auto parameters' in the editor)."""
    from .quality import shape_metrics
    fab = fabric_profile(fabric)
    kind = (o.get("meta") or {}).get("kind")
    if not o.get("closed", True):
        return choose_line(o, fab)
    if kind == "dot":
        return choose_dot(o, fab)
    m = shape_metrics(o)
    if m is None:
        return o
    tex = (o.get("meta") or {}).get("textureAngle")
    coh = float((o.get("meta") or {}).get("textureCoherence", 0) or 0)
    return choose_body(o, m, fab, tex, coh)


def auto_params_all(objects: List[dict], fabric: Optional[str] = None, only_ids: Optional[List[str]] = None) -> List[dict]:
    out = []
    for o in objects:
        if only_ids is None or o.get("id") in only_ids:
            if o.get("stitchType") in ("manual", "applique", "motif"):  # user-built constructions are kept
                out.append(o)
                continue
            o = auto_params(dict(o, meta=dict(o.get("meta") or {})), fabric)
        out.append(o)
    return out
