"""Export layer. Files are generated from the compiled stitch stream / embroidery objects only
(never from the reference image).

Real, implemented writers:  DST, PES, EXP, JEF, VP3 (through the `pyembroidery` library) and SVG (own writer).
NOT implemented: EMB / EMD (proprietary, no open writer) - see FORMAT_INFO.
"""
from __future__ import annotations

import io
import os
import struct
import tempfile
from typing import Dict, List
from xml.sax.saxutils import escape

import pyembroidery as pe

from .compile import COLOR_CHANGE, END, JUMP, STITCH, TRIM, compile_stream, design_stats, get_stitches, machine_of, ordered

FORMAT_INFO = {
    "dst": {"label": "DST (Tajima)", "implemented": True, "stitches": True, "colors": False, "objects": False,
            "note": "Stitch-only machine format. Contains needle positions, jumps, trims and colour-STOP commands but NO thread colours and NO editable objects. "
                    "Wilcom EmbroideryStudio opens it as a stitch file (colours must be re-assigned; stitches are not editable as objects)."},
    "pes": {"label": "PES (Brother)", "implemented": True, "stitches": True, "colors": True, "objects": False,
            "note": "Stitch-only format with thread colours (mapped to PES palette). Written by pyembroidery (PES v1). Not editable as objects."},
    "exp": {"label": "EXP (Melco)", "implemented": True, "stitches": True, "colors": False, "objects": False, "note": "Stitch-only, no colours."},
    "jef": {"label": "JEF (Janome)", "implemented": True, "stitches": True, "colors": True, "objects": False, "note": "Stitch-only with Janome palette colours."},
    "vp3": {"label": "VP3 (Pfaff/Husqvarna)", "implemented": True, "stitches": True, "colors": True, "objects": False, "note": "Stitch-only with RGB colours."},
    "svg": {"label": "SVG (editable vector)", "implemented": True, "stitches": False, "colors": True, "objects": True,
            "note": "Vector shapes in millimetres with colours, one group per embroidery object (stitch type/angle/density stored as data- attributes) plus an optional stitch-preview layer. "
                    "It is NOT a machine file. Use it for exchange with vector tools (Inkscape/Ink-Stitch, CorelDRAW, Wilcom 'import graphic' where supported)."},
    "emb": {"label": "EMB (Wilcom native)", "implemented": False,
            "note": "NOT SUPPORTED. EMB is Wilcom's proprietary object-based format. There is no public specification or open-source writer; only partial reverse-engineered readers exist. "
                    "Writing it requires Wilcom's own SDK/licence. Practical path: export DST (or PES) for stitches and SVG for the vector shapes, open them in EmbroideryStudio, then Save As .EMB there."},
    "emd": {"label": "EMD", "implemented": False,
            "note": "NOT SUPPORTED. No open specification or writer library was found for EMD, and its provenance differs between vendors, so nothing here claims compatibility. "
                    "Confirm which application produces/consumes your .EMD files; until then use DST/PES + SVG."},
}


def thread_sequence(objects: List[dict]) -> List[str]:
    seq: List[str] = []
    for o in ordered(objects):
        if get_stitches(o)["count"] == 0:
            continue
        c = (o.get("color") or "#000000").lower()
        if not seq or seq[-1] != c:
            seq.append(c)
    return seq


def build_pattern(design: dict) -> "pe.EmbPattern":
    machine = machine_of(design)
    objs = design.get("objects", [])
    stream = compile_stream(objs, machine)
    pat = pe.EmbPattern()
    for c in thread_sequence(objs):
        pat.add_thread({"color": int(c.lstrip("#"), 16), "description": c, "catalog_number": ""})
    pat.extras["name"] = (design.get("name") or "design")[:16]
    last = (0, 0)
    for x, y, cmd in stream:
        X, Y = int(round(x * 10)), -int(round(y * 10))  # 0.1 mm units; flip Y: design space is y-down, machine formats are y-up
        if cmd == STITCH:
            pat.add_stitch_absolute(pe.STITCH, X, Y)
        elif cmd == JUMP:
            pat.add_stitch_absolute(pe.JUMP, X, Y)
        elif cmd == TRIM:
            pat.add_stitch_absolute(pe.TRIM, X, Y)
        elif cmd == COLOR_CHANGE:
            pat.add_stitch_absolute(pe.COLOR_CHANGE, X, Y)
        elif cmd == END:
            pat.add_stitch_absolute(pe.END, X, Y)
        last = (X, Y)
    return pat


def export_machine(design: dict, fmt: str) -> bytes:
    pat = build_pattern(design)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out." + fmt)
        pe.write(pat, path)
        with open(path, "rb") as f:
            return f.read()


# --------------------------------------------------------------------------- independent DST verifier
def decode_dst(data: bytes) -> dict:
    """Minimal independent DST decoder (Tajima spec) used to verify what we wrote."""
    header = data[:512].decode("latin-1", "ignore")
    x = y = 0
    stitches = jumps = colors = 0
    minx = miny = 1e9
    maxx = maxy = -1e9
    end = False
    for i in range(512, len(data) - 2, 3):
        b0, b1, b2 = data[i], data[i + 1], data[i + 2]
        dx = dy = 0
        for bit, v in ((0x01, 1), (0x02, -1), (0x04, 9), (0x08, -9)):
            if b0 & bit: dx += v
        for bit, v in ((0x80, 1), (0x40, -1), (0x20, 9), (0x10, -9)):
            if b0 & bit: dy += v
        for bit, v in ((0x01, 3), (0x02, -3), (0x04, 27), (0x08, -27)):
            if b1 & bit: dx += v
        for bit, v in ((0x80, 3), (0x40, -3), (0x20, 27), (0x10, -27)):
            if b1 & bit: dy += v
        for bit, v in ((0x04, 81), (0x08, -81)):
            if b2 & bit: dx += v
        for bit, v in ((0x20, 81), (0x10, -81)):
            if b2 & bit: dy += v
        if b2 == 0xF3:
            end = True
            break
        x += dx
        y += dy
        if (b2 & 0xC3) == 0xC3:
            colors += 1
            continue
        if b2 & 0x80:
            jumps += 1
        else:
            stitches += 1
            minx, maxx, miny, maxy = min(minx, x), max(maxx, x), min(miny, y), max(maxy, y)
    return {"stitches": stitches, "jumps": jumps, "colorChanges": colors, "ended": end,
            "widthMm": round((maxx - minx) / 10, 1) if stitches else 0, "heightMm": round((maxy - miny) / 10, 1) if stitches else 0,
            "header": header.split("\x1a")[0].replace("\r", " | ")[:120]}


# --------------------------------------------------------------------------- SVG
def export_svg(design: dict, include_stitches: bool = True) -> str:
    objs = ordered(design.get("objects", []))
    all_pts = [p for o in objs for p in o.get("points", [])]
    machine = machine_of(design)
    if all_pts:
        minx = min(p[0] for p in all_pts) - 5
        maxx = max(p[0] for p in all_pts) + 5
        miny = min(p[1] for p in all_pts) - 5
        maxy = max(p[1] for p in all_pts) + 5
    else:
        minx, miny, maxx, maxy = -machine["hoopWidth"] / 2, -machine["hoopHeight"] / 2, machine["hoopWidth"] / 2, machine["hoopHeight"] / 2
    w, h = maxx - minx, maxy - miny
    out = [f'<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkstitch="http://inkstitch.org/namespace" width="{w:.2f}mm" height="{h:.2f}mm" viewBox="{minx:.2f} {miny:.2f} {w:.2f} {h:.2f}">',
           f'<title>{escape(design.get("name", "design"))}</title>',
           '<desc>Generated by AI Embroidery Studio. Units: millimetres. Vector shapes only; stitch-preview layer is illustrative, not a machine file.</desc>',
           '<g id="vector-objects">']

    def ring(p):
        return "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in p) + " Z"

    for o in objs:
        pts = o.get("points", [])
        if len(pts) < 2:
            continue
        attrs = (f'id="{escape(o["id"])}" data-name="{escape(o.get("name", ""))}" data-category="{o.get("category", "")}" '
                 f'data-stitch-type="{o.get("stitchType")}" data-angle="{o.get("angle", 0)}" data-density-mm="{o.get("density", 0.4)}" '
                 f'data-underlay="{o.get("underlay", "none")}" data-stitch-length-mm="{o.get("stitchLength", 3)}" data-sequence="{o.get("sequence", 0)}"')
        if o.get("stitchType") == "tatami":  # Ink/Stitch fill params (names from Ink/Stitch docs; not verified against a given version)
            attrs += f' inkstitch:angle="{o.get("angle", 0)}" inkstitch:row_spacing_mm="{o.get("density", 0.4)}" inkstitch:max_stitch_length_mm="{o.get("stitchLength", 3)}"'
        if o.get("closed", True):
            d = ring(pts) + "".join(" " + ring(hh) for hh in (o.get("holes") or []))
            out.append(f'<path {attrs} d="{d}" fill="{o.get("color", "#000")}" fill-rule="evenodd" stroke="none"/>')
        else:
            d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            out.append(f'<path {attrs} d="{d}" fill="none" stroke="{o.get("color", "#000")}" stroke-width="{o.get("strokeWidth", 1.0)}" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append("</g>")
    if include_stitches:
        out.append('<g id="stitch-preview" style="display:inline" fill="none" stroke-width="0.2" stroke-linecap="round">')
        for o in objs:
            r = get_stitches(o)
            segs, cur = [], []
            for x, y, f in r["underlay"] + r["top"]:
                if f == 1 and cur:
                    segs.append(cur)
                    cur = []
                cur.append((x, y))
            if cur:
                segs.append(cur)
            if not segs:
                continue
            d = " ".join("M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in s) for s in segs if len(s) > 1)
            out.append(f'<path data-object="{escape(o["id"])}" d="{d}" stroke="{o.get("color", "#000")}"/>')
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)
