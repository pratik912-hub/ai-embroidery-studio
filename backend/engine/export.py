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

from .compile import COLOR_CHANGE, END, JUMP, STITCH, STOP, TRIM, compile_stream, design_stats, get_stitches, machine_of, needle_plan, ordered


def _pec_encode_trim_aware(pattern, f):
    """PEC stitch encoder (used inside PES). pyembroidery's own encoder writes EVERY jump after the first as a
    trim-jump and ignores TRIM commands, so a PES cut the thread at every short same-object move (k3 test photo:
    833 trims instead of 442). Here only the first jump after a TRIM (or colour change) carries the trim flag; other
    jumps are plain moves - the same cuts as the DST."""
    from pyembroidery import PecWriter as pw
    jumping = True
    color_two = True
    trim_pending = False
    xx = yy = 0
    for x, y, cmd in ((s[0], s[1], s[2] & pe.COMMAND_MASK) for s in pattern.stitches):
        dx, dy = int(round(x - xx)), int(round(y - yy))
        xx += dx
        yy += dy
        if cmd == pe.STITCH:
            if jumping:
                if dx != 0 and dy != 0:
                    pw.write_stitch(f, 0, 0)
                jumping = False
            pw.write_stitch(f, dx, dy)
            trim_pending = False
        elif cmd == pe.JUMP:
            jumping = True
            if trim_pending:
                pw.write_trimjump(f, dx, dy)
                trim_pending = False
            else:
                pw.write_jump(f, dx, dy)
        elif cmd == pe.TRIM:
            trim_pending = True
        elif cmd == pe.COLOR_CHANGE:
            if jumping:
                pw.write_stitch(f, 0, 0)
                jumping = False
            f.write(b"\xfe\xb0" + (b"\x02" if color_two else b"\x01"))
            color_two = not color_two
            trim_pending = True
        elif cmd == pe.END:
            f.write(b"\xff")
            break


try:  # PesWriter -> PecWriter.write_pec -> module-level pec_encode (looked up at call time)
    from pyembroidery import PecWriter as _pw
    if all(hasattr(_pw, n) for n in ("pec_encode", "write_stitch", "write_jump", "write_trimjump")):
        _pw.pec_encode = _pec_encode_trim_aware
except Exception:  # an incompatible pyembroidery keeps its own encoder
    pass

FORMAT_INFO = {
    "dst": {"label": "DST (Tajima)", "implemented": True, "stitches": True, "colors": False, "objects": False,
            "note": "Stitch-only machine format. Contains needle positions, jumps, trims and colour-STOP commands but NO thread colours and NO editable objects. "
                    "Wilcom EmbroideryStudio opens it as a stitch file (colours must be re-assigned; stitches are not editable as objects)."},
    "pes": {"label": "PES (Brother)", "implemented": True, "stitches": True, "colors": True, "objects": False,
            "note": "Stitch-only format with exact RGB thread colours (PES v6; the embedded PEC preview uses the nearest of Brother's 64 colours). Written by pyembroidery. Best format to carry colours into Wilcom: open it there and Save As .EMB. Not editable as objects."},
    "exp": {"label": "EXP (Melco)", "implemented": True, "stitches": True, "colors": False, "objects": False, "note": "Stitch-only, no colours."},
    "jef": {"label": "JEF (Janome)", "implemented": True, "stitches": True, "colors": True, "objects": False, "note": "Stitch-only with Janome palette colours."},
    "vp3": {"label": "VP3 (Pfaff/Husqvarna)", "implemented": True, "stitches": True, "colors": True, "objects": False, "note": "Stitch-only with RGB colours. VP3 has no STOP command: applique stops are not kept."},
    "tbf": {"label": "TBF (Tajima, multi-needle)", "implemented": True, "stitches": True, "colors": True, "objects": False, "needles": True,
            "note": "Tajima TBF stitch file with explicit NEEDLE numbers per colour block (from the needle plan / machine needle map). Written by pyembroidery. "
                    "Stitch-only, not editable as objects. Verified by re-reading the file; not tested on a physical Tajima machine."},
    "u01": {"label": "U01 (Barudan)", "implemented": True, "stitches": True, "colors": False, "objects": False, "needles": True,
            "note": "Barudan stitch file with explicit needle numbers per colour block. Written by pyembroidery; verified by re-reading. Not tested on a physical Barudan machine."},
    "worksheet": {"label": "Production worksheet (HTML)", "implemented": True, "stitches": False, "colors": True, "objects": False,
                  "note": "Printable sheet for the machine operator: size, stitch count, needle plan (colour -> needle), colour sequence, stops, trims, time estimate. Not a machine file."},
    "svg": {"label": "SVG (editable vector)", "implemented": True, "stitches": False, "colors": True, "objects": True,
            "note": "Vector shapes in millimetres with colours, one group per embroidery object (stitch type/angle/density stored as data- attributes) plus an optional stitch-preview layer. "
                    "It is NOT a machine file. Use it for exchange with vector tools (Inkscape/Ink-Stitch, CorelDRAW, Wilcom 'import graphic' where supported)."},
    "emb": {"label": "EMB (Wilcom native)", "implemented": False,
            "note": "NOT SUPPORTED. EMB is Wilcom's proprietary object-based format. There is no public specification or open-source writer; only partial reverse-engineered readers exist. "
                    "Writing it requires Wilcom's own SDK/licence. To get an EMB with the RIGHT COLOURS: export PES (it carries each thread's exact RGB colour), "
                    "open the PES in EmbroideryStudio, then Save As .EMB. Do not convert the DST: DST stores no colours, so Wilcom shows its default palette."},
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


NEEDLE_FORMATS = ("tbf", "u01")


def build_pattern(design: dict, fmt: str = "dst") -> "pe.EmbPattern":
    machine = machine_of(design)
    objs = design.get("objects", [])
    stream = compile_stream(objs, machine)
    pat = pe.EmbPattern()
    for c in thread_sequence(objs):
        pat.add_thread({"color": int(c.lstrip("#"), 16), "description": "", "catalog_number": ""})
        pat.threadlist[-1].catalog_number = ""  # (pyembroidery turns an empty value into None -> "None" in the header)
        pat.threadlist[-1].description = ""
        if fmt == "pes":  # PES v6 shows the thread name in Brother/Wilcom thread lists: name it by its exact colour
            pat.threadlist[-1].description = c.upper()
    pat.extras["name"] = (design.get("name") or "design")[:16]
    plan = needle_plan(objs, machine)
    block = 0
    use_needles = fmt in NEEDLE_FORMATS
    if use_needles and plan:
        pat.add_command(pe.encode_thread_change(pe.NEEDLE_SET, None, plan[0]["needle"]))
    last = (0, 0)
    for x, y, cmd in stream:
        # 0.1 mm units. Design space is y-down, and so is pyembroidery's pattern space: its writers convert to each
        # format's own axis (DST is y-up; DstWriter negates y). Negating here as well stored every design upside down
        # and mirrored top-to-bottom (seen in third-party DST viewers).
        X, Y = int(round(x * 10)), int(round(y * 10))
        if cmd == STITCH:
            pat.add_stitch_absolute(pe.STITCH, X, Y)
        elif cmd == JUMP:
            pat.add_stitch_absolute(pe.JUMP, X, Y)
        elif cmd == TRIM:
            pat.add_stitch_absolute(pe.TRIM, X, Y)
        elif cmd == COLOR_CHANGE:
            block += 1
            if use_needles and block < len(plan):
                pat.add_command(pe.encode_thread_change(pe.NEEDLE_SET, None, plan[block]["needle"]))
            else:
                pat.add_stitch_absolute(pe.COLOR_CHANGE, X, Y)
        elif cmd == STOP:
            pat.add_stitch_absolute(pe.STOP, X, Y)
        elif cmd == END:
            pat.add_stitch_absolute(pe.END, X, Y)
        last = (X, Y)
    return pat


def _dst_colour_header_fits(pat) -> bool:
    """Standard DST header text is ~125 bytes; each thread adds 'TC:#rrggbb,,\\r' (13 bytes). Keep a safety margin
    below the fixed 512-byte header."""
    return 0 < len(pat.threadlist) and 130 + 13 * len(pat.threadlist) <= 480


def export_machine(design: dict, fmt: str) -> bytes:
    pat = build_pattern(design, fmt)
    settings = {"encode": True, "tie_on": False, "tie_off": False, "explicit_trim": True}
    if fmt == "pes":
        # PES v6 stores every thread's exact RGB (+ name). PES v1 only stores an index into Brother's 64-colour PEC chart,
        # so a cream or a dusty pink came out as the nearest chart colour - the colour change seen after import.
        settings["version"] = 6
    if fmt == "dst" and _dst_colour_header_fits(pat):
        # DST has no colour table. The extended header lists the threads as "TC:#rrggbb,," lines after the standard
        # fields (which keep their positions, so machines read the header as before); viewers that know the extension
        # show the real thread colours instead of their default palette. Only written when it fits in the 512 bytes.
        settings["extended header"] = True
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out." + fmt)
        # the compiler already produced the exact command stream: stop pyembroidery from re-encoding/re-tying it
        pe.write(pat, path, settings)
        with open(path, "rb") as f:
            return f.read()


def reread(data: bytes, fmt: str) -> dict:
    """Read an exported file back with pyembroidery (independent of our writer path) and count what is in it."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x." + fmt)
        with open(p, "wb") as fh:
            fh.write(data)
        pat = pe.read(p)
    if pat is None:
        return {"readable": False}
    cnt = {k: 0 for k in ("stitches", "jumps", "trims", "colorChanges", "stops", "needleSets")}
    for s_ in pat.stitches:
        c = s_[2] & pe.COMMAND_MASK
        if c == pe.STITCH:
            cnt["stitches"] += 1
        elif c == pe.JUMP:
            cnt["jumps"] += 1
        elif c == pe.TRIM:
            cnt["trims"] += 1
        elif c == pe.COLOR_CHANGE:
            cnt["colorChanges"] += 1
        elif c == pe.STOP:
            cnt["stops"] += 1
        elif c == pe.NEEDLE_SET:
            cnt["needleSets"] += 1
    b = pat.bounds()
    cnt.update({"readable": True, "threads": len(pat.threadlist), "widthMm": round((b[2] - b[0]) / 10, 1), "heightMm": round((b[3] - b[1]) / 10, 1)})
    return cnt


def worksheet_html(design: dict) -> str:
    from html import escape as h
    m = machine_of(design)
    st = design_stats(design)
    rows = "".join(
        f"<tr><td>{i + 1}</td><td><span class=sw style='background:{b['color']}'></span> {b['color']}</td><td><b>{b['needle']}</b></td><td>{b['stitches']:,}</td></tr>"
        for i, b in enumerate(st["needlePlan"]))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{h(design.get('name', 'design'))} - production worksheet</title>
<style>body{{font:13px system-ui,sans-serif;margin:24px;color:#111}}table{{border-collapse:collapse;margin:8px 0 16px}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:left}}
.sw{{display:inline-block;width:14px;height:14px;border:1px solid #888;vertical-align:middle}}small{{color:#555}}</style></head><body>
<h2>{h(design.get('name', 'design'))} &mdash; production worksheet</h2>
<table><tr><th>Size</th><td>{st['widthMm']} x {st['heightMm']} mm</td><th>Stitches</th><td>{st['stitches']:,}</td></tr>
<tr><th>Colour blocks</th><td>{len(st['needlePlan'])} ({st['threadColors']} colours, {st['needlesUsed']} needles)</td><th>Colour changes / stops</th><td>{st['colorChanges']} / {st['stops']}</td></tr>
<tr><th>Trims / jumps</th><td>{st['trims']} / {st['jumps']}</td><th>Machine</th><td>{h(str(m['name']))} &middot; {m['needles']} needles &middot; {st['heads']} head(s) &middot; {m['speedSpm']} spm</td></tr>
<tr><th>Est. time / piece</th><td>{st['estMinutes']} min</td><th>Est. pieces/hour</th><td>{st['piecesPerHour']} (all heads)</td></tr>
<tr><th>Est. top thread</th><td>{st['estThreadM']} m</td><th>Hoop / max field</th><td>{m['hoopWidth']} x {m['hoopHeight']} / {m['maxWidth']} x {m['maxHeight']} mm</td></tr></table>
<h3>Needle plan (sewing order)</h3><table><tr><th>#</th><th>Thread colour (screen)</th><th>Needle</th><th>Stitches</th></tr>{rows}</table>
<small>{h(st['estimateNote'])}<br>Colours are screen colours from the photo: match them to your thread brand chart before production. DST carries no colours;
program the needle sequence above on the machine. Applique objects add machine stops (place fabric, then continue).</small></body></html>"""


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
