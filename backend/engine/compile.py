"""Compile per-object stitches into a machine command stream and compute statistics."""
from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from typing import Dict, List

from .stitches import generate_object_stitches

STITCH, JUMP, TRIM, COLOR_CHANGE, END, STOP = 0, 1, 2, 3, 4, 5

DEFAULT_MACHINE = {
    "name": "Generic multi-needle machine (editable)",
    "manufacturer": "Generic",
    "hoopWidth": 200.0,
    "hoopHeight": 200.0,
    "maxWidth": 180.0,
    "maxHeight": 180.0,
    "needles": 15,
    "threadColors": [],
    "format": "dst",
    "maxStitchLength": 12.1,
    "minStitchLength": 0.3,
    "smallStitchFilter": True,  # merge needle drops closer than minStitchLength (thread breaks / knots)
    "maxStitches": 150000,
    "maxJumps": 60,
    "maxTrims": 60,
    "trimDistance": 8.0,
    "speedSpm": 600,
    "heads": 1,              # multi-head machines sew the same design on every head simultaneously
    "tieIn": True,           # lock stitches after every jump/trim/colour change
    "tieOff": True,          # lock stitches before every trim/colour change/end
    "trimAtColorChange": True,
    "needleMap": {},         # optional {"#rrggbb": needle_no}; unmapped colours get the next free needle
    "connectStitch": 1.5,    # same-colour connections up to this length are stitched instead of jumped
}

_GEN_FIELDS = ("points", "closed", "holes", "stitchType", "angle", "density", "underlay", "stitchLength", "strokeWidth", "pullComp", "fishboneSlant",
               "followShape", "satinSplit", "entry", "exit", "motif", "motifSize", "radialInner", "longShort")
_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_MAX = 4000  # a large yoke has 1000+ objects: a smaller cache regenerated every object on each export/stats pass


def machine_of(design: dict) -> dict:
    m = dict(DEFAULT_MACHINE)
    m.update(design.get("machine") or {})
    return m


def object_key(obj: dict) -> str:
    payload = {k: obj.get(k) for k in _GEN_FIELDS}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def get_stitches(obj: dict) -> dict:
    key = object_key(obj)
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit
    res = generate_object_stitches(obj)
    res["key"] = key
    _CACHE[key] = res
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return res


def ordered(objects: List[dict]) -> List[dict]:
    return sorted([o for o in objects if o.get("visible", True)], key=lambda o: (o.get("sequence", 0), o.get("id", "")))


def _add_stitch(stream, cur, x, y, max_len):
    """Append a stitch; stitches longer than the machine/format limit are split into equal real stitches
    (otherwise the DST writer would turn the excess into a jump, i.e. missing thread)."""
    d = math.hypot(x - cur[0], y - cur[1])
    if d > max_len * 0.98:
        n = int(math.ceil(d / (max_len * 0.98)))
        for k in range(1, n):
            stream.append([round(cur[0] + (x - cur[0]) * k / n, 2), round(cur[1] + (y - cur[1]) * k / n, 2), STITCH])
    stream.append([x, y, STITCH])


def _unit(ax, ay, bx, by):
    d = math.hypot(bx - ax, by - ay)
    return ((bx - ax) / d, (by - ay) / d) if d > 1e-6 else (1.0, 0.0)


def _tie(stream, x, y, ux, uy, size=0.5):
    """Lock stitches: tiny back-and-forth along the stitch direction so the thread cannot pull out."""
    stream.append([round(x + ux * size, 2), round(y + uy * size, 2), STITCH])
    stream.append([round(x, 2), round(y, 2), STITCH])


def needle_plan(objects: List[dict], machine: dict) -> List[dict]:
    """Colour blocks in sewing order with the needle each one uses (explicit needleMap first, then next free needle)."""
    nmap = {k.lower(): int(v) for k, v in (machine.get("needleMap") or {}).items()}
    needles = int(machine.get("needles", 15)) or 1
    used = set(nmap.values())
    plan: List[dict] = []
    for obj in ordered(objects):
        r = get_stitches(obj)
        if not r["count"]:
            continue
        c = (obj.get("color") or "#000000").lower()
        if c not in nmap:
            free = [n for n in range(1, needles + 1) if n not in used]
            nmap[c] = free[0] if free else ((len(nmap) % needles) + 1)
            used.add(nmap[c])
        if plan and plan[-1]["color"] == c:
            plan[-1]["stitches"] += r["count"]
            plan[-1]["objects"].append(obj.get("id"))
        else:
            plan.append({"color": c, "needle": nmap[c], "stitches": r["count"], "objects": [obj.get("id")]})
    return plan


def compile_stream(objects: List[dict], machine: dict) -> List[List[float]]:
    """Return [[x, y, cmd], ...]. Joins between objects become jump / trim / colour-change commands; tie-in/tie-off lock
    stitches are added around every thread cut; applique objects add machine STOPs between their phases."""
    stream: List[List[float]] = []
    cur = None
    cur_color = None
    trim_d = float(machine.get("trimDistance", 8.0))
    tie_in, tie_off = bool(machine.get("tieIn", True)), bool(machine.get("tieOff", True))
    max_len = float(machine.get("maxStitchLength", 12.1))
    min_len = float(machine.get("minStitchLength", 0.3))
    small_filter = bool(machine.get("smallStitchFilter", True)) and min_len > 0
    last_dir = (1.0, 0.0)
    need_tie_in = True

    def cut(cmd):
        nonlocal need_tie_in
        if tie_off and cur is not None and stream and stream[-1][2] == STITCH:
            _tie(stream, cur[0], cur[1], -last_dir[0], -last_dir[1])
        stream.append([cur[0], cur[1], cmd])
        need_tie_in = True

    for obj in ordered(objects):
        res = get_stitches(obj)
        pts = res["underlay"] + res["top"]
        if not pts:
            continue
        stops = {len(res["underlay"]) + i for i in (res.get("stops") or [])}
        color = (obj.get("color") or "#000000").lower()
        if cur_color is not None and color != cur_color:
            if machine.get("trimAtColorChange", True):
                cut(TRIM)
            elif tie_off:
                _tie(stream, cur[0], cur[1], -last_dir[0], -last_dir[1])
            stream.append([cur[0], cur[1], COLOR_CHANGE])
            need_tie_in = True
        elif cur is not None:
            d0 = math.hypot(pts[0][0] - cur[0], pts[0][1] - cur[1])
            if d0 > trim_d:
                cut(TRIM)
        cur_color = color
        for k, (x, y, f) in enumerate(pts):
            if k in stops:
                cut(STOP)
            if k == 0 or f == 1 or need_tie_in:
                if cur is not None and k > 0 and f == 1 and math.hypot(x - cur[0], y - cur[1]) > trim_d:
                    cut(TRIM)
                gap = math.hypot(x - cur[0], y - cur[1]) if cur is not None else 1e9
                if k == 0 and not need_tie_in and gap <= float(machine.get("connectStitch", 1.5)):
                    pass  # short same-colour connection between neighbouring objects: one ordinary stitch, no jump
                elif gap > 0.15:
                    stream.append([x, y, JUMP])
                stream.append([x, y, STITCH])
                if need_tie_in and tie_in:
                    nxt = next(((p[0], p[1]) for p in pts[k + 1:] if math.hypot(p[0] - x, p[1] - y) > 0.2), None)
                    if nxt:
                        u = _unit(x, y, nxt[0], nxt[1])
                        _tie(stream, x, y, u[0], u[1], 0.4)
                        _tie(stream, x, y, u[0], u[1], 0.4)
                need_tie_in = False
            else:
                # small-stitch filter (as in commercial digitizing software): a needle drop closer than the machine's
                # minimum stitch length to the previous one breaks thread and builds knots - merge it into the next stitch
                if small_filter and math.hypot(x - cur[0], y - cur[1]) < min_len:
                    continue
                _add_stitch(stream, cur, x, y, max_len)
                if math.hypot(x - cur[0], y - cur[1]) > 0.2:
                    last_dir = _unit(cur[0], cur[1], x, y)
            cur = (x, y)
    if cur is not None:
        if tie_off and stream and stream[-1][2] == STITCH:
            _tie(stream, cur[0], cur[1], -last_dir[0], -last_dir[1])
        stream.append([cur[0], cur[1], END])
    return stream


def stream_stats(stream: List[List[float]], machine: dict) -> dict:
    stitches = jumps = trims = changes = stops = 0
    length = 0.0
    long_stitches = 0
    max_stitch = 0.0
    prev = None
    for x, y, c in stream:
        if c == STITCH:
            stitches += 1
            if prev is not None and prev[2] in (STITCH,):
                d = math.hypot(x - prev[0], y - prev[1])
                length += d
                max_stitch = max(max_stitch, d)
                if d > machine.get("maxStitchLength", 12.1):
                    long_stitches += 1
        elif c == JUMP:
            jumps += 1
        elif c == TRIM:
            trims += 1
        elif c == COLOR_CHANGE:
            changes += 1
        elif c == STOP:
            stops += 1
        prev = (x, y, c)
    return {"stitches": stitches, "jumps": jumps, "trims": trims, "colorChanges": changes, "stops": stops,
            "stitchLengthTotalMm": round(length, 1), "maxStitchMm": round(max_stitch, 2), "longStitches": long_stitches}


def design_stats(design: dict) -> dict:
    machine = machine_of(design)
    objs = design.get("objects", [])
    stream = compile_stream(objs, machine)
    s = stream_stats(stream, machine)
    xs, ys = [], []
    for o in ordered(objs):
        r = get_stitches(o)
        for x, y, _ in r["underlay"] + r["top"]:
            xs.append(x)
            ys.append(y)
    w = (max(xs) - min(xs)) if xs else 0.0
    h = (max(ys) - min(ys)) if ys else 0.0
    colors = []
    for o in ordered(objs):
        c = (o.get("color") or "#000000").lower()
        if get_stitches(o)["count"] and c not in colors:
            colors.append(c)
    # --- ESTIMATES (clearly labelled in the UI) ---
    thread_m = s["stitchLengthTotalMm"] * 1.2 / 1000.0  # top thread only; +20% for fabric take-up
    # multi-needle machines change colour automatically (~5 s); a stop (applique) needs the operator (~45 s)
    auto_cc = int(machine.get("needles", 1)) > 1
    sec = (s["stitches"] / max(machine.get("speedSpm", 600), 50) * 60 + s["colorChanges"] * (5 if auto_cc else 30)
           + s["stops"] * 45 + s["trims"] * 6 + s["jumps"] * 0.5)
    heads = max(int(machine.get("heads", 1) or 1), 1)
    plan = needle_plan(objs, machine)
    s.update({
        "objects": len([o for o in objs if get_stitches(o)["count"]]),
        "threadColors": len(colors),
        "colors": colors,
        "widthMm": round(w, 1),
        "heightMm": round(h, 1),
        "minX": round(min(xs), 2) if xs else 0, "maxX": round(max(xs), 2) if xs else 0,
        "minY": round(min(ys), 2) if ys else 0, "maxY": round(max(ys), 2) if ys else 0,
        "estThreadM": round(thread_m, 1),
        "estMinutes": round(sec / 60.0, 1),
        "heads": heads,
        "piecesPerHour": round(heads * 3600.0 / max(sec + 60, 1), 1),  # +60 s hooping per cycle
        "needlePlan": [{k: v for k, v in b.items() if k != "objects"} for b in plan],
        "needlesUsed": len({b["needle"] for b in plan}),
        "estimateNote": "Estimates only: thread = stitch length x1.2 (top thread); time = stitches/speed + 5 s per automatic colour change "
                        "(30 s on single-needle) + 45 s per stop + 6 s/trim; pieces/hour = heads x 3600 / (cycle + 60 s hooping).",
    })
    return s
