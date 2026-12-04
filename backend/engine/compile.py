"""Compile per-object stitches into a machine command stream and compute statistics."""
from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from typing import Dict, List

from .stitches import generate_object_stitches

STITCH, JUMP, TRIM, COLOR_CHANGE, END = 0, 1, 2, 3, 4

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
    "maxStitches": 150000,
    "maxJumps": 60,
    "maxTrims": 60,
    "trimDistance": 8.0,
    "speedSpm": 600,
}

_GEN_FIELDS = ("points", "closed", "holes", "stitchType", "angle", "density", "underlay", "stitchLength", "strokeWidth", "pullComp", "fishboneSlant", "followShape", "satinSplit")
_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_MAX = 600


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


def compile_stream(objects: List[dict], machine: dict) -> List[List[float]]:
    """Return [[x, y, cmd], ...]. Joins between objects become jump / trim / colour-change commands."""
    stream: List[List[float]] = []
    cur = None
    cur_color = None
    trim_d = float(machine.get("trimDistance", 8.0))
    for obj in ordered(objects):
        res = get_stitches(obj)
        pts = res["underlay"] + res["top"]
        if not pts:
            continue
        color = (obj.get("color") or "#000000").lower()
        if cur_color is not None and color != cur_color:
            stream.append([cur[0], cur[1], TRIM])
            stream.append([cur[0], cur[1], COLOR_CHANGE])
        elif cur is not None:
            d0 = math.hypot(pts[0][0] - cur[0], pts[0][1] - cur[1])
            if d0 > trim_d:
                stream.append([cur[0], cur[1], TRIM])
        cur_color = color
        first = True
        for x, y, f in pts:
            if first:
                if cur is None or math.hypot(x - cur[0], y - cur[1]) > 0.15:
                    stream.append([x, y, JUMP])  # position (jump) then stitch from here
                stream.append([x, y, STITCH])
                first = False
            elif f == 1:
                d = math.hypot(x - cur[0], y - cur[1])
                if d > trim_d:
                    stream.append([cur[0], cur[1], TRIM])
                stream.append([x, y, JUMP])
                stream.append([x, y, STITCH])
            else:
                _add_stitch(stream, cur, x, y, float(machine.get("maxStitchLength", 12.1)))
            cur = (x, y)
        cur = (pts[-1][0], pts[-1][1])
    if cur is not None:
        stream.append([cur[0], cur[1], END])
    return stream


def stream_stats(stream: List[List[float]], machine: dict) -> dict:
    stitches = jumps = trims = changes = 0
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
        prev = (x, y, c)
    return {"stitches": stitches, "jumps": jumps, "trims": trims, "colorChanges": changes,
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
    sec = s["stitches"] / max(machine.get("speedSpm", 600), 50) * 60 + s["colorChanges"] * 30 + s["trims"] * 6 + s["jumps"] * 0.5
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
        "estimateNote": "Estimates only: thread = stitch length x1.2 (top thread); time from machine speed + 30s/colour change + 6s/trim.",
    })
    return s
