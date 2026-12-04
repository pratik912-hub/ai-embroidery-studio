"""Embroidery assistant.

Two modes, reported to the UI in `source`:
  * "claude"      - a real LLM (Anthropic API) if ANTHROPIC_API_KEY is set. Untested without a key.
  * "rule-based"  - deterministic keyword intents over the current design (always available).
The assistant never edits directly: it returns `ops` that the editor applies as one undoable step.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import List

from engine.colors import hex_to_rgb, reduce_palette, rgb_to_hex
from engine.compile import design_stats, get_stitches, machine_of
from engine.optimize import evaluate_order, optimize_order, overlap_pairs
from engine.quality import check_design, recommend_stitch

CAT_WORDS = {
    "flower": {"flower", "flowers", "bloom", "blossom"},
    "petal": {"petal", "petals"},
    "leaf": {"leaf", "leaves", "foliage"},
    "stem": {"stem", "stems", "vine", "vines"},
    "border": {"border", "borders", "outline", "outlines"},
    "flower-center": {"center", "centre", "centers", "centres"},
    "dot": {"dot", "dots", "butti", "buttis"},
}
STITCH_WORDS = {"fishbone": "fishbone", "leaf-satin": "fishbone", "satin": "satin", "tatami": "tatami", "fill": "tatami", "running": "running", "run": "running", "zigzag": "zigzag", "zig-zag": "zigzag"}
HEX = re.compile(r"#[0-9a-fA-F]{6}")


def _targets(msg: str, objs: List[dict], selection: List[str]):
    words = set(re.findall(r"[a-z\-]+", msg.lower()))
    cats = set()
    for cat, ws in CAT_WORDS.items():
        if words & ws:
            cats.add(cat)
    if "flower" in cats:
        cats |= {"petal", "flower", "flower-center"} if not (words & {"center", "centre"}) else {"flower-center"}
    if cats:
        ids = [o["id"] for o in objs if o.get("category") in cats]
        if ids:
            return ids, f"{len(ids)} {'/'.join(sorted(cats))} object(s)"
    if selection:
        return list(selection), f"{len(selection)} selected object(s)"
    return [o["id"] for o in objs], "all objects"


def rule_based(message: str, design: dict, selection: List[str]) -> dict:
    m = message.lower().strip()
    objs = design.get("objects", [])
    machine = machine_of(design)
    ops, reply = [], ""
    if not objs:
        return {"message": "The design is empty. Import an image and press 'AI Digitize', or load the demo, then I can work with the objects.", "ops": [], "source": "rule-based"}
    ids, label = _targets(m, objs, selection)

    if re.search(r"overlap", m):
        pairs = [(a, b, ar) for a, b, ar in overlap_pairs([o for o in objs if o.get("closed", True)], 0.5)]
        if not pairs:
            reply = "No overlapping objects found (overlap > 0.5 mm²)."
        else:
            sel = sorted({o["id"] for a, b, _ in pairs for o in (a, b)})
            reply = f"Found {len(pairs)} overlapping pair(s): " + "; ".join(f"{a.get('name')} ↔ {b.get('name')} ({ar:.1f} mm²)" for a, b, ar in pairs[:6]) + ". I selected them; see the Quality panel for a fix."
            ops.append({"kind": "select", "ids": sel})
    elif re.search(r"optimi[sz]e.*(sequence|order)|(sequence|order).*optimi[sz]|reduce.*jump|sew(ing)? sequence", m):
        order = optimize_order(objs)
        base, new = evaluate_order(design, order)
        ops.append({"kind": "setSequence", "order": order})
        reply = f"Re-ordered the objects (overlap-aware, colour-grouped, nearest-start). Jumps {base['jumps']}→{new['jumps']}, trims {base['trims']}→{new['trims']}, colour changes {base['colorChanges']}→{new['colorChanges']}."
    elif re.search(r"(reduce|fewer|less|merge).*(colou?rs?|threads?)|(colou?rs?).*(reduce|fewer)", m):
        n_match = re.search(r"(\d+)", m)
        cols = {}
        for o in objs:
            c = (o.get("color") or "#000000").lower()
            cols[c] = cols.get(c, 0) + max(get_stitches(o)["count"], 1)
        n = int(n_match.group(1)) if n_match else max(2, (len(cols) + 1) // 2)
        n = max(1, min(n, len(cols)))
        mapping = reduce_palette(cols, n)
        for old, new in mapping.items():
            if old != new:
                ops.append({"kind": "set", "ids": [o["id"] for o in objs if (o.get("color") or "").lower() == old], "props": {"color": new}})
        reply = f"Merged {len(cols)} thread colours into {n} by joining perceptually closest colours (weighted by stitch count): " + ", ".join(sorted(set(mapping.values()))) + "."
    elif re.search(r"(less|lighter|reduce|lower).*(dense|density)|(sparser|lighter embroidery)|less dense", m):
        ops.append({"kind": "scaleProp", "prop": "density", "factor": 1.25, "types": ["tatami", "satin", "fishbone"], "ids": ids})
        reply = f"Increased row spacing by 25% (≈20% fewer stitches) on {label}."
    elif re.search(r"(more|denser|increase).*dens|denser", m):
        ops.append({"kind": "scaleProp", "prop": "density", "factor": 0.85, "types": ["tatami", "satin", "fishbone"], "ids": ids})
        reply = f"Decreased row spacing by 15% on {label}. Keep spacing ≥ 0.30 mm to avoid thread breaks."
    elif re.search(r"kurti|kurta|suitable for", m):
        ops.append({"kind": "scaleProp", "prop": "density", "factor": 1.12, "types": ["tatami", "satin", "fishbone"], "ids": [o["id"] for o in objs]})
        for o in objs:
            if o.get("stitchType") in ("tatami", "satin") and o.get("underlay") == "none":
                g = shape_area(o)
                if g > 25:
                    ops.append({"kind": "set", "ids": [o["id"]], "props": {"underlay": "edge"}})
        ops.append({"kind": "set", "ids": [o["id"] for o in objs if o.get("stitchType") == "tatami"], "props": {"stitchLength": 3.0}})
        reply = ("Applied light-garment settings (row spacing +12%, tatami stitch length 3.0 mm, edge underlay for areas > 25 mm²). "
                 "These are generic starting values, NOT validated by embroidery testing on your fabric: run a test stitch-out.")
    elif re.search(r"suggest.*(thread|colou?r)|thread combination|palette|colou?r combination", m):
        cols = []
        for o in objs:
            c = (o.get("color") or "").lower()
            if c and c not in cols:
                cols.append(c)
        sug = []
        for c in cols[:4]:
            r, g, b = hex_to_rgb(c)
            sug.append((c, rgb_to_hex((255 - r * 0.15 - 20, 255 - g * 0.15 - 20, 255 - b * 0.15 - 20)), rgb_to_hex((r * 0.6, g * 0.6, b * 0.6))))
        reply = "Current threads: " + " ".join(cols) + ".\nSuggested companions (highlight / shadow tones derived mathematically from your colours, not from a thread chart): " + \
                "; ".join(f"{c} → highlight {h}, shadow {s}" for c, h, s in sug) + ".\nUse the Thread panel to snap colours to a palette and save a custom palette."
    elif re.search(r"border|improve", m) and "border" in m:
        tg = [o for o in objs if o.get("id") in ids and o.get("category") in ("border", "outline", "stem")] or [o for o in objs if o["id"] in ids]
        ops.append({"kind": "set", "ids": [o["id"] for o in tg], "props": {"stitchType": "satin", "density": 0.35, "underlay": "center", "pullComp": 0.25}})
        reply = f"Set {len(tg)} border/line object(s) to satin, 0.35 mm spacing, centre-walk underlay, 0.25 mm pull compensation. To repeat a motif as a border, use Pattern ▸ Border."
    elif re.search(r"digitize|use|make|convert|change|set", m) and any(w in STITCH_WORDS for w in re.findall(r"[a-z\-]+", m)):
        st = next(STITCH_WORDS[w] for w in re.findall(r"[a-z\-]+", m) if w in STITCH_WORDS)
        props = {"stitchType": st}
        if st == "running":
            props["underlay"] = "none"
        ops.append({"kind": "set", "ids": ids, "props": props})
        warn = ""
        if st == "satin":
            wide = [o for o in objs if o["id"] in ids and (o.get("closed", True)) and recommend_stitch(o)["stitchType"] == "tatami"]
            if wide:
                warn = f" Note: {len(wide)} of them are wide (> ~6.5 mm); satin stitches may be too long. The Quality panel will flag them."
        reply = f"Set stitch type to {st} on {label}.{warn}"
    elif re.search(r"prepare|ready|machine export|export", m):
        res = check_design(design)
        errs = [i for i in res["issues"] if i["severity"] == "error"]
        order = optimize_order(objs)
        ops.append({"kind": "setSequence", "order": order})
        for i in errs:
            if i.get("fix"):
                ops.extend(i["fix"]["ops"])
        left = [i for i in errs if not i.get("fix")]
        st = res["stats"]
        reply = (f"Applied optimised sequence" + (f" and {len([i for i in errs if i.get('fix')])} automatic fix(es) for errors" if errs else "") +
                 f". Design: {st['stitches']:,} stitches, {st['threadColors']} colours, {st['widthMm']}x{st['heightMm']} mm. "
                 + (f"Unresolved errors: {'; '.join(i['title'] for i in left)}. " if left else "") +
                 "Opening the Export dialog. Remember DST carries no thread colours.")
        ops.append({"kind": "openDialog", "dialog": "export"})
    elif re.search(r"how many|stitch count|total|statistic|size|how big|colou?rs", m):
        st = design_stats(design)
        reply = f"{st['stitches']:,} stitches, {st['objects']} objects, {st['threadColors']} thread colours, {st['widthMm']}x{st['heightMm']} mm. Estimated thread ≈ {st['estThreadM']} m and ≈ {st['estMinutes']} min (estimates)."
    elif re.search(r"recommend|which stitch|suggest.*stitch", m):
        tg = [o for o in objs if o["id"] in ids][:8]
        reply = "Stitch recommendations (rule-based): " + " ".join(f"• {o.get('name')}: {recommend_stitch(o)['stitchType']} ({recommend_stitch(o)['reason']})" for o in tg)
    else:
        reply = ("I understand these requests (rule-based, no LLM key configured): "
                 "'digitize this flower using satin', 'use tatami for the leaves', 'optimize the stitch sequence', 'reduce thread colors [to N]', "
                 "'make the design suitable for a kurti', 'make the embroidery less dense', 'suggest a thread combination', 'improve the border', "
                 "'find overlapping objects', 'prepare this design for machine export', 'how many stitches'. Select objects first to target them.")
    return {"message": reply, "ops": ops, "source": "rule-based"}


def shape_area(o):
    from engine.stitches import build_geometry
    g = build_geometry(o)
    return g.area if g is not None else 0


def _summary(design, selection):
    st = design_stats(design)
    objs = [{"id": o["id"], "name": o.get("name"), "category": o.get("category"), "stitchType": o.get("stitchType"), "color": o.get("color"),
             "angle": o.get("angle"), "density": o.get("density"), "underlay": o.get("underlay"), "seq": o.get("sequence"), "closed": o.get("closed", True)}
            for o in design.get("objects", [])][:80]
    return {"stats": {k: st[k] for k in ("stitches", "objects", "threadColors", "widthMm", "heightMm", "jumps", "trims", "colorChanges")},
            "machine": {k: machine_of(design)[k] for k in ("hoopWidth", "hoopHeight", "needles")}, "selection": selection, "objects": objs}


SYSTEM = """You are an embroidery digitizing assistant inside an editor. You see a JSON summary of the design.
Reply ONLY with JSON: {"message": str, "ops": [...]}. Allowed ops:
{"kind":"set","ids":[...],"props":{stitchType:'satin'|'tatami'|'fishbone'|'running'|'zigzag', color:'#rrggbb', angle:number, density:number(mm 0.25-1.0), underlay:'none'|'center'|'edge'|'zigzag', stitchLength:number}}
{"kind":"scaleProp","prop":"density","factor":number,"types":["tatami","satin"],"ids":[...]}
{"kind":"setSequence","order":[all ids]} {"kind":"select","ids":[...]} {"kind":"delete","ids":[...]}
Be honest about limits; do not invent machine compatibility. Keep message under 120 words."""


def claude_reply(message: str, design: dict, selection: List[str], history: List[dict]):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = {"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), "max_tokens": 1200, "system": SYSTEM,
            "messages": [*[{"role": h["role"], "content": h["content"]} for h in history[-6:]],
                         {"role": "user", "content": json.dumps({"request": message, "design": _summary(design, selection)})}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    text = "".join(b.get("text", "") for b in out.get("content", []))
    j = json.loads(text[text.index("{"): text.rindex("}") + 1])
    valid = {o["id"] for o in design.get("objects", [])}
    ops = []
    for op in j.get("ops", []):
        if op.get("kind") in ("set", "scaleProp", "select", "delete") and all(i in valid for i in op.get("ids", [])):
            ops.append(op)
        elif op.get("kind") == "setSequence" and set(op.get("order", [])) <= valid:
            ops.append(op)
    return {"message": str(j.get("message", "")), "ops": ops, "source": "claude"}


def respond(message, design, selection, history=None):
    try:
        r = claude_reply(message, design, selection or [], history or [])
        if r:
            return r
    except Exception as e:
        rb = rule_based(message, design, selection or [])
        rb["message"] += f"\n(LLM call failed: {type(e).__name__}; used the rule-based assistant.)"
        return rb
    return rule_based(message, design, selection or [])
