"""FastAPI backend for AI Embroidery Studio. Run:  uvicorn main:app --port 8000  (from /backend)"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(__file__))

import cv2
import pyembroidery
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

import assistant
from engine import export as exp
import hashlib

from engine.autoparams import FABRICS, auto_params_all
from engine.compile import DEFAULT_MACHINE, design_stats, get_stitches, machine_of
from engine.interface import ENGINES
from engine.optimize import auto_entry_exit, evaluate_order, optimize_order
from engine.quality import check_design, recommend_stitch
from pipeline.analyze import split_object
from pipeline.digitize import run_pipeline
from pipeline.evaluate import evaluate as evaluate_design
from pipeline.sample import make_sample_flower

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.join(ROOT, "data", "projects")
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")  # original photos, byte-for-byte (the reference is preserved)
os.makedirs(PROJECT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="AI Embroidery Studio API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return {"ok": True, "pyembroidery": getattr(pyembroidery, "__version__", "?"), "opencv": cv2.__version__,
            "assistant": "claude" if llm else "rule-based", "imageAnalysis": "rule-based (classical computer vision)",
            "engines": [e.available() for e in ENGINES], "defaultMachine": DEFAULT_MACHINE}


@app.get("/api/formats")
def formats():
    return exp.FORMAT_INFO


def _params(width, colors, minmm2, bg, detail, fabric=None):
    if not (5 <= float(width) <= 2000):
        raise HTTPException(422, "Target width must be between 5 and 2000 mm")
    if not (1 <= int(colors) <= 40):
        raise HTTPException(422, "Max colours must be between 1 and 40")
    return dict(target_width_mm=float(width), max_colors=int(colors), min_object_mm2=float(minmm2), remove_bg=bg, detail=float(detail), fabric=fabric)


MAX_UPLOAD = 40 * 1024 * 1024


@app.post("/api/digitize")
async def digitize(file: UploadFile = File(...), targetWidthMm: float = Form(150), maxColors: int = Form(10), minObjectMm2: float = Form(1),
                   removeBackground: str = Form("auto"), detail: float = Form(0.6), crop: str = Form(""), fabric: str = Form(""),
                   useSam: str = Form("true")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image larger than 40 MB")
    sha = hashlib.sha1(data).hexdigest()[:16]
    ext = os.path.splitext(file.filename or "")[1].lower()[:6] or ".img"
    up = os.path.join(UPLOAD_DIR, sha + re.sub(r"[^a-z0-9.]", "", ext))
    if not os.path.exists(up):
        with open(up, "wb") as fh:
            fh.write(data)
    try:
        c = [float(v) for v in crop.split(",")] if crop else None
        r = run_pipeline(data, crop=c, use_sam=useSam.strip().lower() not in ("false", "0", "off", "no"),
                         **_params(targetWidthMm, maxColors, minObjectMm2, removeBackground, detail, fabric or None))
        r["reference"]["originalId"] = os.path.basename(up)
        r["reference"]["originalName"] = file.filename
        r["reference"]["crop"] = c
        return r
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not analyse image: {type(e).__name__}: {e}")


@app.post("/api/digitize-sample")
def digitize_sample(body: dict = Body(default={})):
    img = make_sample_flower()
    data = cv2.imencode(".png", img)[1].tobytes()
    return run_pipeline(data, demo=True, **_params(body.get("targetWidthMm", 100), body.get("maxColors", 10), body.get("minObjectMm2", 1),
                                                   body.get("removeBackground", "auto"), body.get("detail", 0.6)))


@app.post("/api/stitch")
def stitch(body: dict = Body(...)):
    ids = body.get("ids")
    res = {}
    for o in body.get("objects", []):
        if ids is None or o["id"] in ids:
            r = get_stitches(o)
            res[o["id"]] = {"underlay": r["underlay"], "top": r["top"], "count": r["count"], "length": r["length"], "key": r["key"], "error": r.get("error"),
                            "stops": r.get("stops"), "entry": r.get("entry"), "exit": r.get("exit")}
    return {"results": res}


@app.post("/api/check")
def check(design: dict = Body(...)):
    return check_design(design)


@app.post("/api/recommend")
def recommend(obj: dict = Body(...)):
    return recommend_stitch(obj)


@app.post("/api/optimize")
def optimize(design: dict = Body(...)):
    order = optimize_order(design.get("objects", []))
    ee = auto_entry_exit(design.get("objects", []), order) if design.get("entryExit", True) else {}
    base, new = evaluate_order(design, order, ee)
    return {"order": order, "entryExit": ee, "before": base, "after": new}


@app.post("/api/evaluate")
def evaluate_route(design: dict = Body(...)):
    """Three separate scores: visual similarity to the reference photo, stitch quality, machine readiness."""
    return evaluate_design(design)


@app.get("/api/fabrics")
def fabrics():
    return FABRICS


@app.post("/api/autoparams")
def autoparams(body: dict = Body(...)):
    """Re-derive stitch type + parameters (spacing, underlay, pull comp, length, angle) per object for a fabric."""
    objs = auto_params_all(body.get("objects", []), body.get("fabric"), body.get("ids"))
    return {"objects": objs}


@app.post("/api/split-line")
def split_line(body: dict = Body(...)):
    """Split a closed object with a cutting line (knife tool)."""
    from shapely.geometry import LineString
    from shapely.ops import split as shp_split
    from engine.stitches import build_geometry
    obj, line = body.get("object") or {}, body.get("line") or []
    g = build_geometry(obj)
    if g is None or len(line) < 2:
        raise HTTPException(422, "Need a closed object and a cutting line")
    a, b = line[0], line[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = max((dx * dx + dy * dy) ** 0.5, 1e-9)
    ext = 1000.0
    cutter = LineString([(a[0] - dx / L * ext, a[1] - dy / L * ext)] + [tuple(p) for p in line[1:-1]] + [(b[0] + dx / L * ext, b[1] + dy / L * ext)])
    parts = [p for p in shp_split(g, cutter).geoms if p.geom_type == "Polygon" and p.area > 0.05]
    if len(parts) < 2:
        raise HTTPException(422, "The line does not cut the object into two pieces")
    out = [{"points": [[round(x, 3), round(y, 3)] for x, y in list(p.exterior.coords)[:-1]],
            "holes": [[[round(x, 3), round(y, 3)] for x, y in list(r.coords)[:-1]] for r in p.interiors]} for p in parts]
    return {"parts": out}


@app.get("/api/uploads/{name}")
def get_upload(name: str):
    p = os.path.join(UPLOAD_DIR, os.path.basename(name))
    if not os.path.exists(p):
        raise HTTPException(404, "Original photo not found")
    return FileResponse(p)


@app.post("/api/sam/click")
def sam_click(body: dict = Body(...)):
    """Click tool: outline of the element under the clicked point(s) on the reference photo, as candidate stitch objects.
    body: {key?, originalId?, crop?, dataUrl?, widthMm, points: [[x, y, label]], view?: [x0, y0, x1, y1], palette?, fabric?}"""
    from pipeline import clickseg, sam as sam_mod
    if not sam_mod.available():
        raise HTTPException(503, "The SAM model is not installed. Run: python backend/tools/get_sam.py (needs onnxruntime).")
    key = body.get("key")
    try:
        img = clickseg.get_image(key)
    except clickseg.NeedImage:
        img = None
        oid = body.get("originalId")
        if oid:
            p = os.path.join(UPLOAD_DIR, os.path.basename(str(oid)))
            if os.path.exists(p):
                img = clickseg.image_from_original(p, body.get("crop"))
                wm, hm = float(body.get("widthMm") or 0), float(body.get("heightMm") or 0)
                # the original must line up with the reference (an older project may not know its crop): else use the reference
                if wm > 0 and hm > 0 and abs(img.shape[1] / img.shape[0] - wm / hm) > 0.01 * wm / hm:
                    img = None
        if img is None and body.get("dataUrl"):
            img = clickseg.image_from_data_url(str(body["dataUrl"]))
        if img is None:
            raise HTTPException(409, "need-image")
        key = clickseg.put_image(img)
    try:
        w = float(body.get("widthMm") or 0)
        if w <= 0:
            raise ValueError("widthMm missing")
        return clickseg.click(img, key, w, body.get("points") or [], body.get("view"), body.get("palette") or [], body.get("fabric"))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/sam/place")
def sam_place(body: dict = Body(...)):
    """Fit a clicked element into the design: overlap with existing fills (cut the new one / cut the existing ones /
    keep) and the sewing position. body: {object, objects, mode?, fabric?}"""
    from pipeline import clickseg
    try:
        return clickseg.place(body.get("object") or {}, body.get("objects") or [], str(body.get("mode") or "cut-new"),
                              body.get("fabric"))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/split")
def split(obj: dict = Body(...)):
    parts = split_object(obj)
    if not parts:
        raise HTTPException(422, "No separable lobes found in this object (shape is compact).")
    return {"parts": parts}


@app.post("/api/assistant")
def assistant_route(body: dict = Body(...)):
    return assistant.respond(body.get("message", ""), body.get("design", {}), body.get("selection", []), body.get("history", []))


MIME = {"dst": "application/octet-stream", "pes": "application/octet-stream", "exp": "application/octet-stream", "jef": "application/octet-stream",
        "vp3": "application/octet-stream", "svg": "image/svg+xml", "tbf": "application/octet-stream", "u01": "application/octet-stream",
        "worksheet": "text/html"}


@app.post("/api/export")
def export(body: dict = Body(...)):
    design, fmt = body.get("design", {}), body.get("format", "dst").lower()
    info = exp.FORMAT_INFO.get(fmt)
    if info is None:
        raise HTTPException(400, f"Unknown format {fmt}")
    if not info["implemented"]:
        raise HTTPException(501, info["note"])
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", design.get("name") or "design")[:40] or "design"
    stats = design_stats(design)
    if fmt not in ("svg", "worksheet") and stats["stitches"] == 0:
        raise HTTPException(422, "Design has no stitches to export.")
    if fmt == "svg":
        data = exp.export_svg(design, include_stitches=body.get("includeStitches", True)).encode()
        verification = {"objects": len(design.get("objects", [])), "note": "Vector paths in mm; stitch layer is illustrative."}
    elif fmt == "worksheet":
        data = exp.worksheet_html(design).encode("utf-8")
        verification = {"note": "Printable operator sheet (open in a browser and print)."}
    else:
        data = exp.export_machine(design, fmt)
        exp_cc = stats["colorChanges"] + stats["stops"]
        verification = {"expectedStitches": stats["stitches"], "expectedColorChanges": stats["colorChanges"], "expectedStops": stats["stops"]}
        if fmt == "dst":
            v = exp.decode_dst(data)  # independent re-read of the bytes we just produced (our own decoder, not pyembroidery)
            verification.update({"reread": v, "decoder": "independent Tajima DST decoder",
                                 "ok": v["ended"] and v["stitches"] == stats["stitches"] and v["colorChanges"] == exp_cc,
                                 "note": "DST encodes a STOP like a colour change (C3): stops are counted as colour changes on re-read."})
        else:
            v = exp.reread(data, fmt)
            blocks = v.get("colorChanges", 0) + v.get("stops", 0) + max(0, v.get("needleSets", 0) - 1)
            verification.update({"reread": v, "decoder": "pyembroidery reader",
                                 "ok": bool(v.get("readable")) and v["stitches"] >= stats["stitches"] * 0.99 and blocks >= stats["colorChanges"]})
    if fmt in ("tbf", "u01", "dst", "worksheet"):
        verification["needlePlan"] = stats["needlePlan"]
    return {"filename": f"{name}.{'html' if fmt == 'worksheet' else fmt}", "mime": MIME.get(fmt, "application/octet-stream"),
            "dataBase64": base64.b64encode(data).decode(), "bytes": len(data), "info": info, "stats": stats, "verification": verification}


# ---- local project store (JSON files in data/projects) ----
def _pname(n: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_\- ]+", "", n).strip()[:60]
    if not n:
        raise HTTPException(400, "Invalid project name")
    return n


@app.get("/api/projects")
def projects():
    out = []
    for f in sorted(os.listdir(PROJECT_DIR), key=lambda x: -os.path.getmtime(os.path.join(PROJECT_DIR, x))):
        if f.endswith(".json"):
            out.append({"name": f[:-5], "modified": os.path.getmtime(os.path.join(PROJECT_DIR, f)), "bytes": os.path.getsize(os.path.join(PROJECT_DIR, f))})
    return out


@app.put("/api/projects/{name}")
def save_project(name: str, project: dict = Body(...)):
    with open(os.path.join(PROJECT_DIR, _pname(name) + ".json"), "w", encoding="utf-8") as f:
        json.dump(project, f)
    return {"ok": True}


@app.get("/api/projects/{name}")
def load_project(name: str):
    p = os.path.join(PROJECT_DIR, _pname(name) + ".json")
    if not os.path.exists(p):
        raise HTTPException(404, "Not found")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@app.delete("/api/projects/{name}")
def delete_project(name: str):
    p = os.path.join(PROJECT_DIR, _pname(name) + ".json")
    if os.path.exists(p):
        os.remove(p)
    return {"ok": True}


DIST = os.path.join(ROOT, "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        return FileResponse(f if path and os.path.isfile(f) else os.path.join(DIST, "index.html"))
