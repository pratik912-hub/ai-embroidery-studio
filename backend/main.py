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
from engine.compile import DEFAULT_MACHINE, design_stats, get_stitches, machine_of
from engine.interface import ENGINES
from engine.optimize import evaluate_order, optimize_order
from engine.quality import check_design, recommend_stitch
from pipeline.analyze import split_object
from pipeline.digitize import run_pipeline
from pipeline.sample import make_sample_flower

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.join(ROOT, "data", "projects")
os.makedirs(PROJECT_DIR, exist_ok=True)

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


def _params(width, colors, minmm2, bg, detail):
    return dict(target_width_mm=float(width), max_colors=int(colors), min_object_mm2=float(minmm2), remove_bg=bg, detail=float(detail))


@app.post("/api/digitize")
async def digitize(file: UploadFile = File(...), targetWidthMm: float = Form(150), maxColors: int = Form(10), minObjectMm2: float = Form(1),
                   removeBackground: str = Form("auto"), detail: float = Form(0.6), crop: str = Form("")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    try:
        c = [float(v) for v in crop.split(",")] if crop else None
        return run_pipeline(data, crop=c, **_params(targetWidthMm, maxColors, minObjectMm2, removeBackground, detail))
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
            res[o["id"]] = {"underlay": r["underlay"], "top": r["top"], "count": r["count"], "length": r["length"], "key": r["key"], "error": r.get("error")}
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
    base, new = evaluate_order(design, order)
    return {"order": order, "before": base, "after": new}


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
        "vp3": "application/octet-stream", "svg": "image/svg+xml"}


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
    if fmt != "svg" and stats["stitches"] == 0:
        raise HTTPException(422, "Design has no stitches to export.")
    if fmt == "svg":
        data = exp.export_svg(design, include_stitches=body.get("includeStitches", True)).encode()
        verification = {"objects": len(design.get("objects", [])), "note": "Vector paths in mm; stitch layer is illustrative."}
    else:
        data = exp.export_machine(design, fmt)
        verification = {"expectedStitches": stats["stitches"], "expectedColorChanges": stats["colorChanges"]}
        if fmt == "dst":
            v = exp.decode_dst(data)  # independent re-read of the bytes we just produced
            verification.update({"reread": v, "ok": v["ended"] and v["stitches"] == stats["stitches"] and v["colorChanges"] == stats["colorChanges"]})
        else:
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "x." + fmt)
                open(p, "wb").write(data)
                pat = pyembroidery.read(p)
                n = sum(1 for s in pat.stitches if s[2] == pyembroidery.STITCH)
                verification.update({"reread": {"stitches": n, "threads": len(pat.threadlist)}, "ok": n >= stats["stitches"] * 0.95})
    return {"filename": f"{name}.{fmt}", "mime": MIME[fmt], "dataBase64": base64.b64encode(data).decode(), "bytes": len(data),
            "info": info, "stats": stats, "verification": verification}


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
    with open(os.path.join(PROJECT_DIR, _pname(name) + ".json"), "w") as f:
        json.dump(project, f)
    return {"ok": True}


@app.get("/api/projects/{name}")
def load_project(name: str):
    p = os.path.join(PROJECT_DIR, _pname(name) + ".json")
    if not os.path.exists(p):
        raise HTTPException(404, "Not found")
    return json.load(open(p))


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
