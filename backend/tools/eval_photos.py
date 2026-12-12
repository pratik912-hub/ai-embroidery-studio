"""Batch evaluation on real photos:  python backend/tools/eval_photos.py [photo_dir] [out_dir] [--only p01,p04]

For each photo: run the digitizing pipeline, then score visual similarity / stitch quality / machine readiness
separately, and write   <out_dir>/<name>_cmp.jpg   (photo | rendered stitches) for visual inspection.
"""
from __future__ import annotations

import base64
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from engine.compile import DEFAULT_MACHINE  # noqa: E402
from engine.quality import check_design  # noqa: E402
from pipeline.digitize import run_pipeline  # noqa: E402
from pipeline.evaluate import evaluate  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only = set(a.split("=", 1)[1].split(","))
    root = os.path.dirname(os.path.dirname(HERE))
    src = args[0] if args else os.path.join(root, "data", "test_photos")
    out = args[1] if len(args) > 1 else os.path.join(root, "data", "test_photos", "_eval")
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if only and name not in only:
            continue
        data = open(f, "rb").read()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        width_mm = round(170 * min(1.0, w / h), 1)  # largest size that fits a 170 mm square field
        t0 = time.time()
        try:
            r = run_pipeline(data, target_width_mm=width_mm)
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {e}")
            rows.append({"name": name, "error": str(e)})
            continue
        t_pipe = time.time() - t0
        design = {"name": name, "objects": r["objects"], "reference": r["reference"], "machine": dict(DEFAULT_MACHINE)}
        chk = check_design(design)
        ev = evaluate(design, chk)
        v = ev["visual"] or {}
        row = {"name": name, "sec": round(t_pipe, 1), "objects": len(r["objects"]), "stitches": chk["stats"]["stitches"],
               "colours": chk["stats"]["threadColors"], "jumps": chk["stats"]["jumps"], "visual": v.get("score"), "f1": v.get("coverageF1"),
               "P": v.get("precision"), "R": v.get("recall"), "colour": v.get("colour"), "ssim": v.get("structure"),
               "stitchQ": ev["stitchQuality"]["score"], "machine": ev["machine"]["score"], "ready": ev["machine"]["ready"],
               "types": {}}
        for o in r["objects"]:
            row["types"][o["stitchType"]] = row["types"].get(o["stitchType"], 0) + 1
        rows.append(row)
        print(json.dumps(row))
        if v.get("render"):
            rend = cv2.imdecode(np.frombuffer(base64.b64decode(v["render"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
            ph = cv2.resize(im, (rend.shape[1], rend.shape[0]), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(out, f"{name}_cmp.jpg"), cv2.hconcat([ph, rend]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    ok = [r for r in rows if r.get("visual") is not None]
    if ok:
        print("MEAN visual %.1f | stitchQ %.1f | machine %.1f | n=%d" % (
            sum(r["visual"] for r in ok) / len(ok), sum(r["stitchQ"] for r in ok) / len(ok), sum(r["machine"] for r in ok) / len(ok), len(ok)))
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
