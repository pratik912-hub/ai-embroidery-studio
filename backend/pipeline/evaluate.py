"""Design evaluation: three SEPARATE scores.

1. Visual similarity  - how much the stitched result looks like the photo. The real stitch stream is rasterised (threads
   ~0.4 mm wide, in thread colours, on the fabric colour) and compared with the reference photo. The comparison mask is
   built independently of the detector ("pixels that differ from the fabric colour"), so a detector that misses
   embroidery is penalised instead of being graded against its own output.
2. Stitch quality     - derived from the rule-based checker (density, long/short stitches, small objects, jumps...).
3. Machine readiness  - pass/fail checklist (hoop, stitch count, needles, stitch length, DST round-trip...).

These are automatic proxies, not a human judgement. Printed fabric (prints count as 'not fabric') and strong shadows
lower the visual score even when the embroidery itself is digitised well.
"""
from __future__ import annotations

import base64
import math
from typing import Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from engine.compile import compile_stream, machine_of, STITCH, JUMP, TRIM, COLOR_CHANGE, END, get_stitches, ordered

EVAL_SIDE = 640


def _decode_data_url(url: str) -> Optional[np.ndarray]:
    if not url or "," not in url:
        return None
    raw = base64.b64decode(url.split(",", 1)[1])
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return im


def _hex_bgr(h: str):
    h = (h or "#000000").lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _true_lab(bgr: np.ndarray) -> np.ndarray:
    """CIELAB with L in 0..100 (OpenCV's 8-bit Lab scales L by 2.55, which would exaggerate lightness differences)."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def fabric_colour(bgr: np.ndarray) -> np.ndarray:
    """Median Lab of a 6% border band (the garment fabric surrounds the embroidery in a cropped photo)."""
    lab = _true_lab(bgr)
    H, W = lab.shape[:2]
    b = max(2, int(min(H, W) * 0.06))
    band = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    return np.median(band, axis=0)


def render_design(design: dict, W: int, H: int, mm_px: float, bg_bgr) -> tuple:
    """Rasterise the visible objects' stitches (sequence order). Returns (image, coverage mask)."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = bg_bgr
    cov = np.zeros((H, W), np.uint8)
    th = max(1, int(round(0.42 / mm_px)))

    def px(x, y):
        return (int(round(x / mm_px + W / 2)), int(round(y / mm_px + H / 2)))

    for o in ordered(design.get("objects", [])):
        r = get_stitches(o)
        col = _hex_bgr(o.get("color"))
        for layer in (r["underlay"], r["top"]):
            run = []
            for x, y, f in layer:
                if f == 1 and run:
                    if len(run) > 1:
                        p = np.array(run, np.int32).reshape(-1, 1, 2)
                        cv2.polylines(img, [p], False, col, th, cv2.LINE_AA)
                        cv2.polylines(cov, [p], False, 255, th)
                    run = []
                run.append(px(x, y))
            if len(run) > 1:
                p = np.array(run, np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [p], False, col, th, cv2.LINE_AA)
                cv2.polylines(cov, [p], False, 255, th)
    return img, cov


def visual_similarity(design: dict) -> Optional[dict]:
    ref = design.get("reference") or {}
    photo = _decode_data_url(ref.get("dataUrl", ""))
    if photo is None or not ref.get("widthMm"):
        return None
    H0, W0 = photo.shape[:2]
    s = min(1.0, EVAL_SIDE / max(H0, W0))
    photo = cv2.resize(photo, (max(8, int(W0 * s)), max(8, int(H0 * s))), interpolation=cv2.INTER_AREA)
    H, W = photo.shape[:2]
    mm_px = float(ref["widthMm"]) / W
    fab = fabric_colour(photo)
    fab_bgr = np.clip(cv2.cvtColor(np.float32([[fab]]), cv2.COLOR_LAB2BGR)[0, 0] * 255, 0, 255).astype(int).tolist()
    rend, cov = render_design(design, W, H, mm_px, fab_bgr)
    # blur both: compare colour/structure at thread-group scale, not individual thread texture
    sig = max(1.0, 0.6 / mm_px)
    lab_p = _true_lab(cv2.GaussianBlur(photo, (0, 0), sig))
    lab_r = _true_lab(cv2.GaussianBlur(rend, (0, 0), sig))
    # detector-independent "embroidery-ish" mask: differs from fabric colour (shading tolerant: L weighted low)
    d_fab = np.sqrt((((lab_p - fab) * np.array([0.5, 1, 1], np.float32)) ** 2).sum(-1))
    distinct = (d_fab > 10).astype(np.uint8)
    distinct = cv2.morphologyEx(distinct, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    covd = cv2.dilate(cov, np.ones((3, 3), np.uint8)) > 0
    dist_b = distinct > 0
    tp = float((covd & dist_b).sum())
    prec = tp / max(covd.sum(), 1)
    rec = tp / max(dist_b.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    S = covd | dist_b
    if S.sum() < 20:
        return None
    de = np.sqrt(((lab_p - lab_r) ** 2).sum(-1))
    colour = float(np.clip(1 - de[S] / 30.0, 0, 1).mean())
    ys, xs = np.nonzero(S)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gp = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), sig * 1.5), cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    gr = cv2.cvtColor(cv2.GaussianBlur(rend, (0, 0), sig * 1.5), cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    ssim = float(structural_similarity(gp, gr, data_range=255, win_size=min(7, (min(gp.shape) // 2) * 2 + 1))) if min(gp.shape) >= 7 else 0.0
    ssim = max(0.0, ssim)
    score = 0.45 * f1 + 0.35 * colour + 0.20 * ssim
    ok, buf = cv2.imencode(".jpg", rend, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return {"score": round(100 * score, 1), "coverageF1": round(100 * f1, 1), "precision": round(100 * prec, 1), "recall": round(100 * rec, 1),
            "colour": round(100 * colour, 1), "structure": round(100 * ssim, 1),
            "render": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None,
            "method": "stitches rasterised (0.42 mm threads) vs photo; coverage vs a fabric-distance mask that is independent of the detector; colour = 1-ΔE76/30; structure = SSIM",
            "note": "Automatic proxy. Printed fabric, sequins/mirrors and strong shadows count as 'not fabric' and lower the score."}


def stitch_quality(check: dict) -> dict:
    issues = check.get("issues", [])
    st = check.get("stats", {})
    pen = {"error": 12, "warn": 4, "info": 1}
    counted = {}
    score = 100.0
    for i in issues:
        k = (i["code"], i["severity"])
        counted[k] = counted.get(k, 0) + 1
        if counted[k] <= 5:  # many copies of the same problem: cap the penalty
            score -= pen.get(i["severity"], 0)
    n = max(st.get("stitches", 0), 1)
    jumps_per_k = st.get("jumps", 0) * 1000 / n
    score -= min(15, max(0, jumps_per_k - 4) * 1.5)
    return {"score": round(max(0.0, score), 1), "jumpsPer1000": round(jumps_per_k, 1),
            "issueCounts": {s: sum(1 for i in issues if i["severity"] == s) for s in ("error", "warn", "info")},
            "note": "Rule-based: starts at 100, minus 12 per error, 4 per warning, 1 per tip (max 5 of a kind), minus travel above 4 jumps/1000 stitches."}


def machine_readiness(design: dict, check: dict) -> dict:
    from engine import export as exp
    m = machine_of(design)
    st = check.get("stats", {})
    items = []

    def add(name, ok, detail, critical=True):
        items.append({"check": name, "ok": bool(ok), "detail": detail, "critical": critical})

    add("Fits max design area", st.get("widthMm", 0) <= min(m["maxWidth"], m["hoopWidth"]) and st.get("heightMm", 0) <= min(m["maxHeight"], m["hoopHeight"]),
        f"{st.get('widthMm', 0)} x {st.get('heightMm', 0)} mm vs {min(m['maxWidth'], m['hoopWidth'])} x {min(m['maxHeight'], m['hoopHeight'])} mm")
    add("Stitch count within limit", st.get("stitches", 0) <= m["maxStitches"], f"{st.get('stitches', 0):,} / {m['maxStitches']:,}")
    add("Colours fit the needles", st.get("threadColors", 0) <= m["needles"], f"{st.get('threadColors', 0)} colours, {m['needles']} needles")
    add("Longest stitch within machine limit", st.get("maxStitchMm", 0) <= m["maxStitchLength"] + 0.01, f"{st.get('maxStitchMm', 0)} mm / {m['maxStitchLength']} mm")
    add("Jumps within limit", st.get("jumps", 0) <= m["maxJumps"], f"{st.get('jumps', 0)} / {m['maxJumps']}", critical=False)
    add("Trims within limit", st.get("trims", 0) <= m["maxTrims"], f"{st.get('trims', 0)} / {m['maxTrims']}", critical=False)
    empty = [o for o in design.get("objects", []) if o.get("visible", True) and get_stitches(o)["count"] == 0]
    add("No empty objects", not empty, f"{len(empty)} visible object(s) produce no stitches", critical=False)
    if st.get("stitches", 0):
        try:
            data = exp.export_machine(design, "dst")
            v = exp.decode_dst(data)
            add("DST encodes and re-reads identically", v["ended"] and v["stitches"] == st["stitches"] and v["colorChanges"] == st["colorChanges"],
                f"re-read {v['stitches']:,} stitches, {v['colorChanges']} colour changes (expected {st['stitches']:,} / {st['colorChanges']})")
        except Exception as e:  # pragma: no cover
            add("DST encodes and re-reads identically", False, f"{type(e).__name__}: {e}")
    else:
        add("Design has stitches", False, "no stitches")
    crit_fail = [i for i in items if not i["ok"] and i["critical"]]
    passed = sum(1 for i in items if i["ok"])
    return {"score": round(100 * passed / len(items), 1), "ready": not crit_fail, "items": items,
            "note": "Checked against the configured machine profile and an independent DST decoder. Not tested on a physical machine."}


def evaluate(design: dict, check: Optional[dict] = None) -> dict:
    from engine.quality import check_design
    check = check or check_design(design)
    return {"visual": visual_similarity(design), "stitchQuality": stitch_quality(check), "machine": machine_readiness(design, check)}
