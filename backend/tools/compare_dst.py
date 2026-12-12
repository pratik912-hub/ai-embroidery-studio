"""Compare our auto-digitizing with a PROFESSIONAL machine file of the same design.

    python backend/tools/compare_dst.py <photo> <pro.dst> <out_dir> [--width=MM] [--fabric=NAME]

1. Registers the professional DST onto the photo (scale, 0/180 deg, mirror, offset) by FFT correlation with the
   photo's non-fabric pixels. This does not use our output, so it is an independent ground truth.
   The registration also gives the photo's real width in mm.
2. Runs our pipeline on the photo at that real width (unless --width is given).
3. Reports what the professional stitched that we skip (red), what we stitch that the professional did not
   (blue), the overlap (green), and stitch-construction statistics side by side.

Writes <out_dir>/<name>_vs_pro.jpg (photo | professional | ours | overlap) and <name>_vs_pro.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyembroidery as pe  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from engine.compile import DEFAULT_MACHINE, compile_stream, STITCH, JUMP, TRIM, COLOR_CHANGE, STOP  # noqa: E402
from engine.quality import check_design  # noqa: E402
from pipeline.digitize import run_pipeline  # noqa: E402
from pipeline.evaluate import _true_lab, fabric_colour, render_design  # noqa: E402

WORK = 900  # working resolution (long side, px)


# ------------------------------------------------------------------------------------------- stitch streams
def read_dst(path: str):
    """-> list of runs (each an (N,2) array in mm, y down), colour changes, jumps, trims, stitches."""
    p = pe.read_dst(path)
    runs, cur, n_st, n_j, n_t, n_c = [], [], 0, 0, 0, 0
    for x, y, c in p.stitches:
        k = c & pe.COMMAND_MASK
        if k == pe.STITCH:
            cur.append((x / 10.0, y / 10.0))
            n_st += 1
        else:
            if len(cur) > 1:
                runs.append(np.array(cur))
            cur = [(x / 10.0, y / 10.0)] if k == pe.JUMP else []
            n_j += k == pe.JUMP
            n_t += k == pe.TRIM
            n_c += k in (pe.COLOR_CHANGE, pe.STOP)
    if len(cur) > 1:
        runs.append(np.array(cur))
    return runs, {"stitches": n_st, "jumps": n_j, "trims": n_t, "colourChanges": n_c}


def our_runs(design: dict):
    stream = compile_stream(design["objects"], design["machine"])
    runs, cur, n = [], [], {"stitches": 0, "jumps": 0, "trims": 0, "colourChanges": 0}
    for x, y, c in stream:
        if c == STITCH:
            cur.append((x, y))
            n["stitches"] += 1
        else:
            if len(cur) > 1:
                runs.append(np.array(cur))
            cur = [(x, y)] if c == JUMP else []
            n["jumps"] += c == JUMP
            n["trims"] += c == TRIM
            n["colourChanges"] += c in (COLOR_CHANGE, STOP)
    if len(cur) > 1:
        runs.append(np.array(cur))
    return runs, n


def construction_mix(runs) -> dict:
    """Classify stitches by local geometry: satin (back-and-forth zig-zag), fill (forward stitches packed in
    parallel rows), running (forward, isolated). Same rule for both files."""
    seg_all, kinds = [], []
    for r in runs:
        if len(r) < 3:
            continue
        v = np.diff(r, axis=0)
        L = np.hypot(*v.T)
        cos = np.einsum("ij,ij->i", v[:-1], v[1:]) / (L[:-1] * L[1:] + 1e-9)
        for i in range(1, len(v)):
            seg_all.append(((r[i] + r[i + 1]) / 2, L[i], cos[i - 1]))
    if not seg_all:
        return {}
    mids = np.array([s[0] for s in seg_all])
    from scipy.spatial import cKDTree
    tree = cKDTree(mids)
    counts = np.array([len(x) for x in tree.query_ball_point(mids, 1.2)])
    sat = fil = run = 0
    for (m, L, c), cnt in zip(seg_all, counts):
        if c < -0.5 and L > 0.9:
            sat += 1
        elif cnt >= 6 and L >= 1.5:
            fil += 1
        else:
            run += 1
    tot = max(sat + fil + run, 1)
    lens = np.array([s[1] for s in seg_all])
    hist, edges = np.histogram(lens, bins=[0, 1, 2, 3, 4, 5, 6, 7, 8, 13])
    return {"satinPct": round(100 * sat / tot, 1), "fillPct": round(100 * fil / tot, 1), "runPct": round(100 * run / tot, 1),
            "lenMedian": round(float(np.median(lens)), 2), "lenP90": round(float(np.percentile(lens, 90)), 2),
            "lenHist": {f"{int(a)}-{int(b)}": int(h) for a, b, h in zip(edges[:-1], edges[1:], hist)}}


def raster_runs(runs, xform, W: int, H: int, th: int) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for r in runs:
        p = xform(r)
        cv2.polylines(m, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, 255, th)
    return m


# ------------------------------------------------------------------------------------------- registration
def evidence(photo: np.ndarray) -> np.ndarray:
    """Pixels that differ from their LOCAL background (large median), so lighting gradients, shadows and big plain
    areas (hanger, wall) are not counted as embroidery."""
    H, W = photo.shape[:2]
    f = 300.0 / max(H, W)
    sm = cv2.resize(photo, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA) if f < 1 else photo
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)
    k = int(max(sm.shape[:2]) / 3) | 1
    k = min(k, 255)
    bg = np.dstack([cv2.medianBlur(lab[..., i], k) for i in range(3)]).astype(np.float32)
    d = (lab.astype(np.float32) - bg) * np.array([100 / 255.0, 1, 1], np.float32)
    de = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    e = (de > 12).astype(np.uint8)
    e = cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if f < 1:
        e = cv2.resize(e, (W, H), interpolation=cv2.INTER_NEAREST)
    return e.astype(np.float32)


def _base_fn(lo, hi, rot, mir):
    ext = hi - lo

    def base(p):
        q = p - lo
        if mir:
            q = np.column_stack([ext[0] - q[:, 0], q[:, 1]])
        if rot == 180:
            q = ext - q
        return q
    return base


def _corr(E, runs, base, ext, s, sy=None):
    """Best offset for the pro file at scale s (or s, sy): maximise F1 = 2|D n E| / (|D inside the frame| + |E|)."""
    sv = np.array([s, s if sy is None else sy])
    w, h = int(ext[0] * sv[0]) + 3, int(ext[1] * sv[1]) + 3
    D = raster_runs(runs, lambda p: base(p) * sv + 1, w, h, 1).astype(np.float32) / 255.0
    D = cv2.dilate(D, np.ones((5, 5), np.uint8))
    Df = D[::-1, ::-1]
    inter = fftconvolve(cv2.dilate(E, np.ones((3, 3), np.uint8)), Df, mode="full")
    inside = fftconvolve(np.ones_like(E), Df, mode="full")
    f1 = 2 * inter / (inside + float(E.sum()) + 1e-6)
    f1[inside < 0.85 * float(D.sum())] = 0  # the whole design was photographed: it must lie (almost) inside the photo
    k = int(np.argmax(f1))
    cy, cx = divmod(k, f1.shape[1])
    return float(f1.flat[k]), cx - (w - 1), cy - (h - 1)


def main_cluster(runs, gap_mm: float = 12.0):
    """Runs of the largest connected group of stitching (e.g. the yoke), dropping scattered booti."""
    allp = np.vstack(runs)
    lo = allp.min(0)
    S = 0.5
    ext = allp.max(0) - lo
    m = raster_runs(runs, lambda p: (p - lo) * S + 2, int(ext[0] * S) + 5, int(ext[1] * S) + 5, 1)
    k = int(gap_mm * S) | 1
    lab_n, lab = cv2.connectedComponents(cv2.dilate(m, np.ones((k, k), np.uint8)))
    if lab_n <= 2:
        return runs
    counts = [(int(((lab == i) & (m > 0)).sum()), i) for i in range(1, lab_n)]
    big = max(counts)[1]
    keep = []
    for r in runs:
        c = np.round((r.mean(0) - lo) * S + 2).astype(int)
        if lab[min(max(c[1], 0), lab.shape[0] - 1), min(max(c[0], 0), lab.shape[1] - 1)] == big:
            keep.append(r)
    return keep or runs


def register(photo_small: np.ndarray, runs) -> dict:
    """Coarse-to-fine: all orientations x scales on a 300 px copy, then refine the scale at working size.
    Score = stitched pixels on embroidery (+1) minus stitched pixels on plain fabric (-1)."""
    runs = main_cluster(runs)
    allp = np.vstack(runs)
    lo, hi = allp.min(0), allp.max(0)
    ext = hi - lo
    H, W = photo_small.shape[:2]
    fc = 300.0 / max(H, W)
    coarse = cv2.resize(photo_small, (max(8, int(W * fc)), max(8, int(H * fc))), interpolation=cv2.INTER_AREA)
    sc = evidence(coarse)
    best = None
    for rot in (0, 180):
        for mir in (False, True):
            base = _base_fn(lo, hi, rot, mir)
            for s in np.exp(np.linspace(math.log(0.15), math.log(2.0), 60)):  # px per mm on the coarse copy
                val, dx, dy = _corr(sc, runs, base, ext, s)
                if best is None or val > best["val"]:
                    best = {"val": val, "rot": rot, "mir": mir, "s": float(s) / fc, "dx": dx / fc, "dy": dy / fc}
    sf = evidence(photo_small)
    base = _base_fn(lo, hi, best["rot"], best["mir"])
    s0 = best["s"]
    best["val"] = -1e18
    for s in s0 * np.exp(np.linspace(-0.06, 0.06, 9)):
        val, dx, dy = _corr(sf, runs, base, ext, s)
        if val > best["val"]:
            best.update({"val": val, "s": float(s), "dx": dx, "dy": dy})
    best["sy"] = best["s"]
    s0 = best["s"]
    for fx in np.exp(np.linspace(-0.1, 0.1, 9)):  # garments photographed on a hanger are foreshortened: refine sx, sy
        for fy in np.exp(np.linspace(-0.1, 0.1, 9)):
            val, dx, dy = _corr(sf, runs, base, ext, s0 * fx, s0 * fy)
            if val > best["val"]:
                best.update({"val": val, "s": float(s0 * fx), "sy": float(s0 * fy), "dx": dx, "dy": dy})
    b = best
    off = np.array([b["dx"], b["dy"]], float)
    sv = np.array([b["s"], b["sy"]])

    def xform(p):  # pro mm -> photo px at working size
        return base(p) * sv + 1 + off
    b["xform"] = xform
    return b


# ------------------------------------------------------------------------------------------- main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    photo_path, dst_path, out = args[0], args[1], args[2]
    os.makedirs(out, exist_ok=True)
    name = os.path.splitext(os.path.basename(photo_path))[0]
    data = open(photo_path, "rb").read()
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    f = WORK / max(photo.shape[:2])
    small = cv2.resize(photo, (int(photo.shape[1] * f), int(photo.shape[0] * f)), interpolation=cv2.INTER_AREA)
    Hs, Ws = small.shape[:2]

    pro_runs, pro_counts = read_dst(dst_path)
    t0 = time.time()
    reg = register(small, pro_runs)
    real_w = Ws / reg["s"]
    print(f"registration: rot {reg['rot']} mirror {reg['mir']} scale {reg['s']:.3f} px/mm -> photo is ~{real_w:.0f} mm wide ({time.time() - t0:.1f}s)", flush=True)

    width = float(opts.get("width", round(real_w)))
    t0 = time.time()
    r = run_pipeline(data, target_width_mm=width, fabric=opts.get("fabric"))
    t_pipe = time.time() - t0
    design = {"name": name, "objects": r["objects"], "reference": r["reference"], "machine": dict(DEFAULT_MACHINE, hoopWidth=2000, hoopHeight=2000, maxWidth=2000, maxHeight=2000)}
    chk = check_design(design)
    ours, our_counts = our_runs(design)

    # coverage masks at working size
    ref = r["reference"]
    mm_px = float(ref["widthMm"]) / Ws  # our design: centred on the photo
    th = max(1, int(round(0.45 * reg["s"])))
    pro_m = raster_runs(pro_runs, reg["xform"], Ws, Hs, th)
    _, our_m = render_design(design, Ws, Hs, mm_px, (0, 0, 0))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(1.2 * reg["s"]) | 1),) * 2)
    pro_a = cv2.morphologyEx(pro_m, cv2.MORPH_CLOSE, k) > 0
    our_a = cv2.morphologyEx(our_m, cv2.MORPH_CLOSE, k) > 0
    tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(2.5 * reg["s"]) * 2 + 1),) * 2)  # 2.5 mm tolerance (registration is a 4-parameter fit)
    pro_t = cv2.dilate(pro_a.astype(np.uint8), tol) > 0
    our_t = cv2.dilate(our_a.astype(np.uint8), tol) > 0
    covered = float((pro_a & our_t).sum() / max(pro_a.sum(), 1))
    extra = float((our_a & ~pro_t).sum() / max(our_a.sum(), 1))
    iou = float((pro_a & our_a).sum() / max((pro_a | our_a).sum(), 1))

    ov = (small * 0.35).astype(np.uint8)
    ov[pro_a & our_t] = (60, 200, 60)
    ov[pro_a & ~our_t] = (40, 40, 230)
    ov[our_a & ~pro_t] = (230, 120, 40)
    pro_img = np.full_like(small, 245)
    pro_img[pro_m > 0] = (90, 40, 40)
    our_img = np.full_like(small, 245)
    our_img[our_m > 0] = (40, 40, 90)
    for im, t in ((small, "photo"), (pro_img, "professional DST"), (our_img, "ours"), (ov, "green both | red pro only (we skip) | blue ours only")):
        cv2.putText(im, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, f"{name}_vs_pro.jpg"), cv2.hconcat([small, pro_img, our_img, ov]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # only the part of the pro file that is inside the photo is comparable
    inside = [q for q in pro_runs if ((lambda P: (P[:, 0] >= 0) & (P[:, 0] < Ws) & (P[:, 1] >= 0) & (P[:, 1] < Hs))(reg["xform"](q))).mean() > 0.5]
    area_pro = float(pro_a.sum()) / reg["s"] ** 2  # mm^2
    area_our = float(our_a.sum()) / reg["s"] ** 2
    res = {
        "photo": name, "registration": {k_: v for k_, v in reg.items() if k_ != "xform"}, "photoRealWidthMm": round(real_w, 1), "digitizedAtWidthMm": width,
        "pipelineSec": round(t_pipe, 1), "objects": len(r["objects"]),
        "coverage": {"proAreaWeCoverPct": round(100 * covered, 1), "ourAreaNotInProPct": round(100 * extra, 1), "IoU": round(100 * iou, 1),
                     "note": "areas compared with 2.5 mm tolerance (registration is approximate: a garment on a hanger is not flat); pro runs outside the photo are ignored"},
        "pro": {**pro_counts, "runsInPhoto": len(inside), "stitchedAreaMm2": round(area_pro), "mix": construction_mix(inside)},
        "ours": {**our_counts, "stitchedAreaMm2": round(area_our), "mix": construction_mix(ours),
                 "types": {t: sum(1 for o in r["objects"] if o["stitchType"] == t) for t in sorted({o["stitchType"] for o in r["objects"]})}},
    }
    json.dump(res, open(os.path.join(out, f"{name}_vs_pro.json"), "w"), indent=1)
    keep_ref = {k_: v for k_, v in ref.items() if k_ != "dataUrl"}
    json.dump({"name": name, "objects": r["objects"], "reference": keep_ref, "workSize": [Ws, Hs], "ourMmPerPx": mm_px},
              open(os.path.join(out, f"{name}_design.json"), "w"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
