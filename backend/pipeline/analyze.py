"""Image -> editable embroidery objects.

Every stage reports its method and its honest limitation. NOTHING here is a trained neural model:
it is classical computer vision (rule-based). `source` fields say "rule-based" or "demo".

Stages (mirrors the product spec):
 1 upload/decode  2 preprocess  3 background removal  4 segmentation  5 region detection
 6 object identification  7 colour extraction  8 vectorization  9 stitch-type selection
 10 stitch generation  11 sequence optimisation  12 quality check  (13 preview / 14 export are in the editor)
"""
from __future__ import annotations

import base64
import io
import math
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from engine.colors import delta_e, rgb_to_hex
from engine.compile import design_stats, get_stitches
from engine.optimize import optimize_order
from engine.quality import recommend_stitch, shape_metrics
from engine.stitches import build_geometry

MAX_SIDE = 900


def _data_url(img_bgr: np.ndarray, fmt=".jpg", q=88) -> str:
    ok, buf = cv2.imencode(fmt, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q] if fmt == ".jpg" else [])
    return "data:image/%s;base64,%s" % ("jpeg" if fmt == ".jpg" else "png", base64.b64encode(buf.tobytes()).decode())


def _lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


class Stages(list):
    def add(self, name, method, source, t0, detail="", limitation=""):
        self.append({"stage": name, "method": method, "source": source, "ms": int((time.time() - t0) * 1000),
                     "detail": detail, "limitation": limitation})


def decode_image(data: bytes):
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)
    alpha = None
    if im.mode in ("RGBA", "LA", "P") and ("A" in im.getbands() or im.mode == "P"):
        im = im.convert("RGBA")
        alpha = np.array(im.split()[-1])
    rgb = np.array(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha


# ------------------------------------------------------------------------------ background removal
def remove_background(bgr: np.ndarray, alpha: Optional[np.ndarray]):
    h, w = bgr.shape[:2]
    if alpha is not None and (alpha < 250).mean() > 0.02:
        mask = (alpha > 128).astype(np.uint8)
        return mask, "alpha channel", "Used the PNG transparency as the foreground mask."
    lab = _lab(bgr)
    b = max(int(min(h, w) * 0.04), 4)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    Z = border.astype(np.float32)
    K = 3
    _, labels, centers = cv2.kmeans(Z, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=K) / len(Z)
    bg_centers = centers[counts > 0.12]
    spread = np.sqrt(((border - np.median(border, axis=0)) ** 2).sum(1))
    dist = np.min(np.sqrt(((lab[:, :, None, :] - bg_centers[None, None, :, :]) ** 2).sum(-1)), axis=2)
    thr = float(np.clip(np.percentile(spread, 90) * 1.3, 10, 28))
    cand = (dist > thr).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    frac = cand.mean()
    if frac < 0.02 or frac > 0.97:
        return np.ones((h, w), np.uint8), "none (fallback)", \
            f"Background estimate unreliable (foreground fraction {frac:.0%}); whole image treated as design."
    # GrabCut refinement on a reduced copy
    s = 520.0 / max(h, w) if max(h, w) > 520 else 1.0
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    cs = cv2.resize(cand, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    gc = np.where(cs > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    er = cv2.erode(cs, np.ones((7, 7), np.uint8))
    gc[er > 0] = cv2.GC_FGD
    bb = max(int(min(small.shape[:2]) * 0.02), 2)
    gc[:bb], gc[-bb:], gc[:, :bb], gc[:, -bb:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        if 0.02 < m.mean() < 0.97:
            cand, how = m, "colour distance from border model + GrabCut"
        else:
            how = "colour distance from border model"
    except Exception:
        how = "colour distance from border model"
    # fill holes inside foreground; keep substantial components
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros_like(cand)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.002 * h * w:
            keep[lab_cc == i] = 1
    return keep, how, "Assumes a fairly uniform fabric background. Patterned/textured/similar-colour fabric will leak into the design."


# ------------------------------------------------------------------------------ segmentation
def segment_colors(bgr: np.ndarray, fg: np.ndarray, max_colors: int, merge_de: float):
    h, w = fg.shape
    lab = _lab(bgr)
    ys, xs = np.nonzero(fg)
    if len(ys) < 50:
        raise ValueError("No foreground design found in the image.")
    pix = lab[ys, xs]
    rng = np.random.RandomState(1)
    samp = pix[rng.choice(len(pix), min(len(pix), 60000), replace=False)].astype(np.float32)
    K = int(min(max_colors + 3, 14))
    _, _, centers = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.3), 3, cv2.KMEANS_PP_CENTERS)
    d = np.sqrt(((pix[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    assign = d.argmin(1)
    cnt = np.bincount(assign, minlength=K).astype(float)
    # merge close centres (weighted), then cap at max_colors by merging the closest pair
    cent = [c.copy() for c in centers]
    wts = list(cnt)
    alive = [i for i in range(K) if wts[i] > 0]
    parent = {i: i for i in alive}
    def merge_pair(i, j):
        tot = wts[i] + wts[j]
        cent[i] = (cent[i] * wts[i] + cent[j] * wts[j]) / tot
        wts[i] = tot
        parent[j] = i
        alive.remove(j)
    while True:
        best = None
        for a in range(len(alive)):
            for b in range(a + 1, len(alive)):
                dd = np.linalg.norm(cent[alive[a]] - cent[alive[b]])
                if best is None or dd < best[0]:
                    best = (dd, alive[a], alive[b])
        if best is None or len(alive) <= 1:
            break
        if best[0] < merge_de or len(alive) > max_colors:
            merge_pair(best[1], best[2])
        else:
            break
    # drop clusters with <0.4% of foreground
    total = sum(wts[i] for i in alive)
    for i in list(alive):
        if wts[i] / total < 0.004 and len(alive) > 1:
            j = min((k for k in alive if k != i), key=lambda k: np.linalg.norm(cent[k] - cent[i]))
            merge_pair(j, i)
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    roots = sorted(alive, key=lambda i: -wts[i])
    cmat = np.array([cent[i] for i in roots], np.float32)
    d2 = np.sqrt(((pix[:, None, :] - cmat[None, :, :]) ** 2).sum(-1))
    lab_img = np.full((h, w), 255, np.uint8)
    lab_img[ys, xs] = d2.argmin(1).astype(np.uint8)
    # mode filter to remove speckle: majority vote in 5x5 window
    votes = np.stack([cv2.blur((lab_img == k).astype(np.float32), (5, 5)) for k in range(len(roots))])
    smooth = votes.argmax(0).astype(np.uint8)
    smooth[fg == 0] = 255
    return smooth, cmat


def split_lobes(mask: np.ndarray, min_area_px: float):
    """Split a region into lobes (touching petals etc.) with a distance-transform watershed.
    Returns list of masks, or None if the region should stay whole."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
    if solidity > 0.8:  # convex-ish shapes (incl. rings around a centre) stay whole
        return None
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dts = cv2.GaussianBlur(dt, (0, 0), 2)
    md = int(max(6, math.sqrt(area) * 0.10))
    peaks = peak_local_max(dts, min_distance=md, threshold_abs=float(dts.max()) * 0.35, labels=mask.astype(int))
    if len(peaks) < 2 or len(peaks) > 14:
        return None
    markers = np.zeros(mask.shape, np.int32)
    for i, (y, x) in enumerate(peaks):
        markers[y, x] = i + 1
    lab = watershed(-dts, markers, mask=mask.astype(bool))
    parts = [(lab == i + 1).astype(np.uint8) for i in range(len(peaks))]
    parts = [p for p in parts if p.sum() >= min_area_px]
    return parts if len(parts) >= 2 else None


def lab_to_hex(l):
    arr = np.array([[[ (l[0]) * 255 / 100, l[1] + 128, l[2] + 128 ]]], np.float32)
    bgr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)[0, 0]
    return rgb_to_hex((bgr[2], bgr[1], bgr[0]))


# ------------------------------------------------------------------------------ helpers
def chaikin(pts: np.ndarray, iters=1):
    for _ in range(iters):
        q = 0.75 * pts + 0.25 * np.roll(pts, -1, axis=0)
        r = 0.25 * pts + 0.75 * np.roll(pts, -1, axis=0)
        pts = np.empty((len(pts) * 2, 2))
        pts[0::2], pts[1::2] = q, r
    return pts


def contour_to_pts(cnt, eps_frac=0.004):
    peri = cv2.arcLength(cnt, True)
    ap = cv2.approxPolyDP(cnt, max(0.7, peri * eps_frac), True).reshape(-1, 2).astype(float)
    return ap


def texture_orientation(gray: np.ndarray, mask: np.ndarray):
    """Dominant thread direction inside a region from the gradient structure tensor.
    Returns (angle_deg in our convention, coherence 0..1)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    m = mask > 0
    if m.sum() < 30:
        return 0.0, 0.0
    jxx, jyy, jxy = (gx[m] ** 2).sum(), (gy[m] ** 2).sum(), (gx[m] * gy[m]).sum()
    theta = 0.5 * math.atan2(2 * jxy, jxx - jyy)  # gradient orientation
    thread = theta + math.pi / 2  # threads run perpendicular to intensity gradient
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(jxx + jyy, 1e-9)
    ang = math.degrees(math.atan2(-math.sin(thread), math.cos(thread))) % 180
    return ang, float(coh)


def skeleton_path(mask: np.ndarray):
    from skimage.morphology import skeletonize
    sk = skeletonize(mask > 0)
    pts = set(map(tuple, np.argwhere(sk)))
    if len(pts) < 2:
        return None
    nbrs = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in pts]
    def bfs(start):
        from collections import deque
        prev, q, last = {start: None}, deque([start]), start
        while q:
            p = q.popleft()
            last = p
            for n in nbrs(p):
                if n not in prev:
                    prev[n] = p
                    q.append(n)
        return last, prev
    a, _ = bfs(next(iter(pts)))
    b, prev = bfs(a)
    path = []
    while b is not None:
        path.append(b)
        b = prev[b]
    return np.array([(x, y) for y, x in path], float)


GREEN_H = (30, 90)  # OpenCV hue range 0..179


def classify(feat: dict, mean_bgr, all_feats) -> (str, float, str):
    """Rule-based category guess. Returns (category, confidence 0..1, reason)."""
    hsv = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    green = GREEN_H[0] <= hsv[0] <= GREEN_H[1] and hsv[1] > 40
    el, sol, circ, rel = feat["elong"], feat["solidity"], feat["circ"], feat["areaFrac"]
    if feat["thinMm"] < 1.6 and el > 3:
        return ("stem" if green else "outline"), 0.6, f"thin ({feat['thinMm']:.1f} mm), long (elongation {el:.1f}): line-like"
    if green and el > 1.5:
        return "leaf", 0.7, f"green hue, elongation {el:.1f}: leaf-like"
    if green:
        return "leaf", 0.45, "green hue, compact shape"
    if circ > 0.78 and feat["insideBigger"]:
        return "flower-center", 0.65, f"compact/circular (circularity {circ:.2f}) and sits inside a larger region"
    if feat["motifCount"] >= 3 and el > 1.3:
        return "petal", 0.6, f"one of {feat['motifCount']} similar elongated shapes (repeating motif)"
    if el > 4 and feat["onBorder"]:
        return "border", 0.5, "very elongated and near image edge"
    if circ > 0.8 and rel < 0.02:
        return "dot", 0.5, "small round shape (butti-like dot)"
    if rel > 0.15:
        return "flower", 0.4, "large non-green region"
    return "shape", 0.3, "generic region (no specific rule matched)"


def run_pipeline(data: bytes, target_width_mm: float = 100.0, max_colors: int = 6, min_object_mm2: float = 3.0,
                 remove_bg: str = "auto", detail: float = 0.5, demo: bool = False, machine: Optional[dict] = None,
                 default_density: float = 0.4) -> dict:
    stages = Stages()
    src = "demo" if demo else "rule-based"
    t0 = time.time()
    bgr0, alpha = decode_image(data)
    H0, W0 = bgr0.shape[:2]
    stages.add("1. Image upload", "PIL decode + EXIF orientation", "rule-based", t0, f"{W0}x{H0}px" + (", has transparency" if alpha is not None else ""))

    t0 = time.time()
    s = MAX_SIDE / max(H0, W0) if max(H0, W0) > MAX_SIDE else 1.0
    bgr = cv2.resize(bgr0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr0
    if alpha is not None and s < 1:
        alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    pre = cv2.bilateralFilter(bgr, 7, 28, 7)
    pre = cv2.medianBlur(pre, 3)
    stages.add("2. Preprocessing", "resize <=900px, bilateral + median denoise", "rule-based", t0, f"working size {W}x{H}px")

    t0 = time.time()
    if remove_bg == "off":
        fg, how, lim = np.ones((H, W), np.uint8), "disabled by user", "Whole image is treated as design."
    else:
        fg, how, lim = remove_background(pre, alpha)
    stages.add("3. Background removal", how, "rule-based", t0, f"foreground {fg.mean():.0%} of image", lim)

    t0 = time.time()
    merge_de = 8 + 14 * (1 - detail)  # more detail -> keep closer colours separate
    labels, centers = segment_colors(pre, fg, max_colors=int(max_colors), merge_de=merge_de)
    hexes = [lab_to_hex(c) for c in centers]
    stages.add("4. Segmentation", f"k-means in CIELAB (k<= {max_colors}) + 5x5 mode filter", "rule-based", t0,
               f"{len(hexes)} colour clusters", "Colour-based only: no semantic understanding; shading and highlights can split one flower into several clusters.")

    mm_px = target_width_mm / W
    min_area_px = max(min_object_mm2 / (mm_px ** 2), 25)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    t0 = time.time()
    regions = []
    for k, hx in enumerate(hexes):
        m = (labels == k).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, cc, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < min_area_px:
                continue
            regions.append({"cluster": k, "mask": (cc == i).astype(np.uint8), "area": int(st[i, cv2.CC_STAT_AREA]), "bbox": st[i, :4]})
    # lobe separation: split big, non-convex regions (e.g. touching petals) with a distance-transform watershed
    split_count = 0
    expanded = []
    for r in regions:
        parts = split_lobes(r["mask"], min_area_px) if r["area"] > 0.02 * H * W else None
        if parts:
            split_count += 1
            for pm in parts:
                ys_, xs_ = np.nonzero(pm)
                expanded.append({"cluster": r["cluster"], "mask": pm, "area": int(pm.sum()),
                                 "bbox": np.array([xs_.min(), ys_.min(), xs_.max() - xs_.min() + 1, ys_.max() - ys_.min() + 1]), "split": True})
        else:
            expanded.append(r)
    regions = expanded
    regions.sort(key=lambda r: -r["area"])
    cap = 70
    dropped = max(len(regions) - cap, 0)
    regions = regions[:cap]
    stages.add("5. Region detection", "connected components per colour cluster", "rule-based", t0, f"{len(regions)} regions kept" + (f" ({dropped} smallest dropped)" if dropped else "") + (f"; {split_count} large region(s) split into lobes" if split_count else ""),
               f"Regions smaller than {min_object_mm2} mm² are ignored.")

    t0 = time.time()
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    feats = []
    for r in regions:
        m = r["mask"]
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        solidity = area / max(cv2.contourArea(hull), 1)
        peri = cv2.arcLength(cnt, True)
        circ = 4 * math.pi * area / max(peri ** 2, 1)
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
        long_s, short_s = max(rw, rh), max(min(rw, rh), 1)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        x, y, bw, bh = r["bbox"]
        feats.append({"cnt": cnt, "area": area, "solidity": float(solidity), "circ": float(circ), "elong": float(long_s / short_s),
                      "thinMm": float(2 * dt.max() * mm_px), "maxWidthMm": float(2 * dt.max() * mm_px), "areaFrac": area / (H * W),
                      "onBorder": bool(x <= 3 or y <= 3 or x + bw >= W - 3 or y + bh >= H - 3), "hu": cv2.HuMoments(cv2.moments(cnt)).ravel(),
                      "texture": float(np.abs(lap[m > 0]).mean()), "insideBigger": False, "motifCount": 1, "motifId": None})
    # containment + repeated motifs
    for i, fi in enumerate(feats):
        x, y, bw, bh = regions[i]["bbox"]
        cx, cy = x + bw / 2, y + bh / 2
        for j, fj in enumerate(feats):
            if j != i and fj["area"] > fi["area"] * 1.8 and cv2.pointPolygonTest(fj["cnt"], (float(cx), float(cy)), False) >= 0:
                fi["insideBigger"] = True
                break
    gid = 0
    for i, fi in enumerate(feats):
        if fi["motifId"] is not None or fi["areaFrac"] < 0.0015:
            continue
        group = [i]
        for j in range(i + 1, len(feats)):
            fj = feats[j]
            if fj["motifId"] is None and regions[j]["cluster"] == regions[i]["cluster"] and 0.6 < fj["area"] / fi["area"] < 1.6 \
                    and cv2.matchShapes(fi["cnt"], fj["cnt"], cv2.CONTOURS_MATCH_I1, 0) < 0.15:
                group.append(j)
        if len(group) >= 2:
            gid += 1
            for j in group:
                feats[j]["motifId"], feats[j]["motifCount"] = gid, len(group)
    tex = np.array([f["texture"] for f in feats]) if feats else np.array([0])
    tmed = float(np.median(tex))
    objects: List[dict] = []
    counters: Dict[str, int] = {}
    for i, (r, f) in enumerate(zip(regions, feats)):
        mean_bgr = [int(v) for v in cv2.mean(bgr, mask=r["mask"])[:3]]
        cat, conf, why = classify(f, mean_bgr, feats)
        counters[cat] = counters.get(cat, 0) + 1
        f.update({"cat": cat, "conf": conf, "why": why, "meanBgr": mean_bgr})
    stages.add("6. Object identification", "geometric/colour rules (elongation, circularity, hue, containment, Hu-moment repeat matching)", "rule-based", t0,
               ", ".join(f"{v} {k}" for k, v in sorted(counters.items())) + (f"; {gid} repeated-motif group(s)" if gid else ""),
               "Heuristics, not a trained recognizer: labels are guesses (confidence shown per object) and should be reviewed.")

    t0 = time.time()
    objects = []
    stitch_reasons = 0
    for i, (r, f) in enumerate(zip(regions, feats)):
        cluster_hex = hexes[r["cluster"]]
        cnts, hier = cv2.findContours(r["mask"], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        hier = hier[0]
        outer_idx = max([k for k in range(len(cnts)) if hier[k][3] == -1], key=lambda k: cv2.contourArea(cnts[k]))
        eps = 0.0025 + 0.004 * (1 - detail)
        def to_mm(p):
            return [[round((x - W / 2) * mm_px, 3), round((y - H / 2) * mm_px, 3)] for x, y in p]
        outer = contour_to_pts(cnts[outer_idx], eps)
        if len(outer) < 3:
            continue
        outer_s = chaikin(outer, 1) if f["circ"] > 0.35 or f["solidity"] > 0.8 else outer
        holes = []
        for k in range(len(cnts)):
            if hier[k][3] == outer_idx and cv2.contourArea(cnts[k]) > min_area_px * 1.5:
                hp = contour_to_pts(cnts[k], eps)
                if len(hp) >= 3:
                    holes.append(to_mm(chaikin(hp, 1)))
        obj = {
            "id": f"o{i + 1}", "name": f"{f['cat'].replace('-', ' ').title()} {counters_idx(objects, f['cat'])}", "category": f["cat"],
            "points": to_mm(outer_s), "closed": True, "holes": holes, "color": cluster_hex, "visible": True, "locked": False,
            "stitchType": "tatami", "angle": 45.0, "density": default_density, "underlay": "none", "stitchLength": 3.5, "strokeWidth": 2.0, "pullComp": 0.2,
            "sequence": 0,
            "meta": {"source": src, "confidence": round(f["conf"], 2), "reason": f["why"], "motifGroup": f["motifId"],
                     "texture": "dense" if f["texture"] > tmed * 1.25 else ("light" if f["texture"] < tmed * 0.75 else "medium"),
                     "meanColorBgr": f["meanBgr"]},
        }
        # --- stitch-type selection (rule-based) + direction from image texture
        ang_tex, coh = texture_orientation(gray, r["mask"])
        m = shape_metrics(obj)
        if f["thinMm"] < 1.3 and f["elong"] > 3:
            sk = skeleton_path(r["mask"])
            if sk is not None and len(sk) > 3:
                sk = cv2.approxPolyDP(sk.astype(np.float32).reshape(-1, 1, 2), 1.2, False).reshape(-1, 2)
                obj.update({"points": to_mm(sk), "closed": False, "holes": [], "stitchType": "running", "strokeWidth": 1.0})
                obj["meta"]["stitchReason"] = "thin line: centre-line (skeleton) running stitch"
        if obj["closed"]:
            rec = recommend_stitch(obj)
            obj["stitchType"] = rec["stitchType"]
            obj.update({k: v for k, v in rec["params"].items()})
            obj["meta"]["stitchReason"] = rec["reason"]
            if obj["stitchType"] == "tatami":
                if coh > 0.35 and f["texture"] > 0:
                    obj["angle"] = round(ang_tex, 1)
                    obj["meta"]["angleSource"] = f"image thread direction (coherence {coh:.2f})"
                else:
                    obj["meta"]["angleSource"] = "shape orientation (image texture not coherent)"
            else:
                obj["meta"]["angleSource"] = "perpendicular to the shape's long axis"
        if obj["points"] and len(obj["points"]) >= 2:
            objects.append(obj)
    # size filter in mm and numbering
    out = []
    for o in objects:
        if o["closed"]:
            g = build_geometry(o)
            if g is None or g.area < min_object_mm2 * 0.5:
                continue
        out.append(o)
    objects = out
    for n, o in enumerate(objects):
        o["id"] = f"o{n + 1}"
    stages.add("7. Colour extraction", "cluster centres (CIELAB) -> hex thread colours", "rule-based", t0, ", ".join(hexes),
               "Screen colours of a photo; real thread matching needs a thread chart.")
    stages.add("8. Vectorization", "OpenCV contours + Douglas-Peucker + Chaikin smoothing; holes kept", "rule-based", t0, f"{len(objects)} vector objects (mm)")
    stages.add("9. Stitch-type selection", "width/elongation rules: <1.2 mm running, <=6.5 mm elongated satin, else tatami; angle from thread-texture tensor when coherent",
               "rule-based", t0, ", ".join(f"{k}: {sum(1 for o in objects if o['stitchType'] == k)}" for k in ("satin", "tatami", "running") if any(o['stitchType'] == k for o in objects)))

    t0 = time.time()
    design = {"objects": objects, "machine": machine or {}}
    # fix hole/neighbour stacking: bigger regions first (background), small details last
    ids_by_area = sorted(objects, key=lambda o: -(build_geometry(o).area if build_geometry(o) is not None else 0))
    for n, o in enumerate(ids_by_area):
        o["sequence"] = n
    total = sum(get_stitches(o)["count"] for o in objects)
    stages.add("10. Stitch generation", "built-in generators (scanline tatami, perpendicular satin, running)", "rule-based", t0, f"{total:,} stitches", "Basic algorithmic stitches; no pull compensation modelling or travel-under routing of a pro engine.")
    t0 = time.time()
    order = optimize_order(objects)
    for n, oid in enumerate(order):
        next(o for o in objects if o["id"] == oid)["sequence"] = n
    stages.add("11. Sequence optimisation", "overlap-aware greedy: same colour first, nearest next start", "rule-based", t0, "colour changes and jumps minimised")
    t0 = time.time()
    stats = design_stats(design)
    stages.add("12. Quality check", "rule-based checks (see warnings panel)", "rule-based", t0, f"{stats['stitches']:,} stitches, {stats['colorChanges']} colour changes")

    seg_vis = np.full((H, W, 3), 245, np.uint8)
    for k, hx in enumerate(hexes):
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        seg_vis[labels == k] = (rgb[2], rgb[1], rgb[0])
    ref = cv2.resize(bgr0, (W, H), interpolation=cv2.INTER_AREA)
    return {
        "source": src,
        "objects": objects,
        "reference": {"dataUrl": _data_url(ref), "widthPx": W, "heightPx": H, "widthMm": round(target_width_mm, 2), "heightMm": round(target_width_mm * H / W, 2)},
        "analysis": {
            "stages": list(stages),
            "palette": hexes,
            "regionCount": len(objects),
            "segmentationPreview": _data_url(seg_vis),
            "foregroundMask": _data_url((fg * 255).astype(np.uint8), ".png"),
            "summary": f"{'Demo image (synthetic) analysed with the real pipeline. ' if demo else ''}Rule-based computer vision; no trained AI model was used. {len(objects)} objects, {len(hexes)} colours.",
            "stageSources": {"ai": 0, "ruleBased": len(stages), "demo": 1 if demo else 0},
        },
    }


def counters_idx(objects, cat):
    return sum(1 for o in objects if o["category"] == cat) + 1


def split_object(obj: dict, min_area_mm2: float = 1.5):
    """Separate a closed object into lobes (e.g. fused petals). Works on the object's polygon, not on pixels of the photo."""
    pts = np.array(obj["points"], float)
    if len(pts) < 3:
        return None
    mn, mx = pts.min(0), pts.max(0)
    span = float(max(mx - mn))
    scale = 420.0 / max(span, 1e-6)  # px per mm
    size = (int((mx[1] - mn[1]) * scale) + 20, int((mx[0] - mn[0]) * scale) + 20)
    def px(p):
        return np.round((np.array(p) - mn) * scale + 10).astype(np.int32)
    mask = np.zeros(size, np.uint8)
    cv2.fillPoly(mask, [px(pts)], 1)
    for h in obj.get("holes") or []:
        cv2.fillPoly(mask, [px(h)], 0)
    parts = split_lobes(mask, min_area_mm2 * scale * scale)
    if not parts:
        return None
    out = []
    for pm in parts:
        cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        ap = chaikin(contour_to_pts(c, 0.006), 1)
        out.append([[round(float((x - 10) / scale + mn[0]), 3), round(float((y - 10) / scale + mn[1]), 3)] for x, y in ap])
    return out
