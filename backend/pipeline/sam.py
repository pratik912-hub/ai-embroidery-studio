"""Segment Anything (MobileSAM, ONNX Runtime, CPU) - finds the separate ELEMENTS of a design (each petal, leaf, motif part).

Colour segmentation alone cannot tell where one petal ends and the next begins when both are the same thread; SAM looks at
edges, shading and shape and returns one mask per visible element. The pipeline uses these masks only as hints (to split
fused same-colour regions), so a design still digitizes without SAM.

Models: MobileSAM (Apache-2.0 code, MIT ONNX export by Acly on Hugging Face), ~44 MB, in backend/models/.
Download them with:  python backend/tools/get_sam.py
Runs fully offline once downloaded; nothing is sent anywhere.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ENCODER = os.path.join(MODEL_DIR, "mobile_sam_image_encoder.onnx")
DECODER = os.path.join(MODEL_DIR, "sam_mask_decoder_multi.onnx")
URLS = {  # https://huggingface.co/Acly/MobileSAM (MIT)
    ENCODER: "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx",
    DECODER: "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx",
}
SHA256 = {
    ENCODER: "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
    DECODER: "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe",
}
SIDE = 1024  # SAM input size (long side)

_lock = threading.Lock()
_sessions = None


def available() -> bool:
    if not (os.path.exists(ENCODER) and os.path.exists(DECODER)):
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def _load():
    global _sessions
    with _lock:
        if _sessions is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            prov = ["CPUExecutionProvider"]
            _sessions = (ort.InferenceSession(ENCODER, so, providers=prov), ort.InferenceSession(DECODER, so, providers=prov))
    return _sessions


def _stability(logits: np.ndarray, offset: float = 1.0) -> float:
    inter = float((logits > offset).sum())
    union = float((logits > -offset).sum())
    return inter / union if union else 0.0


def segment(bgr: np.ndarray, region: Optional[np.ndarray] = None, spacing_px: float = 14.0, max_points: int = 900,
            min_area_frac: float = 2e-4, pred_iou: float = 0.80, stability: float = 0.88, nms_iou: float = 0.7,
            time_budget_s: float = 40.0) -> Dict:
    """Automatic mask generation, restricted to `region` (bool, image size: e.g. the embroidery mask).

    A grid of single-point prompts (every `spacing_px` pixels of the 1024-px SAM image) is laid over the region; each
    prompt returns up to 3 nested masks (whole / part / sub-part). Masks with a high predicted quality and a stable
    threshold are kept, near-duplicates removed (mask IoU > nms_iou, best score wins).
    Returns {"masks": [bool HxW], "scores": [...], "points": n, "seconds": t}."""
    t0 = time.time()
    enc, dec = _load()
    H, W = bgr.shape[:2]
    s = SIDE / max(H, W)
    h1, w1 = int(round(H * s)), int(round(W * s))
    rgb = cv2.cvtColor(cv2.resize(bgr, (w1, h1), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    emb = enc.run(None, {"input_image": rgb})[0]
    # prompt grid inside the region (in SAM-image coordinates)
    reg = np.ones((h1, w1), bool) if region is None else cv2.resize(region.astype(np.uint8), (w1, h1), interpolation=cv2.INTER_NEAREST) > 0
    sp = float(spacing_px)
    while True:
        ys = np.arange(sp / 2, h1, sp)
        xs = np.arange(sp / 2, w1, sp)
        P = np.array([(x, y) for y in ys for x in xs if reg[int(y), int(x)]], np.float32)
        if len(P) <= max_points:
            break
        sp *= 1.15
    low_h, low_w = h1, w1  # masks are produced at the SAM-image size, upscaled afterwards
    min_area = min_area_frac * h1 * w1
    cands: List = []
    no_mask = np.zeros((1, 1, 256, 256), np.float32)
    for i, (x, y) in enumerate(P):
        if time.time() - t0 > time_budget_s:
            break
        out = dec.run(None, {
            "image_embeddings": emb,
            "point_coords": np.array([[[x, y], [0.0, 0.0]]], np.float32),
            "point_labels": np.array([[1.0, -1.0]], np.float32),
            "mask_input": no_mask, "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([low_h, low_w], np.float32)})
        masks, ious = out[0][0], out[1][0]
        for m_logit, q in zip(masks[1:], ious[1:]):  # index 0 is the ambiguous single-point output
            if q < pred_iou:
                continue
            st = _stability(m_logit)
            if st < stability:
                continue
            m = m_logit > 0
            a = int(m.sum())
            if a < min_area or a > 0.5 * h1 * w1:
                continue
            cands.append((float(q) * st, m, a))
    # non-maximum suppression on mask IoU (compare on a coarse grid first for speed)
    cands.sort(key=lambda c: -c[0])
    kept: List = []
    small = [cv2.resize(c[1].astype(np.uint8), (128, int(128 * h1 / w1) or 1), interpolation=cv2.INTER_AREA) > 0 for c in cands]
    ks: List[int] = []
    for i, c in enumerate(cands):
        dup = False
        for j in ks:
            inter = np.logical_and(small[i], small[j]).sum()
            if inter == 0:
                continue
            union = np.logical_or(small[i], small[j]).sum()
            if inter / max(union, 1) > nms_iou:
                dup = True
                break
        if not dup:
            ks.append(i)
            kept.append(c)
    full = [cv2.resize(c[1].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for c in kept]
    return {"masks": full, "scores": [c[0] for c in kept], "points": int(len(P)), "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------- prompt-driven use inside the pipeline
class Context:
    """Image embedding computed once per photo; masks are then requested for chosen points (~65 ms each on a laptop CPU)."""

    def __init__(self, bgr: np.ndarray, point_budget: int = 220, time_budget_s: float = 20.0):
        self.enc, self.dec = _load()
        self.H, self.W = bgr.shape[:2]
        self.s = SIDE / max(self.H, self.W)
        self.h1, self.w1 = int(round(self.H * self.s)), int(round(self.W * self.s))
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.w1, self.h1), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
        t0 = time.time()
        self.emb = self.enc.run(None, {"input_image": rgb})[0]
        self.t_encode = time.time() - t0
        self.points_left = int(point_budget)
        self.deadline = time.time() + time_budget_s
        self.calls = 0

    def masks_at(self, x: float, y: float) -> List:
        """Up to 3 nested masks (bool, SAM-image size h1 x w1) with their quality for one positive point in full-image
        pixel coordinates. [] when the point/time budget is used up."""
        if self.points_left <= 0 or time.time() > self.deadline:
            return []
        self.points_left -= 1
        self.calls += 1
        out = self.dec.run(None, {
            "image_embeddings": self.emb,
            "point_coords": np.array([[[x * self.s, y * self.s], [0.0, 0.0]]], np.float32),
            "point_labels": np.array([[1.0, -1.0]], np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), np.float32), "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([self.h1, self.w1], np.float32)})
        res = []
        for m_logit, q in zip(out[0][0][1:], out[1][0][1:]):
            res.append((m_logit > 0, float(q) * _stability(m_logit)))
        return res

    def predict(self, points, labels) -> List:
        """Masks for several prompt points (label 1 = belongs to the element, 0 = does not), at the FULL size of the
        context image (logits upsampled by the decoder, so edges are smooth). Returns [(bool mask H x W, score)] for the
        single-mask output (best when there are several points) and the three multi-mask outputs (part / sub / whole).
        No point budget: used interactively (click tool), one call per click."""
        pc = [[x * self.s, y * self.s] for x, y in points] + [[0.0, 0.0]]
        pl = [float(v) for v in labels] + [-1.0]
        out = self.dec.run(None, {
            "image_embeddings": self.emb,
            "point_coords": np.array([pc], np.float32), "point_labels": np.array([pl], np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), np.float32), "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array([self.H, self.W], np.float32)})
        return [(m_logit > 0, float(q) * _stability(m_logit)) for m_logit, q in zip(out[0][0], out[1][0])]

    def crop(self, m1: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        """SAM-size mask -> bool mask of the full-image box (x0, y0, w, h)."""
        sx0, sy0 = int(np.floor(x0 * self.s)), int(np.floor(y0 * self.s))
        sx1, sy1 = min(int(np.ceil((x0 + w) * self.s)) + 1, self.w1), min(int(np.ceil((y0 + h) * self.s)) + 1, self.h1)
        sub = m1[sy0:sy1, sx0:sx1].astype(np.uint8)
        if sub.size == 0:
            return np.zeros((h, w), bool)
        # map the full-image box onto the sub-crop with an affine resize
        M = np.array([[self.s, 0, -(sx0 - x0 * self.s)], [0, self.s, -(sy0 - y0 * self.s)]], np.float32)
        return cv2.warpAffine(sub, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0


def split_region(ctx: Context, m: np.ndarray, off, min_part_px: float, px_mm: float, max_points: int = 10) -> Optional[List[np.ndarray]]:
    """Split one same-colour fill region (local mask m at image offset off=(x0, y0)) into the separate elements SAM sees
    (petals of one colour touching each other, leaves fused along an edge...). Prompts are spread over the region
    (k-means of its pixels); SAM's part-sized masks become seeds, the rest of the region goes to the nearest seed.
    Returns the parts, or None when SAM does not see at least two clear elements."""
    from scipy import ndimage
    h, w = m.shape
    area = float(m.sum())
    ys, xs = np.nonzero(m)
    if len(ys) < 50:
        return None
    k = int(np.clip(area / (30.0 * px_mm * px_mm), 3, max_points))
    pts = np.stack([xs, ys], 1).astype(np.float32)
    sel = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 4000), replace=False)]
    _, _, cent = cv2.kmeans(sel, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    # centroids of a ring-shaped region fall in its hole: snap each to the nearest region pixel, then to the thickest
    # pixel close by (a prompt on an edge pixel is ambiguous)
    _, (ny, nx) = ndimage.distance_transform_edt(m == 0, return_indices=True)
    r = max(3, int(1.2 * px_mm))
    cands = []
    for cx, cy in cent:
        cy_, cx_ = int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))
        sy, sx = int(ny[cy_, cx_]), int(nx[cy_, cx_])
        y0_, x0_ = max(sy - r, 0), max(sx - r, 0)
        win = dt[y0_:sy + r + 1, x0_:sx + r + 1]
        iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
        px_, py_ = x0_ + ix, y0_ + iy
        if not m[py_, px_]:
            continue
        for m1, q in ctx.masks_at(off[0] + px_, off[1] + py_):
            if q < 0.5:
                continue
            mm = ctx.crop(m1, off[0], off[1], w, h)
            inter = mm & (m > 0)
            ai = float(inter.sum())
            am = float(mm.sum())
            if ai < min_part_px or am <= 0:
                continue
            frac_region, frac_inside = ai / area, ai / am
            if 0.06 <= frac_region <= 0.6 and frac_inside >= 0.35 and inter[py_, px_]:
                cands.append((ai, q, inter))
    if len(cands) < 2:
        return None
    # finest elements first (one petal before 'three petals'); among equal sizes the better mask
    cands.sort(key=lambda c: (round(c[0] / (0.03 * area)), -c[1]))
    seeds = np.zeros((h, w), np.int32)
    n = 0
    for _, _, inter in cands:
        free = inter & (seeds == 0)
        if free.sum() < 0.75 * inter.sum() or free.sum() < min_part_px:
            continue
        n += 1
        seeds[free] = n
    if n < 2 or (seeds > 0).sum() < 0.5 * area:
        return None
    # every remaining region pixel joins the nearest seed
    _, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    lab = np.where(m > 0, seeds[iy, ix], 0)
    parts = []
    for i in range(1, n + 1):
        p = lab == i
        if p.sum() < min_part_px:
            continue
        # a part may come out in pieces: it keeps its largest piece; the other pieces go to the part they touch most
        nc, cc, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), 4)
        if nc > 2:
            p = cc == (1 + int(np.argmax(st[1:, 4])))
        parts.append(p)
    if len(parts) < 2:
        return None
    rest = (m > 0) & ~np.any(parts, axis=0)
    if rest.any():
        nr, cr = cv2.connectedComponents(rest.astype(np.uint8), connectivity=4)
        k3 = np.ones((3, 3), np.uint8)
        for j in range(1, nr):
            piece = cr == j
            ring = cv2.dilate(piece.astype(np.uint8), k3) > 0
            best = max(range(len(parts)), key=lambda t: int((ring & parts[t]).sum()))
            parts[best] = parts[best] | piece
    return [p.astype(np.uint8) for p in parts]
