"""Click-to-object: the digitizer clicks an element on the reference photo, SAM returns its outline, and the outline
becomes a stitch object (colour from the photo, stitch type and angle from the same rules as auto-digitizing).

SAM sees the part of the photo that is visible in the editor (zoom in for small elements: more pixels per element).
Each new view costs one encoder run (~1 s on a laptop CPU); further clicks in the same view take ~0.1 s.
Everything runs locally (backend/models); nothing is sent anywhere.
"""
from __future__ import annotations

import base64
import hashlib
import math
import threading
import time
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import sam
from .analyze import chaikin, decode_image

_LOCK = threading.Lock()
_IMAGES: "OrderedDict[str, np.ndarray]" = OrderedDict()  # key -> BGR image exactly as the reference (crop applied)
_CTX: "OrderedDict[tuple, sam.Context]" = OrderedDict()   # (key, window) -> encoded view
MAX_IMAGES, MAX_VIEWS = 3, 6
MIN_WINDOW_PX = 256   # smaller views are enlarged around the click (SAM needs some context)
QUANT_PX = 16         # views are snapped to this grid so small pans reuse the encoding


class NeedImage(Exception):
    """The server does not have the photo (restarted, or never sent): the client re-sends it."""


def _remember(cache: OrderedDict, key, value, limit: int):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def apply_crop(bgr: np.ndarray, crop: Optional[Sequence[float]]) -> np.ndarray:
    """Same crop as run_pipeline (fractions of the decoded photo), so the image lines up with the reference."""
    if not crop or len(crop) != 4:
        return bgr
    H0, W0 = bgr.shape[:2]
    x0, y0, x1, y1 = [float(c) for c in crop]
    X0, X1 = sorted((int(np.clip(x0, 0, 1) * W0), int(np.clip(x1, 0, 1) * W0)))
    Y0, Y1 = sorted((int(np.clip(y0, 0, 1) * H0), int(np.clip(y1, 0, 1) * H0)))
    if X1 - X0 > 16 and Y1 - Y0 > 16:
        return bgr[Y0:Y1, X0:X1].copy()
    return bgr


def put_image(bgr: np.ndarray) -> str:
    key = hashlib.sha1(np.ascontiguousarray(bgr[::7, ::7]).tobytes() + str(bgr.shape).encode()).hexdigest()[:16]
    with _LOCK:
        _remember(_IMAGES, key, bgr, MAX_IMAGES)
    return key


def image_from_original(path: str, crop) -> np.ndarray:
    with open(path, "rb") as fh:
        bgr, _ = decode_image(fh.read())
    return apply_crop(bgr, crop)


def image_from_data_url(url: str) -> np.ndarray:
    b64 = url.split(",", 1)[1] if url.startswith("data:") else url
    bgr, _ = decode_image(base64.b64decode(b64))
    return bgr


def get_image(key: Optional[str]) -> np.ndarray:
    with _LOCK:
        if key and key in _IMAGES:
            _IMAGES.move_to_end(key)
            return _IMAGES[key]
    raise NeedImage()


def _window(W: int, H: int, px_mm: float, wmm: float, hmm: float, view, cx: float, cy: float) -> Tuple[int, int, int, int]:
    """Visible part of the photo in pixels (x0, y0, x1, y1), at least MIN_WINDOW_PX, snapped to a grid."""
    if view and len(view) == 4:
        vx0, vy0, vx1, vy1 = [float(v) for v in view]
        x0, x1 = sorted(((vx0 + wmm / 2) * px_mm, (vx1 + wmm / 2) * px_mm))
        y0, y1 = sorted(((vy0 + hmm / 2) * px_mm, (vy1 + hmm / 2) * px_mm))
    else:
        x0, y0, x1, y1 = 0.0, 0.0, float(W), float(H)
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
    side = MIN_WINDOW_PX
    if x1 - x0 < side:
        x0, x1 = cx - side / 2, cx + side / 2
    if y1 - y0 < side:
        y0, y1 = cy - side / 2, cy + side / 2
    q = QUANT_PX
    x0, y0 = int(math.floor(max(0.0, x0) / q) * q), int(math.floor(max(0.0, y0) / q) * q)
    x1, y1 = int(min(W, math.ceil(min(float(W), x1) / q) * q)), int(min(H, math.ceil(min(float(H), y1) / q) * q))
    return x0, y0, x1, y1


def _context(key: str, img: np.ndarray, win) -> Tuple["sam.Context", float]:
    ck = (key,) + tuple(win)
    with _LOCK:
        if ck in _CTX:
            _CTX.move_to_end(ck)
            return _CTX[ck], 0.0
    x0, y0, x1, y1 = win
    t0 = time.time()
    ctx = sam.Context(np.ascontiguousarray(img[y0:y1, x0:x1]), point_budget=10 ** 9, time_budget_s=10 ** 9)
    with _LOCK:
        _remember(_CTX, ck, ctx, MAX_VIEWS)
    return ctx, time.time() - t0


def _hex_to_lab(h: str) -> np.ndarray:
    h = h.lstrip("#")
    bgr = np.array([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]], np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def thread_colour(crop: np.ndarray, m: np.ndarray, px_mm: float, palette: Sequence[str]) -> Tuple[str, Optional[str]]:
    """Thread colour of an element: median of its lit interior (shadows between ribs/stitches excluded), snapped to a
    thread already used in the design when it is close (keeps the colour count down). Returns (hex, matched or None)."""
    r = max(1, int(round(0.3 * px_mm)))
    inner = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    if inner.sum() < 12:
        inner = m
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[inner.reshape(-1)].astype(np.float32)
    lab = lab * [100 / 255, 1, 1] - [0, 128, 128]
    if len(lab) >= 20:  # thread is the lit tone: drop the darkest 30% (gaps, shadows between stitches)
        lab = lab[lab[:, 0] >= np.percentile(lab[:, 0], 30)]
    c = np.median(lab, axis=0)
    best, bd = None, 1e9
    for h in palette or []:
        try:
            d = float(np.linalg.norm(_hex_to_lab(h) - c))
        except Exception:
            continue
        if d < bd:
            best, bd = h, d
    if best is not None and bd < 10.0:
        return best.lower(), best.lower()
    lab8 = np.clip((c + [0, 128, 128]) / [100 / 255, 1, 1], 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, rr = cv2.cvtColor(lab8, cv2.COLOR_LAB2BGR).reshape(3)
    return "#%02x%02x%02x" % (rr, g, b), None


def clean_mask(m: np.ndarray, seed: Tuple[float, float], px_mm: float) -> Optional[np.ndarray]:
    """One element: the connected piece at the click (or nearest to it), hairline spurs removed, pinholes filled."""
    m = m.astype(np.uint8)
    r = max(1, int(round(0.15 * px_mm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    sx, sy = int(round(seed[0])), int(round(seed[1]))
    h, w = m.shape
    pick = lab[min(max(sy, 0), h - 1), min(max(sx, 0), w - 1)]
    if pick == 0:
        ys, xs = np.nonzero(m)
        i = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
        pick = lab[ys[i], xs[i]]
    one = (lab == pick).astype(np.uint8)
    # fill holes smaller than 1 mm^2 (stitch texture, specular dots); real holes (a ring, a mirror) are kept
    inv = (1 - one).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    small = 1.0 * px_mm * px_mm
    for i in range(1, n2):
        x, y, ww, hh, a = st2[i]
        touches = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        if not touches and a < small:
            one[lab2 == i] = 1
    return one


def mask_to_rings(one: np.ndarray, px_mm: float, off_px: Tuple[int, int], wmm: float, hmm: float):
    """Outer contour + holes in design millimetres (origin at the photo centre, y down)."""
    cnts, hier = cv2.findContours(one, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, []
    hier = hier[0]
    oi = max((i for i in range(len(cnts)) if hier[i][3] < 0), key=lambda i: cv2.contourArea(cnts[i]))
    eps = max(0.7, 0.08 * px_mm)

    def to_mm(c):
        p = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        if len(p) < 3:
            return None
        p = chaikin(p, 1)
        x = (p[:, 0] + off_px[0]) / px_mm - wmm / 2
        y = (p[:, 1] + off_px[1]) / px_mm - hmm / 2
        return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(x, y)]

    outer = to_mm(cnts[oi])
    holes = []
    for j in range(len(cnts)):
        if hier[j][3] == oi and cv2.contourArea(cnts[j]) > 1.0 * px_mm * px_mm:
            hp = to_mm(cnts[j])
            if hp:
                holes.append(hp)
    return outer, holes


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / u if u else 0.0


def click(img: np.ndarray, key: str, wmm: float, points: List[Sequence[float]], view=None, palette: Sequence[str] = (),
          fabric: Optional[str] = None) -> dict:
    """points: [[x_mm, y_mm, label], ...] (label 1 = part of the element, 0 = not). Returns up to 4 candidate objects
    ordered small -> large (part / element / whole motif) and the index SAM rates best."""
    from engine.autoparams import choose_body, fabric_profile
    from engine.quality import shape_metrics
    from engine.stitches import build_geometry
    from .digitize import _tex_orient

    H, W = img.shape[:2]
    px_mm = W / float(wmm)
    hmm = H / px_mm
    pts = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 1) for p in points]
    pos = [p for p in pts if p[2] == 1]
    if not pos:
        raise ValueError("Click inside the element (at least one positive point)")
    pp = [((x + wmm / 2) * px_mm, (y + hmm / 2) * px_mm, l) for x, y, l in pts]
    sx, sy = pp[pts.index(pos[0])][:2]
    if not (0 <= sx < W and 0 <= sy < H):
        raise ValueError("Click on the photo (the point is outside the reference image)")
    win = _window(W, H, px_mm, wmm, hmm, view, sx, sy)
    ctx, t_enc = _context(key, img, win)
    x0, y0, x1, y1 = win
    t0 = time.time()
    raw = ctx.predict([(x - x0, y - y0) for x, y, _ in pp], [l for _, _, l in pp])
    t_dec = time.time() - t0
    # one point: the three multi-mask outputs are the useful levels; several points: the single-mask output first
    order = [0, 1, 2, 3] if len(pp) > 1 else [1, 2, 3]
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    fab = fabric_profile(fabric)
    kept, out = [], []
    for i in order:
        m, score = raw[i]
        one = clean_mask(m, (sx - x0, sy - y0), px_mm)
        if one is None or one.sum() < 0.5 * px_mm * px_mm:
            continue
        b = one > 0
        if any(_iou(b, k) > 0.92 for k in kept):
            continue
        kept.append(b)
        outer, holes = mask_to_rings(one, px_mm, (x0, y0), wmm, hmm)
        if not outer:
            continue
        colour, matched = thread_colour(crop, b, px_mm, palette)
        ang, coh = _tex_orient(gray, one)
        edge = bool(b[0, :].any() or b[-1, :].any() or b[:, 0].any() or b[:, -1].any()) and (x0 > 0 or y0 > 0 or x1 < W or y1 < H)
        o = {"id": "", "name": "", "category": "shape", "points": outer, "closed": True, "holes": holes, "color": colour,
             "visible": True, "locked": False, "stitchType": "tatami", "angle": 45.0, "density": 0.4, "underlay": "none",
             "stitchLength": 3.0, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
             "meta": {"source": "ai-click", "kind": "body", "textureAngle": round(float(ang), 1), "textureCoherence": round(float(coh), 2),
                      "threadMatched": matched is not None, "samScore": round(score, 3), "cutByView": edge}}
        if build_geometry(o) is None:
            continue
        m_ = shape_metrics(o)
        if m_ is None:
            continue
        choose_body(o, m_, fab, ang, coh)
        out.append({"object": o, "areaMm2": round(float(m_["area"]), 2), "score": round(score, 3), "cutByView": edge, "output": i})
    out.sort(key=lambda c: c["areaMm2"])
    best = max(range(len(out)), key=lambda i: out[i]["score"]) if out else -1
    if len(pp) > 1:  # several points: SAM's single-mask answer is the one that respects all of them
        best = next((i for i, c in enumerate(out) if c["output"] == 0), best)
    return {"key": key, "candidates": out, "best": best, "window": [x0, y0, x1, y1], "pxPerMm": round(px_mm, 2),
            "encodeMs": round(t_enc * 1000), "decodeMs": round(t_dec * 1000)}
