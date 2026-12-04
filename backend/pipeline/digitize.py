"""Image -> editable embroidery objects  (v2: detail-preserving pipeline).

Designed for real garment photos (kurti / blouse / dupatta embroidery photographed on the fabric):
  * the garment fabric itself is modelled as background (dominant + border colours, shading-tolerant);
  * textured thread areas are flattened with mean-shift so each stitched area gets ONE thread colour;
  * the design is split into three structural kinds, each digitized differently:
        - thin lines  (kantha outlines, stems, border rows)  -> centre-line paths -> running stitch
        - bodies      (petals, buds, leaves)                  -> one fill object per region, separated by the outlines
        - dots        (sequins / buttis)                      -> tiny satin dots
Everything is classical computer vision + rules. No trained neural network is used.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from engine.compile import design_stats, get_stitches
from engine.optimize import optimize_order
from engine.quality import shape_metrics
from engine.stitches import build_geometry

from .analyze import Stages, _data_url, _lab, chaikin, classify, contour_to_pts, decode_image, lab_to_hex, split_lobes, texture_orientation

MAX_SIDE = 1400
FABRIC_LAB: list = []  # Lab centres of the fabric colours found by fabric_background (last run)
MIN_SIDE = 1100  # small crops are upscaled so thin lines keep a few pixels of width
LW = np.array([0.6, 1.0, 1.0], np.float32)  # Lab weights: lightness matters less (thread sheen / fabric shading)


# ============================================================================ background
def fabric_background(bgr: np.ndarray, alpha: Optional[np.ndarray]):
    """Returns (fg_raw, fg_filled, method, limitation).
    fg_raw    = pixels that clearly differ from fabric (used for colour decisions)
    fg_filled = fg_raw with small gaps between stitches closed and small holes filled (used for shapes)."""
    H, W = bgr.shape[:2]
    if alpha is not None and (alpha < 250).mean() > 0.02:
        m = (alpha > 128).astype(np.uint8)
        return m, m, "alpha channel", "Used PNG transparency."
    lab = _lab(cv2.bilateralFilter(bgr, 5, 20, 5))
    f = 4
    small = cv2.resize(lab, (max(W // f, 8), max(H // f, 8)), interpolation=cv2.INTER_AREA)
    flat = (small.reshape(-1, 3) * LW).astype(np.float32)
    K = 8
    _, lbl, C = cv2.kmeans(flat, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    C = C / LW
    lbl = lbl.ravel()
    share = np.bincount(lbl, minlength=K) / len(lbl)
    sm = lbl.reshape(small.shape[:2])
    b = max(2, min(sm.shape) // 25)
    border = np.concatenate([sm[:b].ravel(), sm[-b:].ravel(), sm[:, :b].ravel(), sm[:, -b:].ravel()])
    bshare = np.bincount(border, minlength=K) / len(border)
    bg = [k for k in range(K) if bshare[k] > 0.12 or (share[k] > 0.25 and bshare[k] > 0.03)]
    if not bg:
        return np.ones((H, W), np.uint8), np.ones((H, W), np.uint8), "none", "No dominant fabric colour found; whole image used."
    dist = np.full((H, W), 1e9, np.float32)
    for k in bg:
        dist = np.minimum(dist, np.sqrt((((lab - C[k]) * LW) ** 2).sum(-1)))
    raw = (dist > 10).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(raw, 8)
    keep = np.isin(cc, np.nonzero(st[:, cv2.CC_STAT_AREA] >= 12)[0][1:]).astype(np.uint8) if n > 1 else raw * 0
    frac = keep.mean()
    if frac < 0.003 or frac > 0.95:
        o = np.ones((H, W), np.uint8)
        return o, o, "none (fallback)", f"Fabric model unreliable (foreground {frac:.0%}); whole image used."
    closed = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    holes = ndimage.binary_fill_holes(closed).astype(np.uint8) - closed
    n2, c2, s2, _ = cv2.connectedComponentsWithStats(holes, 4)
    small_holes = np.nonzero(s2[:, cv2.CC_STAT_AREA] <= 0.0003 * H * W)[0]
    closed[np.isin(c2, small_holes[small_holes > 0])] = 1
    # fabric folds / shadows differ in colour but have no stitch texture: remove smooth blobs that touch the fabric
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = cv2.blur(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.2), cv2.CV_32F)), (15, 15))
    T = float(np.percentile(tex[closed == 0], 90)) * 1.1 if (closed == 0).any() else 0
    smooth = ((closed > 0) & (tex < T)).astype(np.uint8)
    n3, c3, s3, _ = cv2.connectedComponentsWithStats(smooth, 8)
    removed = 0
    bgm = closed == 0
    for i in range(1, n3):
        x, y, w, h, a = s3[i]
        if a < 40:
            continue
        x0, y0, x1, y1 = max(x - 3, 0), max(y - 3, 0), min(x + w + 3, W), min(y + h + 3, H)
        comp = c3[y0:y1, x0:x1] == i
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~comp
        if ring.any() and bgm[y0:y1, x0:x1][ring].mean() > 0.3:
            closed[y0:y1, x0:x1][comp] = 0
            keep[y0:y1, x0:x1][comp] = 0
            removed += a
    # rule 2: a whole foreground component that is mostly smooth (fold with a crisp edge) is fabric too
    n4, c4, s4, _ = cv2.connectedComponentsWithStats(closed, 8)
    if n4 > 1:
        sm_cnt = np.bincount(c4[(tex < T) & (closed > 0)], minlength=n4)
        for i in range(1, n4):
            if s4[i, cv2.CC_STAT_AREA] >= 40 and sm_cnt[i] >= 0.6 * s4[i, cv2.CC_STAT_AREA]:
                x, y, w, h = s4[i, :4]
                comp = c4[y:y + h, x:x + w] == i
                mean_lab = lab[y:y + h, x:x + w][comp].mean(0)
                # only fabric-coloured blobs (folds/shadows are a shade of the fabric); flat artwork keeps its colours
                if min(float(np.linalg.norm((mean_lab - C[k]) * np.array([0.3, 1, 1]))) for k in bg) > 14:
                    continue
                closed[y:y + h, x:x + w][comp] = 0
                keep[y:y + h, x:x + w][comp] = 0
    cols = ", ".join(lab_to_hex(C[k]) for k in bg)
    FABRIC_LAB.clear()
    FABRIC_LAB.extend([C[k] for k in bg])
    return keep, closed, f"fabric colour model ({len(bg)} fabric/floor colours: {cols}), shading-tolerant Lab distance, gap closing", \
        "Thread colours very close to the fabric colour (e.g. olive thread on olive fabric) can be lost; busy printed fabric is not supported."


# ============================================================================ colours
def thread_colours(lab_ms: np.ndarray, fg_raw: np.ndarray, max_colors: int, merge_de: float):
    ys, xs = np.nonzero(fg_raw)
    pix = lab_ms[ys, xs]
    pix = pix[pix[:, 0] > 9]  # deep shadows between stitches are not a thread colour
    if len(pix) < 50:
        raise ValueError("No embroidery found in the image (try 'Keep whole image' or crop closer).")
    rng = np.random.RandomState(1)
    samp = (pix[rng.choice(len(pix), min(len(pix), 60000), replace=False)] * LW).astype(np.float32)
    K = int(min(max_colors + 6, 20))
    _, lbl, C = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=K).astype(float)
    cent, wts, alive = [c for c in C], list(w), [k for k in range(K) if w[k] > 0]
    while len(alive) > 1:
        best = None
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                d = float(np.linalg.norm(cent[alive[i]] - cent[alive[j]]))
                if best is None or d < best[0]:
                    best = (d, alive[i], alive[j])
        if best[0] < merge_de or len(alive) > max_colors:
            _, i, j = best
            tot = wts[i] + wts[j]
            cent[i] = (cent[i] * wts[i] + cent[j] * wts[j]) / tot
            wts[i] = tot
            alive.remove(j)
        else:
            break
    alive.sort(key=lambda k: -wts[k])
    return np.array([cent[k] / LW for k in alive], np.float32)


def assign_labels(lab: np.ndarray, mask: np.ndarray, centers: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    out = np.full((H, W), 255, np.uint8)
    ys, xs = np.nonzero(mask)
    p = lab[ys, xs] * LW
    best = np.zeros(len(p), np.uint8)
    bd = np.full(len(p), np.inf, np.float32)
    for k, c in enumerate(centers):
        d = (((p - c * LW)) ** 2).sum(1)
        m = d < bd
        bd[m] = d[m]
        best[m] = k
    out[ys, xs] = best
    return out


# ============================================================================ skeleton -> polylines
_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(mask: np.ndarray, min_len_px: float = 20, join_gap_px: float = 9) -> List[np.ndarray]:
    """Skeletonize a line mask and decompose it into smooth polylines (x, y). Paths continue straight
    through junctions; short gaps between collinear pieces (dashed running stitches) are bridged."""
    sk = skeletonize(mask > 0)
    ys, xs = np.nonzero(sk)
    if len(ys) < 2:
        return []
    pix = set(zip(ys.tolist(), xs.tolist()))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for p in pix:
        nb = [(p[0] + dy, p[1] + dx) for dy, dx in _N8 if (p[0] + dy, p[1] + dx) in pix]
        # drop diagonal links that are already connected through a 4-neighbour (removes staircase triangles)
        four = {q for q in nb if q[0] == p[0] or q[1] == p[1]}
        nb = [q for q in nb if q in four or not any((abs(q[0] - f[0]) + abs(q[1] - f[1])) == 1 for f in four)]
        adj[p] = nb
    used = set()

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    def free(p):
        return [q for q in adj[p] if ekey(p, q) not in used]

    paths = []
    starts = sorted(adj, key=lambda p: len(adj[p]) != 1)  # endpoints first
    for s in starts:
        while free(s):
            path = [s]
            cur = s
            while True:
                cand = free(cur)
                if not cand:
                    break
                if len(path) >= 2:
                    ref = path[-1]
                    back = path[max(0, len(path) - 5)]
                    d0 = (ref[0] - back[0], ref[1] - back[1])
                    cand.sort(key=lambda q: -((q[0] - ref[0]) * d0[0] + (q[1] - ref[1]) * d0[1]) / (math.hypot(*d0) * math.hypot(q[0] - ref[0], q[1] - ref[1]) + 1e-9))
                nxt = cand[0]
                used.add(ekey(cur, nxt))
                path.append(nxt)
                cur = nxt
            if len(path) >= 2:
                paths.append(np.array([(x, y) for y, x in path], float))
    # join collinear pieces across small gaps
    def length(p):
        return float(np.hypot(*np.diff(p, axis=0).T).sum())

    def direction(p, at_end):
        a, b = (p[-1], p[max(0, len(p) - 6)]) if at_end else (p[0], p[min(len(p) - 1, 5)])
        v = a - b
        return v / (np.linalg.norm(v) + 1e-9)

    # greedy endpoint pairing (each endpoint joined at most once), closest gaps first
    chains = {i: p for i, p in enumerate(paths)}
    ends = []  # (chain_id, at_end)
    for i, p in chains.items():
        if len(p) >= 2:
            ends += [(i, False), (i, True)]
    if ends:
        P = np.array([chains[i][-1] if e else chains[i][0] for i, e in ends])
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        cand = [(D[a, b], a, b) for a, b in zip(*np.nonzero(np.triu(D <= join_gap_px, 1)))]
        cand.sort()
        owner = {k: (i, e) for k, (i, e) in enumerate(ends)}  # endpoint index -> (chain, at_end) (updated on merge)
        alias = {i: i for i in chains}
        def find(i):
            while alias[i] != i:
                i = alias[i]
            return i
        used_end = set()
        for g, ea, eb in cand:
            if ea in used_end or eb in used_end:
                continue
            ca, fa = owner[ea]; cb, fb = owner[eb]
            ca, cb = find(ca), find(cb)
            if ca == cb:
                continue
            pa, pb = chains[ca], chains[cb]
            # endpoint must still be an end of the (possibly merged) chain
            qa = pa[-1] if fa else pa[0]
            qb = pb[-1] if fb else pb[0]
            if np.linalg.norm(qa - P[ea]) > 0.01 or np.linalg.norm(qb - P[eb]) > 0.01:
                continue
            da = direction(pa, fa)
            db = direction(pb, fb)
            gap = qb - qa
            gl = float(np.linalg.norm(gap))
            ok = (-da @ db) > 0.5 if gl < 2 else (da @ (gap / gl)) > 0.5 and (db @ (-gap / gl)) > 0.5
            if not ok:
                continue
            a_ = pa if fa else pa[::-1]
            b_ = pb if not fb else pb[::-1]
            chains[ca] = np.vstack([a_, b_])
            del chains[cb]
            alias[cb] = ca
            used_end.add(ea); used_end.add(eb)
            # remaining free endpoints of the merged chain now belong to ca
            for k, (ci, e) in list(owner.items()):
                if find(ci) == ca and k not in used_end:
                    owner[k] = (ca, bool(np.linalg.norm(chains[ca][-1] - P[k]) < 0.01))
        paths = list(chains.values())
    out = []
    for p in paths:
        if length(p) < min_len_px:
            continue
        ap = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 1.0, False).reshape(-1, 2).astype(float)
        if len(ap) >= 2:
            out.append(ap)
    return out


# ============================================================================ main
def _odd(v):
    v = int(round(v))
    return v if v % 2 else v + 1


def run_pipeline(data: bytes, target_width_mm: float = 150.0, max_colors: int = 10, min_object_mm2: float = 1.0,
                 remove_bg: str = "auto", detail: float = 0.6, demo: bool = False, machine: Optional[dict] = None,
                 default_density: float = 0.4, crop: Optional[List[float]] = None) -> dict:
    stages = Stages()
    src = "demo" if demo else "rule-based"

    t0 = time.time()
    bgr0, alpha = decode_image(data)
    H0, W0 = bgr0.shape[:2]
    note = ""
    if crop and len(crop) == 4:
        x0, y0, x1, y1 = [float(c) for c in crop]
        X0, X1 = sorted((int(np.clip(x0, 0, 1) * W0), int(np.clip(x1, 0, 1) * W0)))
        Y0, Y1 = sorted((int(np.clip(y0, 0, 1) * H0), int(np.clip(y1, 0, 1) * H0)))
        if X1 - X0 > 16 and Y1 - Y0 > 16:
            bgr0 = bgr0[Y0:Y1, X0:X1].copy()
            alpha = alpha[Y0:Y1, X0:X1].copy() if alpha is not None else None
            note = f", cropped to {X1 - X0}x{Y1 - Y0}px"
    stages.add("1. Image upload", "PIL decode + EXIF orientation", "rule-based", t0, f"{W0}x{H0}px{note}")

    t0 = time.time()
    s = MAX_SIDE / max(bgr0.shape[:2]) if max(bgr0.shape[:2]) > MAX_SIDE else (MIN_SIDE / max(bgr0.shape[:2]) if max(bgr0.shape[:2]) < MIN_SIDE else 1.0)
    bgr = cv2.resize(bgr0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else bgr0.copy()
    if alpha is not None and s != 1:
        alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    mm_px = target_width_mm / W
    ms = cv2.pyrMeanShiftFiltering(bgr, 7, 26, maxLevel=1)
    lab_ms = _lab(ms)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    stages.add("2. Preprocessing", "resize <=1400px + mean-shift texture flattening (stitch texture -> flat thread colour)", "rule-based", t0,
               f"working size {W}x{H}px, {mm_px:.3f} mm/px")

    t0 = time.time()
    if remove_bg == "off":
        fg_raw = fg = np.ones((H, W), np.uint8)
        FABRIC_LAB.clear()
        how, lim = "disabled by user", "Whole image treated as embroidery."
    else:
        FABRIC_LAB.clear()
        fg_raw, fg, how, lim = fabric_background(bgr, alpha)
    stages.add("3. Background / fabric removal", how, "rule-based", t0, f"embroidery = {fg.mean():.1%} of image", lim)

    t0 = time.time()
    merge_de = 6 + 10 * (1 - detail)
    centers = thread_colours(lab_ms, fg_raw, int(max_colors), merge_de)
    K = len(centers)
    hexes = [lab_to_hex(c) for c in centers]
    L = assign_labels(lab_ms, fg, centers)
    valid = (fg_raw > 0) & (lab_ms[:, :, 0] > 9)  # pixels allowed to vote for a colour
    stages.add("4. Thread-colour segmentation", f"k-means in weighted CIELAB on mean-shifted pixels, merge ΔE<{merge_de:.0f}, max {max_colors}", "rule-based", t0,
               f"{K} thread colours", "Colour-based. Two threads of nearly the same colour become one; strong sheen can still create an extra shade.")

    # ---------------------------------------------------------------- structure: dots / lines / bodies
    t0 = time.time()
    dot_max = max(160, 0.00025 * H * W)
    n, cc, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    dot_ids = [i for i in range(1, n) if 6 <= st[i, 4] <= dot_max and max(st[i, 2], st[i, 3]) <= 2.2 * min(st[i, 2], st[i, 3]) + 2
               and st[i, 4] >= 0.45 * st[i, 2] * st[i, 3]]
    dots_mask = np.isin(cc, dot_ids)
    rest = (fg > 0) & ~dots_mask

    # typical thread-line width, measured from the image: median skeleton width of the thinnest substantial colour
    # typical thread-line width, measured from the image: take the most "line-like" colour (largest share removed by
    # a probing opening) and use the median width along its skeleton
    probe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(min(H, W) / 60),) * 2)
    best = None
    for k in range(K):
        mk = ((L == k) & rest).astype(np.uint8)
        if mk.sum() < 0.02 * max(rest.sum(), 1):
            continue
        ratio = 1 - cv2.morphologyEx(mk, cv2.MORPH_OPEN, probe).sum() / mk.sum()
        if best is None or ratio > best[0]:
            best = (ratio, mk)
    line_w = 6.0
    if best is not None:
        dtk = cv2.distanceTransform(best[1], cv2.DIST_L2, 3)
        skk = skeletonize(best[1] > 0)
        if skk.sum() > 30:
            line_w = float(np.median(dtk[skk])) * 2 * 1.6
    line_w = float(np.clip(line_w, max(4.0, min(H, W) / 150), min(H, W) / 70))
    kern = _odd(line_w * (2.1 - 0.6 * detail) + 2)
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kern, kern))
    line_lab = np.full((H, W), 255, np.uint8)
    rest_u8 = rest.astype(np.uint8)
    solid = cv2.morphologyEx(rest_u8, cv2.MORPH_OPEN, ell)                     # colour-agnostic bodies
    geo_thin = rest & (cv2.dilate(solid, np.ones((5, 5), np.uint8)) == 0)    # thin by shape (stems, outlines on fabric, border rows)
    inside = rest & (solid > 0)

    def accept(comp, a):
        """A real line is long, roughly constant width and has few branches (texture fragments are webby)."""
        skl = skeletonize(np.ascontiguousarray(comp))
        n_sk = int(skl.sum())
        if n_sk < 25 or a / max(n_sk, 1) > kern * 0.85 or a / max(n_sk, 1) < 0.45 * line_w:  # too wide = body; too thin = colour fringe
            return False
        nb = ndimage.convolve(skl.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
        junctions = int(((nb >= 3) & skl).sum())
        return junctions <= max(2, n_sk / 22)

    for k in range(K):
        m_all = (L == k) & rest
        if m_all.sum() < 20:
            continue
        # (a) geometric thin structures of this colour
        cand = (geo_thin & m_all).astype(np.uint8)
        # (b) thin same-colour lines running *inside* bodies (e.g. white outlines between petals) - only for colours
        #     that are mostly thin overall; body colours (petal shades) never produce internal lines
        m_in = (inside & m_all).astype(np.uint8)
        body_k = cv2.morphologyEx(m_in, cv2.MORPH_OPEN, ell)
        thin_in = m_in & (1 - cv2.dilate(body_k, np.ones((5, 5), np.uint8)))
        if thin_in.sum() >= 0.45 * max(m_in.sum(), 1):
            cand |= thin_in
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & rest_u8
        n2, c2, s2, _ = cv2.connectedComponentsWithStats(cand, 8)
        for i in range(1, n2):
            x, y, w, h, a = s2[i]
            if max(w, h) < 12:
                continue
            comp = c2[y:y + h, x:x + w] == i
            if accept(comp, a):
                line_lab[y:y + h, x:x + w][comp] = k
    lines = line_lab != 255

    bodymask = (rest & ~lines).astype(np.uint8)
    cut = bodymask & (1 - cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)))
    votes = np.stack([cv2.blur(((L == k) & valid & (bodymask > 0)).astype(np.float32), (11, 11)) for k in range(K)])
    BL = votes.argmax(0).astype(np.uint8)
    min_area_px = max(min_object_mm2 / (mm_px ** 2), 60)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cut, 4)
    regions = []
    for i in range(1, n):
        if st[i, 4] < min_area_px:
            continue
        x, y, w, h, a = st[i]
        m = np.zeros((H, W), bool)
        m[y:y + h, x:x + w] = cc[y:y + h, x:x + w] == i
        hist = np.bincount(L[m & valid], minlength=K)
        if hist.sum() == 0:
            continue
        dom = int(hist.argmax())
        if hist[dom] / hist.sum() >= 0.65:
            regions.append((m, dom))
            continue
        for k in np.argsort(-hist):
            if hist[k] < min_area_px * 0.5:
                continue
            mk = (m & (BL == k)).astype(np.uint8)
            mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n3, c3, s3, _ = cv2.connectedComponentsWithStats(mk, 4)
            for j in range(1, n3):
                if s3[j, 4] >= max(min_area_px, min(0.12 * a, 4 * min_area_px)):
                    regions.append((c3 == j, int(k)))
    # drop thin bodies whose colour is basically the fabric (shadow halo around raised stitching, fabric edges)
    fabric_like = {k for k in range(K) if any(float(np.linalg.norm((centers[k] - f) * LW)) < 16 for f in FABRIC_LAB)}
    halo = 0
    if fabric_like:
        kept = []
        for m, k in regions:
            if k in fabric_like:
                mu = m.astype(np.uint8)
                mean_w = 2 * float(cv2.distanceTransform(mu, cv2.DIST_L2, 3)[m].mean()) * 2
                if mean_w < 3.0 * line_w:
                    halo += 1
                    continue
            kept.append((m, k))
        regions = kept
    # optional lobe split of large, non-convex bodies (touching petals without an outline between them)
    final_regions = []
    for m, k in regions:
        parts = split_lobes(m.astype(np.uint8), min_area_px) if m.sum() > 0.01 * H * W else None
        final_regions += [(p.astype(bool), k) for p in parts] if parts else [(m, k)]
    regions = final_regions
    stages.add("5. Structure detection", f"per-colour morphological opening ({kern}px) separates thin lines from filled bodies; outlines cut bodies into regions; small compact blobs = dots",
               "rule-based", t0, f"{len(regions)} filled regions ({halo} fabric-shadow halos dropped), {len(dot_ids)} dots, {int(lines.sum())} line pixels (measured line width ≈ {line_w:.1f}px = {line_w * mm_px:.2f} mm)")

    # ---------------------------------------------------------------- vectorise + identify
    t0 = time.time()
    def to_mm(p):
        return [[round((float(x) - W / 2) * mm_px, 3), round((float(y) - H / 2) * mm_px, 3)] for x, y in p]

    objects: List[dict] = []
    counters: Counter = Counter()
    def nm(cat):
        counters[cat] += 1
        return f"{cat.replace('-', ' ').title()} {counters[cat]}"

    # bodies
    feats = []
    for m, k in regions:
        mu = m.astype(np.uint8)
        cnts, hier = cv2.findContours(mu, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        hier = hier[0]
        oi = max([i for i in range(len(cnts)) if hier[i][3] == -1], key=lambda i: cv2.contourArea(cnts[i]))
        cnt = cnts[oi]
        area = cv2.contourArea(cnt)
        if area < min_area_px * 0.8:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
        peri = cv2.arcLength(cnt, True)
        dt = cv2.distanceTransform(mu, cv2.DIST_L2, 3)
        x, y, bw, bh = cv2.boundingRect(cnt)
        f = {"cnt": cnt, "hier": hier, "cnts": cnts, "oi": oi, "k": k, "mask": mu, "area": area,
             "solidity": area / max(cv2.contourArea(cv2.convexHull(cnt)), 1), "circ": 4 * math.pi * area / max(peri ** 2, 1),
             "elong": max(rw, rh) / max(min(rw, rh), 1), "thinMm": float(2 * dt.max() * mm_px), "areaFrac": area / (H * W),
             "onBorder": bool(x <= 3 or y <= 3 or x + bw >= W - 3 or y + bh >= H - 3), "insideBigger": False, "motifCount": 1, "motifId": None}
        feats.append(f)
    # repeated shapes (e.g. lotus petals, buds) -> motif groups
    gid = 0
    for i, fi in enumerate(feats):
        if fi["motifId"] is not None:
            continue
        grp = [i] + [j for j in range(i + 1, len(feats)) if feats[j]["motifId"] is None and 0.5 < feats[j]["area"] / fi["area"] < 2.0
                     and cv2.matchShapes(fi["cnt"], feats[j]["cnt"], cv2.CONTOURS_MATCH_I1, 0) < 0.2]
        if len(grp) >= 2:
            gid += 1
            for j in grp:
                feats[j]["motifId"], feats[j]["motifCount"] = gid, len(grp)
    eps = 0.0025 + 0.003 * (1 - detail)
    for f in feats:
        mean_bgr = [int(v) for v in cv2.mean(bgr, mask=f["mask"])[:3]]
        cat, conf, why = classify(f, mean_bgr, feats)
        if cat in ("shape", "flower") and f["elong"] >= 1.5 and f["solidity"] > 0.8:
            cat, conf, why = "petal", 0.5, f"elongated convex region (elongation {f['elong']:.1f}): petal/bud-like"
        outer = contour_to_pts(f["cnt"], eps)
        if len(outer) < 3:
            continue
        outer = chaikin(outer, 1)
        holes = []
        for j in range(len(f["cnts"])):
            if f["hier"][j][3] == f["oi"] and cv2.contourArea(f["cnts"][j]) > min_area_px:
                hp = contour_to_pts(f["cnts"][j], eps)
                if len(hp) >= 3:
                    holes.append(to_mm(chaikin(hp, 1)))
        ang_tex, coh = texture_orientation(gray, f["mask"])
        o = {"id": "", "name": nm(cat), "category": cat, "points": to_mm(outer), "closed": True, "holes": holes,
             "color": hexes[f["k"]], "visible": True, "locked": False, "stitchType": "tatami", "angle": 45.0, "density": default_density,
             "underlay": "none", "stitchLength": 3.0, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
             "meta": {"source": src, "kind": "body", "confidence": round(conf, 2), "reason": why, "motifGroup": f["motifId"],
                      "texture": "coherent" if coh > 0.35 else "mixed"}}
        g = build_geometry(o)
        if g is None:
            continue
        # slightly grow fills so that outlines (stitched on top) cover the edge without gaps
        grown = g.buffer(0.25, join_style=2).simplify(0.05)
        if grown.geom_type == "Polygon" and not grown.is_empty:
            o["points"] = [[round(x, 3), round(y, 3)] for x, y in list(grown.exterior.coords)[:-1]]
            o["holes"] = [[[round(x, 3), round(y, 3)] for x, y in list(r.coords)[:-1]] for r in grown.interiors]
        m = shape_metrics(o)
        if m is None:
            continue
        w = m["meanWidth"]
        if m["elongation"] >= 1.4 and 1.2 < w <= 14 and cat not in ("dot",):
            o.update({"stitchType": "fishbone", "angle": round(m["longAxis"], 1), "density": 0.45, "underlay": "center" if w > 3 else "none"})
            o["meta"]["stitchReason"] = f"elongated region ({m['elongation']:.1f}:1, ~{w:.1f} mm wide): fishbone/leaf satin, vein along the long axis (matches petal/bud hand-work)"
            o["meta"]["angleSource"] = "vein = region's long axis"
        elif w <= 6 and m["elongation"] >= 1.8:
            o.update({"stitchType": "satin", "angle": round((m["longAxis"] + 90) % 180, 1), "underlay": "center" if w > 2.5 else "none"})
            o["meta"]["stitchReason"] = f"narrow column (~{w:.1f} mm): satin across the width"
            o["meta"]["angleSource"] = "perpendicular to the long axis"
        elif w <= 2.0:
            o.update({"stitchType": "satin", "angle": round((m["longAxis"] + 90) % 180, 1)})
            o["meta"]["stitchReason"] = f"small region (~{w:.1f} mm): satin"
        else:
            o.update({"stitchType": "tatami", "underlay": "edge" if m["area"] > 30 else "none",
                      "angle": round(ang_tex, 1) if coh > 0.35 else round(m["longAxis"], 1)})
            o["meta"]["stitchReason"] = f"wide area (~{w:.1f} mm): tatami fill"
            o["meta"]["angleSource"] = f"image thread direction (coherence {coh:.2f})" if coh > 0.35 else "long axis"
        objects.append(o)
    n_bodies = len(objects)

    # lines
    long_side = max(H, W)
    for k in range(K):
        mk = (line_lab == k)
        if mk.sum() < 20:
            continue
        for p in trace_skeleton(mk, min_len_px=max(18, 2.0 / mm_px), join_gap_px=max(9, kern)):
            length_px = float(np.hypot(*np.diff(p, axis=0).T).sum())
            closed_loop = np.linalg.norm(p[0] - p[-1]) < 3 and length_px > 30
            span = max(p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min())
            if span > 0.3 * long_side:
                cat = "border"
            elif closed_loop:
                cat = "outline"
            else:
                vert = abs(p[-1][1] - p[0][1]) > 2.5 * abs(p[-1][0] - p[0][0])
                cat = "stem" if vert and length_px > 60 else "outline"
            objects.append({"id": "", "name": nm(cat), "category": cat, "points": to_mm(p), "closed": False, "holes": [],
                            "color": hexes[k], "visible": True, "locked": False, "stitchType": "running", "angle": 0.0, "density": 0.4,
                            "underlay": "none", "stitchLength": 2.5, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
                            "meta": {"source": src, "kind": "line", "confidence": 0.6,
                                     "reason": f"thin thread line ({length_px * mm_px:.0f} mm long) traced along its centre",
                                     "stitchReason": "line work (outline/stem/border): centre-line running stitch"}})
    n_lines = len(objects) - n_bodies

    # dots
    n, cc2, st2, cen2 = cv2.connectedComponentsWithStats(dots_mask.astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h, a = st2[i]
        m = (cc2[y:y + h, x:x + w] == i)
        ks = L[y:y + h, x:x + w][m & valid[y:y + h, x:x + w]]
        col = hexes[int(np.bincount(ks[ks != 255], minlength=K).argmax())] if (ks != 255).any() else hexes[0]
        r = max(math.sqrt(a / math.pi), 1.0) * mm_px
        r = max(r, 0.6)
        cx, cy = cen2[i]
        pts = [[round((cx + math.cos(t) * r / mm_px - W / 2) * mm_px, 3), round((cy + math.sin(t) * r / mm_px - H / 2) * mm_px, 3)]
               for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        objects.append({"id": "", "name": nm("dot"), "category": "dot", "points": pts, "closed": True, "holes": [], "color": col,
                        "visible": True, "locked": False, "stitchType": "satin", "angle": 0.0, "density": 0.35, "underlay": "none",
                        "stitchLength": 2.5, "strokeWidth": 1.0, "pullComp": 0.1, "sequence": 0,
                        "meta": {"source": src, "kind": "dot", "confidence": 0.55, "reason": f"small compact blob (~{2 * r:.1f} mm): sequin / butti dot",
                                 "stitchReason": "tiny satin dot (a real sequin needs a sequin device or hand work)"}})
    n_dots = len(objects) - n_bodies - n_lines
    for i, o in enumerate(objects):
        o["id"] = f"o{i + 1}"
    kinds = Counter(o["category"] for o in objects)
    stages.add("6. Object identification", "shape/colour rules + repeat (Hu-moment) matching", "rule-based", t0,
               ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + (f"; {gid} repeated-motif group(s)" if gid else ""),
               "Category names are guesses (confidence per object). The garment label/tag or fabric folds can be picked up: delete them.")
    stages.add("7. Colour extraction", "segmentation cluster centres -> hex thread colours", "rule-based", t0, ", ".join(hexes),
               "Photo colours, not a thread-brand chart.")
    stages.add("8. Vectorisation", "contours (Douglas-Peucker + Chaikin) for fills, skeleton tracing with gap-bridging for lines", "rule-based", t0,
               f"{n_bodies} fill objects, {n_lines} line paths, {n_dots} dots")
    stages.add("9. Stitch-type selection", "elongated regions -> fishbone (leaf) satin; narrow -> satin; wide -> tatami; lines -> running; dots -> satin",
               "rule-based", t0, ", ".join(f"{k}: {v}" for k, v in Counter(o['stitchType'] for o in objects).items()))

    # ---------------------------------------------------------------- stitches, sequence, quality
    t0 = time.time()
    total = sum(get_stitches(o)["count"] for o in objects)
    stages.add("10. Stitch generation", "built-in generators (scanline tatami, satin, fishbone, running)", "rule-based", t0, f"{total:,} stitches",
               "Basic algorithmic stitches; no pull-compensation modelling.")
    t0 = time.time()
    layer = {"body": 0, "line": 1, "dot": 2}
    for o in objects:
        o["sequence"] = layer.get(o["meta"]["kind"], 0) * 100000 + int(-(build_geometry(o).area if o["closed"] and build_geometry(o) is not None else 0))
    objects.sort(key=lambda o: o["sequence"])
    for i, o in enumerate(objects):
        o["sequence"] = i
    order = optimize_order(objects)
    pos = {oid: i for i, oid in enumerate(order)}
    for o in objects:
        o["sequence"] = pos.get(o["id"], len(order))
    stages.add("11. Sequence optimisation", "fills first, line work on top, dots last; overlap-aware colour grouping + nearest start", "rule-based", t0, "")
    t0 = time.time()
    stats = design_stats({"objects": objects, "machine": machine or {}})
    stages.add("12. Quality check", "rule-based checks (see warnings)", "rule-based", t0, f"{stats['stitches']:,} stitches, {stats['colorChanges']} colour changes")

    seg_vis = np.full((H, W, 3), 245, np.uint8)
    for k, hx in enumerate(hexes):
        seg_vis[L == k] = (int(hx[5:7], 16), int(hx[3:5], 16), int(hx[1:3], 16))
    seg_vis[lines] = (seg_vis[lines] * 0.5 + 127).astype(np.uint8)
    ref = cv2.resize(bgr, (W, H)) if s >= 1 else bgr
    thumb = lambda im: cv2.resize(im, None, fx=min(1.0, 700 / max(H, W)), fy=min(1.0, 700 / max(H, W)), interpolation=cv2.INTER_AREA)
    return {
        "source": src,
        "objects": objects,
        "reference": {"dataUrl": _data_url(thumb(ref) if max(H, W) > 1600 else ref, q=85), "widthPx": W, "heightPx": H,
                      "widthMm": round(target_width_mm, 2), "heightMm": round(target_width_mm * H / W, 2)},
        "analysis": {
            "stages": list(stages),
            "palette": hexes,
            "regionCount": len(objects),
            "segmentationPreview": _data_url(thumb(seg_vis)),
            "foregroundMask": _data_url(thumb((fg * 255).astype(np.uint8)), ".png"),
            "summary": f"{'Demo image (synthetic) analysed with the real pipeline. ' if demo else ''}Rule-based computer vision (no trained AI model). "
                       f"{n_bodies} fill regions, {n_lines} line paths, {n_dots} dots, {K} thread colours.",
            "stageSources": {"ai": 0, "ruleBased": len(stages), "demo": 1 if demo else 0},
        },
    }
