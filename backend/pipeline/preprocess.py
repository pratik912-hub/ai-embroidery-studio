"""Photo preprocessing + embroidery/fabric separation for real garment photos (classical CV, no trained models).

Cues used (all hand-designed, documented here so the limitations are clear):
  * illumination field  - large-scale luminance of the *fabric* pixels (normalised convolution). Dividing it out removes
                          most fold shading / vignetting / uneven light before colours are compared.
  * thread texture T    - contrast-normalised fine-scale band-pass energy (DoG at ~1-2.5 source pixels), minus a
                          step-edge term. Stitched thread is made of many small parallel ridges -> strong fine-scale
                          energy over an AREA; plain/printed fabric and fold shading are smooth; a fold/garment edge is
                          a single step, which the coarse-gradient term cancels.
  * fabric colour model - k-means on the shading-normalised image; colours that dominate the border/area are fabric
                          candidates, *unless* they carry thread texture as strong as the rest of the design (then the
                          photo is full-coverage work such as phulkari and nothing is treated as fabric).
  * embroidery mask     - colour distance from the fabric model, OR moderate colour distance + thread texture, OR (for
                          same-colour work such as chikan) strong texture alone; followed by component-level checks
                          (smooth components = folds/print -> removed; weakly textured = kept with lower confidence).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import cv2
import numpy as np

LW = np.array([0.6, 1.0, 1.0], np.float32)  # Lab weights: lightness matters less (thread sheen / fabric shading)


def lab_float(bgr: np.ndarray) -> np.ndarray:
    """CIELAB with L in 0..100, a/b centred on 0 (same scale as analyze._lab)."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def lab_to_bgr(lab: np.ndarray) -> np.ndarray:
    arr = (lab + np.array([0, 128, 128], np.float32)) * np.array([255 / 100, 1, 1], np.float32)
    return cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _smooth_weighted(v: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: Gaussian average of v over pixels with weight w (computed at reduced resolution)."""
    H, W = v.shape
    f = max(1, int(sigma / 6))
    vs = cv2.resize(v * w, (max(W // f, 4), max(H // f, 4)), interpolation=cv2.INTER_AREA)
    ws = cv2.resize(w.astype(np.float32), (vs.shape[1], vs.shape[0]), interpolation=cv2.INTER_AREA)
    s = max(sigma / f, 1.0)
    num = cv2.GaussianBlur(vs, (0, 0), s)
    den = cv2.GaussianBlur(ws, (0, 0), s)
    out = num / np.maximum(den, 1e-4)
    # where there is (almost) no support, fall back to a much wider average
    if (den < 0.02).any():
        num2, den2 = cv2.GaussianBlur(vs, (0, 0), s * 4), cv2.GaussianBlur(ws, (0, 0), s * 4)
        wide = num2 / np.maximum(den2, 1e-4)
        out = np.where(den < 0.02, wide, out)
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)


def thread_texture(gray: np.ndarray, up: float = 1.0) -> np.ndarray:
    """Thread-texture strength per pixel (unitless, ~0..40). `up` = work-image pixels per source pixel (>1 when the
    photo was upscaled), so the band-pass is tuned to the photo's real resolution."""
    g = gray.astype(np.float32)
    s = max(1.0, up)
    mean = cv2.GaussianBlur(g, (0, 0), 6 * s)
    floor = max(25.0, float(np.percentile(g, 50)) * 0.25)  # dark fabrics: do not amplify sensor noise
    dog = cv2.GaussianBlur(g, (0, 0), 0.8 * s) - cv2.GaussianBlur(g, (0, 0), 2.4 * s)
    E = np.sqrt(cv2.GaussianBlur(dog * dog, (0, 0), 3 * s)) / (mean + floor) * 100
    gc = cv2.GaussianBlur(g, (0, 0), 3 * s)
    C = np.hypot(cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3)) / 8 / (mean + floor) * 100
    C = cv2.GaussianBlur(C, (0, 0), 2 * s)
    return np.maximum(E - 0.9 * C, 0)


def _same_hue(c1, c2) -> bool:
    """Saturated colours: lit and shaded parts of one fabric keep their hue but change chroma/lightness a lot."""
    ch1, ch2 = float(np.hypot(c1[1], c1[2])), float(np.hypot(c2[1], c2[2]))
    if min(ch1, ch2) < 20:
        return False
    dh = abs((math.degrees(math.atan2(c1[2], c1[1])) - math.degrees(math.atan2(c2[2], c2[1])) + 180) % 360 - 180)
    return dh < 12 and 0.7 < ch1 / ch2 < 1.43


def _hue_close(c1, c2, deg: float = 15.0) -> bool:
    """Same hue, chroma may differ (a shadow lowers chroma)."""
    ch1, ch2 = math.hypot(c1[1], c1[2]), math.hypot(c2[1], c2[2])
    if ch1 < 20 or ch2 < 20:
        return False
    dh = abs(math.atan2(c1[2], c1[1]) - math.atan2(c2[2], c2[1]))
    return math.degrees(min(dh, 2 * math.pi - dh)) < deg


def fabric_model(lab: np.ndarray, T: np.ndarray) -> Dict:
    """Find the fabric colours (k-means at ~350 px). Returns a model dict; see refit_fabric for the per-cluster stats."""
    H, W = T.shape
    f = max(1, int(round(max(H, W) / 350)))
    sw, sh = max(W // f, 8), max(H // f, 8)
    small = cv2.resize(lab, (sw, sh), interpolation=cv2.INTER_AREA)
    Ts = cv2.resize(T, (sw, sh), interpolation=cv2.INTER_AREA)
    flat = (small.reshape(-1, 3) * LW).astype(np.float32)
    K = 8
    cv2.setRNGSeed(7)
    _, lbl, C = cv2.kmeans(flat, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    C = C / LW
    lbl = lbl.ravel()
    share = np.bincount(lbl, minlength=K) / len(lbl)
    sm = lbl.reshape(sh, sw)
    b = max(2, min(sm.shape) // 25)
    border = np.concatenate([sm[:b].ravel(), sm[-b:].ravel(), sm[:, :b].ravel(), sm[:, -b:].ravel()])
    bshare = np.bincount(border, minlength=K) / len(border)
    tflat = Ts.ravel()
    tmed = np.array([float(np.median(tflat[lbl == k])) if (lbl == k).any() else 0.0 for k in range(K)])
    primary = [k for k in range(K) if bshare[k] > 0.12 or (share[k] > 0.25 and bshare[k] > 0.03)]
    cand = list(primary)
    # shades of a fabric colour (folds, sheen) - only if they are as smooth as that fabric colour
    for k in range(K):
        if k in cand or share[k] <= 0.03:
            continue
        for j in primary:
            if (np.linalg.norm((C[k] - C[j]) * np.array([0.3, 1, 1])) < 7 or _same_hue(C[k], C[j])) and tmed[k] < 1.6 * tmed[j] + 0.3:
                cand.append(k)
                break
    noncand = ~np.isin(lbl, cand)
    # reference texture of "the rest" (likely embroidery); if the rest is tiny use the global 85th percentile
    tref = float(np.percentile(tflat[noncand], 70)) if noncand.sum() > 0.03 * len(lbl) else float(np.percentile(tflat, 85))
    tref = max(tref, 0.5 * float(np.percentile(tflat, 95)))
    chroma = {k: float(np.hypot(C[k][1], C[k][2])) for k in cand}
    ratio = {k: tmed[k] / max(tref, 1e-6) for k in cand}
    info = [(int(k), float(share[k]), float(bshare[k]), float(tmed[k]), float(ratio[k]), C[k]) for k in sorted(cand, key=lambda k: -share[k])]
    # (1) a "fabric" colour whose texture is as strong as the embroidery's is stitched thread. Dark grey candidates are
    #     excluded: in shadows the contrast normalisation amplifies sensor noise.
    shadowy = {k for k in cand if C[k][0] < 35 and chroma[k] < 22}
    thread = {k for k in cand if ratio[k] > 0.62 and tmed[k] > 2.0 and k not in shadowy}
    # (2) full-coverage work (phulkari, bagh): several mutually DIFFERENT border colours, all clearly textured
    tex2 = [k for k in cand if ratio[k] > 0.45 and tmed[k] > 1.5 and k not in shadowy]
    # ... but only when the border shows (almost) nothing else: a whole-garment photo with a ribbed/woven cloth next to a
    # smooth table/floor/wall is not full-coverage work
    smooth_share = sum(share[k] for k in cand if k not in tex2 and k not in shadowy)
    if len(tex2) >= 2 and smooth_share < 0.12 and any(np.linalg.norm((C[a] - C[b]) * np.array([0.3, 1, 1])) > 25 for i, a in enumerate(tex2) for b in tex2[i + 1:]):
        thread |= set(tex2)
    # the lit side of a ribbed / woven cloth shows its weave as strongly as thread, its shadowed side does not: a large
    # textured candidate with a smooth, darker candidate of the same hue is that cloth, not embroidery
    smooth_c = [j for j in cand if j not in thread and share[j] > 0.04]
    for k in sorted(thread):
        if share[k] > 0.1 and any(_hue_close(C[k], C[j]) and C[j][0] < C[k][0] - 4 and tmed[j] < 0.5 * tmed[k] for j in smooth_c):
            thread.discard(k)
    fabric = [k for k in cand if k not in thread]
    # large smooth areas are fabric/background even when they do not touch the border much (e.g. a lit part of the garment)
    if fabric:
        t_prim = min(tmed[j] for j in fabric)
        tq = float(np.percentile(tflat, 90))
        for k in range(K):
            if k not in cand and share[k] > 0.08 and tmed[k] < min(1.6 * t_prim + 0.5, 0.3 * tq):
                fabric.append(k)
    model = {"lbl": lbl, "shape": (sh, sw), "K": K, "fabric_ids": fabric, "thread_ids": sorted(thread), "full": bool(cand) and not fabric,
             "info": info, "tex_ref": tref, "textured": [C[k] for k in thread]}
    refit_fabric(model, small, Ts)
    return model


def refit_fabric(model: Dict, small_lab: np.ndarray, Ts: np.ndarray) -> Dict:
    """(Re)compute fabric colour centres, spreads, texture levels and LOCAL presence maps from the cluster memberships.
    Presence map P_k: where fabric colour k actually lies (smooth pixels of that colour, blurred). A fabric colour only
    explains pixels near where it occurs, so e.g. a golden floor at the photo edge does not erase gold embroidery."""
    lbl, (sh, sw) = model["lbl"], model["shape"]
    px = small_lab.reshape(-1, 3)
    tflat = Ts.ravel()
    centres, spreads, pres, t90, Lmed = [], [], [], [], []
    sig = 0.06 * max(sh, sw)
    smooth_all = np.zeros(len(lbl), bool)
    for k in model["fabric_ids"]:
        m = lbl == k
        # members of the cluster that are as smooth as the cluster typically is (drops embroidery of the same colour)
        tmed = float(np.median(tflat[m])) if m.any() else 0.0
        sm_ = m & (tflat <= max(2.0 * tmed, 0.3))
        if sm_.sum() < 10:
            sm_ = m
        smooth_all |= sm_
        c = np.median(px[sm_], axis=0) if sm_.any() else px.mean(0)
        d = np.sqrt((((px[sm_] - c) * LW) ** 2).sum(1))
        centres.append(c.astype(np.float32))
        spreads.append(float(np.percentile(d, 90)) if len(d) else 5.0)
        t90.append(float(np.percentile(tflat[sm_], 90)) if sm_.any() else 1.0)
        Lmed.append(float(c[0]))
        pres.append(cv2.GaussianBlur(sm_.reshape(sh, sw).astype(np.float32), (0, 0), sig))
    # local fabric texture level: presence-weighted t90 of the fabric colours around each pixel
    if pres:
        P = np.stack(pres)
        tf = (P * np.array(t90, np.float32)[:, None, None]).sum(0) / np.maximum(P.sum(0), 1e-3)
        glob = float(np.median(t90))
        wsum = P.sum(0)
        tf = np.where(wsum > 0.05, tf, glob).astype(np.float32)
    else:
        tf = np.full((sh, sw), float(np.percentile(tflat, 10)) + 1e-3, np.float32)
    fab_px = np.isin(lbl, model["fabric_ids"])
    model.update({"centres": centres, "spreads": spreads, "presence": pres, "tex_k": t90, "L_k": Lmed, "tex_local": np.maximum(tf, 0.15),
                  "smooth_fab": smooth_all.reshape(sh, sw),
                  "tex_fab": float(np.percentile(tflat[smooth_all], 90)) if smooth_all.any() else float(np.percentile(tflat, 10)),
                  "tex_fab_med": float(np.median(tflat[smooth_all])) if smooth_all.any() else float(np.percentile(tflat, 5)),
                  "fab_small": fab_px.reshape(sh, sw), "share": float(fab_px.mean())})
    return model


def illumination_gain(L: np.ndarray, model: Dict, sigma: float) -> np.ndarray:
    """Multiplicative gain that flattens the shading of the fabric (folds, vignetting, light fall-off). Each fabric colour
    is compared with its OWN median lightness, so a dark fabric next to a light floor is not mistaken for a shadow."""
    H, W = L.shape
    sh, sw = model["shape"]
    Ls = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
    lbl = model["lbl"].reshape(sh, sw)
    rel = np.zeros((sh, sw), np.float32)
    w = np.zeros((sh, sw), np.float32)
    for k, Lk in zip(model["fabric_ids"], model["L_k"]):
        m = (lbl == k) & model["smooth_fab"]
        rel[m] = Ls[m] / max(Lk, 3.0)
        w[m] = 1.0
    if w.mean() < 0.05:
        return np.ones_like(L)
    S = _smooth_weighted(rel, w, sigma * sw / W)
    g = cv2.resize(1.0 / np.maximum(S, 0.2), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(g, 0.55, 2.2).astype(np.float32)


def fabric_distance(lab: np.ndarray, model: Dict) -> np.ndarray:
    """Shading-tolerant colour distance to the fabric colours that are PRESENT nearby. Two fabric colours that are shades
    of each other (similar chroma, different lightness: lit/shadowed side of a fold) span a segment; distance is measured
    to that segment, so the whole shading gradient between them counts as fabric."""
    H, W = lab.shape[:2]
    cs = model["centres"]
    if not cs:
        return np.full((H, W), 100.0, np.float32)
    Pf = [cv2.resize(P, (W, H), interpolation=cv2.INTER_LINEAR) for P in model["presence"]]
    labw = lab * LW
    d = np.full((H, W), 1e9, np.float32)

    def penal(P):
        return 30.0 * np.clip(1.0 - P / 0.12, 0, 1)  # colour not around here -> it cannot explain this pixel

    chrom_px = None

    def tint(c):
        """Lit coloured cloth keeps its linear-RGB chromaticity (light scales R, G, B alike: a lit crimson rib is lighter
        AND more saturated); a lighter TINT of it - pink thread on crimson, sky blue on navy - moves towards white.
        For pixels clearly lighter than fabric colour c: chromaticity distance x 140 (0.1 -> 14), else 0."""
        nonlocal chrom_px
        if math.hypot(c[1], c[2]) < 20:
            return 0.0  # white / grey / beige cloth: chromaticity is not informative
        if chrom_px is None:
            rgb = np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB), 0, 1)
            lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) + 1e-4
            chrom_px = (lin / lin.sum(-1, keepdims=True)).astype(np.float32)
        rgb_c = np.clip(cv2.cvtColor(np.asarray(c, np.float32).reshape(1, 1, 3), cv2.COLOR_Lab2RGB), 0, 1)
        lin_c = np.where(rgb_c <= 0.04045, rgb_c / 12.92, ((rgb_c + 0.055) / 1.055) ** 2.4) + 1e-4
        cf = (lin_c / lin_c.sum(-1, keepdims=True)).reshape(3)
        t = 140.0 * np.sqrt(((chrom_px - cf) ** 2).sum(-1))
        return np.where(lab[..., 0] > c[0] + 8.0, t, 0.0).astype(np.float32)

    for c, sp, P in zip(cs, model["spreads"], Pf):
        dk = np.sqrt(((labw - c * LW) ** 2).sum(-1))
        dk *= 8.0 / max(8.0, min(sp, 18.0))  # broad fabric clusters (sheen, weave) get a proportionally larger tolerance
        dk = np.maximum(dk, tint(c))
        d = np.minimum(d, dk + penal(P))
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            ci, cj = cs[i], cs[j]
            if np.hypot(*(ci[1:] - cj[1:])) > 16 or abs(ci[0] - cj[0]) < 4:
                continue  # not two shades of one fabric
            a_, b_ = ci * LW, cj * LW
            v = b_ - a_
            t = np.clip(((labw - a_) * v).sum(-1) / max(float((v * v).sum()), 1e-6), 0, 1)
            dseg = np.sqrt(((labw - (a_ + t[..., None] * v)) ** 2).sum(-1))
            sp = min(model["spreads"][i], model["spreads"][j])
            dseg *= 8.0 / max(8.0, min(sp, 18.0))
            dseg = np.maximum(dseg, tint(ci if ci[0] >= cj[0] else cj))  # beyond the lighter shade: tint test
            d = np.minimum(d, dseg + penal(np.maximum(Pf[i], Pf[j])))
    return d


def colour_components(lab: np.ndarray, mask: np.ndarray, k: int = 6, seed: int = 11):
    """Connected components of `mask` that are also of one quantised colour (k-means, k colours).
    A print area and the embroidery stitched over it touch, so they form one mask component; split by colour
    they can be judged separately. Returns (count, label image) like cv2.connectedComponents."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 200:
        return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    pix = lab[ys, xs] * LW
    step = max(1, len(pix) // 40000)
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5)
    _, _, cen = cv2.kmeans(np.ascontiguousarray(pix[::step], np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    a = np.empty(len(pix), np.int16)
    for i in range(0, len(pix), 200000):
        p = pix[i:i + 200000]
        a[i:i + 200000] = ((p[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
    cl = np.full(mask.shape, -1, np.int16)
    cl[ys, xs] = a
    out = np.zeros(mask.shape, np.int32)
    total = 0
    for j in range(k):
        nj, lj = cv2.connectedComponents((cl == j).astype(np.uint8), connectivity=8)
        m = lj > 0
        out[m] = lj[m] + total
        total += nj - 1
    return total + 1, out


def detect_embroidery(bgr: np.ndarray, up: float = 1.0, px_mm: float = 8.0) -> Dict:
    """Embroidery / fabric separation. Returns dict with
         fg_raw   - pixels that are embroidery (used for colour decisions)
         fg       - fg_raw with stitch gaps closed and small holes filled (used for shapes)
         lab_n    - shading-normalised Lab image (float)
         T        - thread-texture map, conf_map - per-pixel detection confidence 0..1
         model    - fabric model, notes - list of human-readable decisions."""
    from scipy import ndimage
    H, W = bgr.shape[:2]
    notes = []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    T = thread_texture(gray, up)
    lab0 = lab_float(cv2.bilateralFilter(bgr, 5, 20, 5))
    m1 = fabric_model(lab0, T)
    # illumination: flatten the fabric luminance (folds, vignetting)
    if m1["centres"]:
        gain = illumination_gain(lab0[:, :, 0], m1, sigma=0.05 * max(H, W))
        lab_n = lab0.copy()
        lab_n[:, :, 0] = np.clip(lab0[:, :, 0] * gain, 0, 100)
        # chroma shrinks in shadow as well (partially)
        cg = np.sqrt(np.clip(gain, 0.7, 1.6))[..., None]
        lab_n[:, :, 1:] = lab0[:, :, 1:] * cg
        gspan = float(np.percentile(gain, 95) / max(np.percentile(gain, 5), 1e-3))
        notes.append(f"illumination flattened (gain range x{gspan:.2f})")
        sh, sw = m1["shape"]
        model = refit_fabric(m1, cv2.resize(lab_n, (sw, sh), interpolation=cv2.INTER_AREA), cv2.resize(T, (sw, sh), interpolation=cv2.INTER_AREA))
    else:
        lab_n, model = lab0, m1
    full = model["full"]
    if full or not model["centres"]:
        notes.append("full-coverage embroidery: every dominant colour carries thread texture, nothing treated as fabric")
        fg = np.ones((H, W), np.uint8)
        # only very smooth large areas (background wall/table, shiny metal) are excluded
        smooth = (cv2.GaussianBlur(T, (0, 0), 4 * up) < 0.25 * max(model["tex_ref"], 1e-3)).astype(np.uint8)
        smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        n, cc, st, _ = cv2.connectedComponentsWithStats(smooth, 8)
        big = np.nonzero(st[:, cv2.CC_STAT_AREA] > 0.02 * H * W)[0]
        big = big[big > 0]
        if len(big):
            fg[np.isin(cc, big)] = 0
        conf = np.full((H, W), 0.6, np.float32)
        return {"fg_raw": fg, "fg": fg, "lab_n": lab_n, "lab": lab0, "T": T, "conf_map": conf, "model": model, "notes": notes, "full": True,
                "tex_fab": model["tex_fab"], "removed": {"folds": 0, "print": 0}}

    d = fabric_distance(lab_n, model)
    # local fabric texture (90th pct of the smooth fabric members); absolute floor so that an unusually clean fabric
    # (studio shot, digital image) does not turn every edge into "thread texture"
    tf = np.maximum(cv2.resize(model["tex_local"], (W, H), interpolation=cv2.INTER_LINEAR), 0.6)
    Tn = T / tf
    strong = d > 20                                   # clearly a different colour from the fabric around it
    medium = (d > 10) & (Tn > 1.0)                    # different colour AND at least fabric-level texture
    weak = (d > 5.5) & (Tn > 1.4)                     # pastel / tone-on-tone thread: needs thread texture
    # mixing test: a pixel next to a thread is a blend of thread and fabric colour (blur, fuzz, texture-energy spill).
    # Keep it only if it is at least ~45% of the way from the fabric colour to the most thread-like colour nearby.
    win = max(3, int(round(0.6 * px_mm)) | 1)
    dmax = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    mixed_ok = d >= 0.45 * dmax
    # same-colour work (chikan, tone-on-tone): texture alone, but only where no clearly coloured thread is nearby
    # (texture energy is integrated over a few pixels and would otherwise flood the surroundings of every stitch)
    spill = int(round(12 * up)) * 2 + 1  # texture energy (DoG 2.4 + integration 3 sigma) spills ~12 source px
    dmax_wide = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3 * win, spill),) * 2))
    texonly = (Tn > 2.2) & (cv2.GaussianBlur(Tn, (0, 0), 3 * up) > 1.6) & (d < 12) & (dmax_wide < 16)
    cand = (strong | ((medium | weak) & mixed_ok) | texonly).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    area = st[:, cv2.CC_STAT_AREA].astype(np.float64)
    # component statistics without per-component loops over pixels
    flat_cc = cc.ravel()
    sum_T = np.bincount(flat_cc, weights=np.minimum(Tn, 6).ravel(), minlength=n)
    sum_strong = np.bincount(flat_cc, weights=(d > 10).ravel().astype(np.float64), minlength=n)
    sum_d = np.bincount(flat_cc, weights=np.minimum(d, 60).ravel(), minlength=n)
    mT = sum_T / np.maximum(area, 1)
    # fraction of clearly textured pixels: a flat print / fold has texture only along its outline
    tfrac = np.bincount(flat_cc, weights=(Tn > 1.5).ravel().astype(np.float64), minlength=n) / np.maximum(area, 1)
    fs = sum_strong / np.maximum(area, 1)
    md = sum_d / np.maximum(area, 1)
    keep = np.zeros(n, bool)
    keep[1:] = area[1:] >= 10
    # a texture-only / weak component needs some clearly different pixels OR very strong texture
    keep &= (fs > 0.05) | (mT > 2.0)
    min_big = max(40.0, 3.0 * px_mm * px_mm)
    # does the photo resolve thread texture at all? (small / blurred / heavily compressed photos do not)
    sel = strong & (cand > 0)
    tex_vis = float(np.percentile(Tn[sel], 80)) if sel.sum() > 200 else 0.0
    print_rule = tex_vis >= 2.5 and up <= 1.2
    if not print_rule:
        notes.append(f"thread texture weakly resolved (ratio {tex_vis:.1f}{', resampled photo' if up > 1.2 else ''}): only areas smoother than the fabric are treated as print")
    # smooth components: fold shading (fabric-like colour) or flat print / glare (distinct colour). Raised stitches,
    # beads and stones carry fine-scale texture; a flat printed/woven area does not. Judged per colour
    # sub-component: embroidery stitched over a print touches it, and one verdict for both would lose one of them.
    keep[0] = False
    base = keep[cc]
    ns, sc = colour_components(lab_n, base)
    sflat = sc.ravel()
    s_area = np.bincount(sflat, minlength=ns).astype(np.float64)
    s_mT = np.bincount(sflat, weights=np.minimum(Tn, 6).ravel(), minlength=ns) / np.maximum(s_area, 1)
    s_tfrac = np.bincount(sflat, weights=(Tn > 1.5).ravel().astype(np.float64), minlength=ns) / np.maximum(s_area, 1)
    s_sfrac = np.bincount(sflat, weights=(Tn < 0.7).ravel().astype(np.float64), minlength=ns) / np.maximum(s_area, 1)
    s_fs = np.bincount(sflat, weights=(d > 10).ravel().astype(np.float64), minlength=ns) / np.maximum(s_area, 1)
    s_md = np.bincount(sflat, weights=np.minimum(d, 60).ravel(), minlength=ns) / np.maximum(s_area, 1)
    # parent component of every sub-component (any pixel will do: sub-components never cross parents)
    parent = np.zeros(ns, np.int64)
    parent[sflat[sflat > 0]] = flat_cc[sflat > 0]

    flat_lvl = 0.3 * float(model["tex_ref"])  # absolute texture of a flat (printed / glare) surface

    def smooth_rule(a_, mT_, tfrac_, sfrac_, md_, Ta_):
        fold = (md_ < 18) & ((mT_ < 1.05) | (tfrac_ < 0.3))
        if print_rule:
            prn = (md_ >= 18) & ((mT_ < 1.5) | (tfrac_ < 0.35))
        else:
            # texture is not resolved well enough to call "less textured than thread" a print: only areas clearly
            # smoother than the fabric AND flat in absolute terms are removed (on a ribbed/woven cloth, satin fills
            # and beads are smoother than the cloth but still not flat)
            prn = (md_ >= 18) & ((((mT_ < 0.45) | (sfrac_ > 0.75)) & (Ta_ < flat_lvl))
                                 | (((mT_ < 0.65) | (sfrac_ > 0.5)) & (Ta_ < 0.4 * flat_lvl)))
        return (fold | prn) & (a_ >= min_big), fold

    p_sfrac = np.bincount(flat_cc, weights=(Tn < 0.7).ravel().astype(np.float64), minlength=n) / np.maximum(area, 1)
    p_Ta = np.bincount(flat_cc, weights=np.minimum(T, 30).ravel(), minlength=n) / np.maximum(area, 1)
    s_Ta = np.bincount(sflat, weights=np.minimum(T, 30).ravel(), minlength=ns) / np.maximum(s_area, 1)
    p_smooth, _ = smooth_rule(area, mT, tfrac, p_sfrac, md, p_Ta)
    s_smooth, s_fold = smooth_rule(s_area, s_mT, s_tfrac, s_sfrac, s_md, s_Ta)
    s_unsure = np.zeros(ns, bool)
    if not print_rule:
        # moderately smooth distinct-colour areas: glare / metallic weave (irregular, touching the frame) or smooth raised
        # work - satin, beads, pompoms - on a textured cloth (compact). Only the former is removed; the latter is kept
        # but flagged for review.
        mid = (s_md >= 18) & ((s_mT < 0.65) | (s_sfrac > 0.5)) & ~s_smooth & (s_area >= min_big)
        if mid.any():
            sl = ndimage.find_objects(sc)
            for i in np.nonzero(mid)[0]:
                ys, xs = sl[i - 1]
                if ys.start == 0 or xs.start == 0 or ys.stop >= H or xs.stop >= W:
                    s_smooth[i] = True
                    continue
                m_ = (sc[ys, xs] == i).astype(np.uint8)
                cnts, _ = cv2.findContours(m_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull = sum(cv2.contourArea(cv2.convexHull(c_)) for c_ in cnts)
                if s_area[i] / max(hull, 1.0) < 0.6:
                    s_smooth[i] = True
                else:
                    s_unsure[i] = True
    # small colour pieces (highlights, anti-aliased rims) follow their parent unless clearly textured themselves
    small = s_area < min_big
    s_smooth |= small & p_smooth[parent] & ~((s_mT >= 1.5) & (s_tfrac >= 0.5))
    s_smooth[0] = False
    removed_fold = int((s_smooth & ~small & (s_md < 18)).sum())
    removed_print = int((s_smooth & ~small & (s_md >= 18)).sum())
    raw = ((sc > 0) & ~s_smooth[sc]).astype(np.uint8)
    tone = (texonly & ~(strong | medium | weak) & (raw > 0))
    # per-pixel confidence: strong colour difference + texture (per colour sub-component)
    s_conf = np.clip(0.3 + 0.4 * np.clip((s_tfrac - 0.3) / 0.5, 0, 1) + 0.25 * np.clip(s_fs * 2, 0, 1), 0.2, 0.95)
    if not print_rule:
        # distinct colour but no more texture than the fabric: could be woven/printed pattern - flag for review
        s_conf = np.where((s_md >= 18) & (s_mT < 1.3) & (s_area >= min_big), np.minimum(s_conf, 0.4), s_conf)
        s_conf = np.where(s_unsure, np.minimum(s_conf, 0.35), s_conf)
    s_conf[0] = 0
    conf = s_conf[sc].astype(np.float32)
    if removed_fold:
        notes.append(f"{removed_fold} smooth fabric-coloured component(s) removed (folds/shadows: no thread texture)")
    if removed_print:
        notes.append(f"{removed_print} smooth coloured component(s) removed (flat print/woven pattern or glare: no thread texture)")
    # whole-garment photos: drop hanger / clips / background / props around the garment
    from .garment import isolate_garment
    raw, ginfo = isolate_garment(lab_n, model, raw, px_mm)
    if ginfo["applied"] and ginfo["removed"]:
        notes.append(f"garment isolated (cloth {ginfo['garmentFrac']:.0%} of frame): {ginfo['removed']} piece(s) outside it removed as "
                     f"hanger/background/props ({ginfo['removedFrac']:.0%} of the candidate mask)")
    tone &= raw > 0
    # shapes: close the small gaps between stitches, fill small holes
    k = max(3, int(round(0.3 * px_mm)) | 1)
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    holes = ndimage.binary_fill_holes(closed).astype(np.uint8) - closed
    n2, c2, s2, _ = cv2.connectedComponentsWithStats(holes, 4)
    small_holes = np.nonzero(s2[:, cv2.CC_STAT_AREA] <= max(0.6 * px_mm * px_mm, 20))[0]
    closed[np.isin(c2, small_holes[small_holes > 0])] = 1
    return {"fg_raw": raw, "fg": closed, "lab_n": lab_n, "lab": lab0, "T": T, "conf_map": conf, "model": model, "notes": notes, "full": False,
            "tex_fab": tf, "Tn": Tn, "d": d, "tex_vis": tex_vis, "tone": tone, "removed": {"folds": removed_fold, "print": removed_print},
            "garment": ginfo}
