"""Garment isolation (rule-based, classical CV - no trained model).

A photo of a whole kurti/blouse usually also shows a hanger, clips, the wall or floor, a hand, a tape measure or
another fabric. Those objects differ from the garment cloth in colour, so the fabric/embroidery separation marks them
as "embroidery" too, and they then also use up thread-colour clusters.

Method
  1. The garment cloth is the fabric colour that is most central in the frame and carries the most embroidery
     (plus its lit/shadowed shades).
  2. Every colour sub-component of the embroidery mask looks at the non-embroidery pixels in a thin ring around it:
     embroidery is stitched ON the garment cloth, so for real work much of that ring is garment cloth.
  3. Garment silhouette = garment cloth + embroidery sitting on it, closed (~8% of the frame) and hole-filled.
  4. Pieces that lie mostly outside the silhouette are clutter when they touch the image border, are surrounded
     by something other than the garment cloth, or have a colour no on-garment embroidery has; pieces lying
     along a prop (non-cloth area connected to the frame edge: hanger, wall) in such a colour are clutter too,
     as are cloth-coloured texture-spill pieces hugging a prop and fragments of a removed prop that reach onto
     the cloth (next to it, in its colour or small and only half surrounded by cloth).
Skipped when the garment fills (almost) the whole frame - close-ups - or in full-coverage mode.

Limitation: embroidery that hangs off the garment edge (tassels, latkans) can be cut off when it has a colour that
no other on-garment embroidery has; a prop lying on the garment in a thread colour that is also used on the
garment is kept.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy import ndimage

from .preprocess import LW, _same_hue


def _ell(k: int):
    k = max(3, int(k) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def main_fabric(model: Dict, emb_small: np.ndarray):
    """Index list (into model['fabric_ids']) of the garment cloth colour and its shades."""
    fids = model["fabric_ids"]
    if not fids:
        return []
    sh, sw = model["shape"]
    lbl = model["lbl"].reshape(sh, sw)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    wc = np.exp(-0.5 * (((xx - sw / 2) / (0.3 * sw)) ** 2 + ((yy - sh / 2) / (0.3 * sh)) ** 2))
    tot_e = max(float(emb_small.sum()), 1.0)
    score = []
    for i, k in enumerate(fids):
        m = (lbl == k) & model["smooth_fab"]
        cshare = float((wc * m).sum() / wc.sum())
        # embroidery lying where this colour is present (presence map is a blurred member mask)
        P = model["presence"][i]
        e = float((P * emb_small).sum() / tot_e)
        score.append(cshare * (0.25 + e))
    best = int(np.argmax(score))
    C = model["centres"]
    out = [best]
    for i in range(len(fids)):
        if i != best and (np.linalg.norm((C[i] - C[best]) * np.array([0.3, 1, 1])) < 10 or _same_hue(C[i], C[best])):
            out.append(i)
    return out


def isolate_garment(lab_n: np.ndarray, model: Dict, raw: np.ndarray, px_mm: float) -> Tuple[np.ndarray, Dict]:
    """Return (raw mask with clutter removed, info dict)."""
    H, W = raw.shape
    info = {"applied": False, "removed": 0, "garmentFrac": 1.0, "silhouette": None}
    if not model.get("fabric_ids") or raw.sum() < 50:
        return raw, info
    sh, sw = model["shape"]
    emb_small = cv2.resize(raw.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    gi = main_fabric(model, emb_small)
    if not gi:
        return raw, info
    lbl = model["lbl"].reshape(sh, sw)
    g_ids = [model["fabric_ids"][i] for i in gi]
    G_small = np.isin(lbl, g_ids)
    G = cv2.resize(G_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    info["garmentColour"] = model["centres"][gi[0]]
    info["garmentColours"] = [model["centres"][i] for i in gi]

    # colour sub-components of the embroidery mask
    from .preprocess import colour_components
    ns, sc = colour_components(lab_n, raw > 0, k=6, seed=5)
    if ns <= 1:
        return raw, info
    flat = sc.ravel()
    area = np.bincount(flat, minlength=ns).astype(np.float64)
    # ring of non-embroidery pixels within ~1.5 mm, attributed to the nearest sub-component
    r = max(3.0, 1.5 * px_mm)
    inv = (raw == 0).astype(np.uint8)
    dist, lab_idx = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # map label index -> sub-component id of that zero pixel
    zy, zx = np.nonzero(inv == 0)
    lut = np.zeros(int(lab_idx.max()) + 1, np.int64)
    # distanceTransformWithLabels numbers the zero pixels in raster order starting at 1
    lut[1:len(zy) + 1] = sc[zy, zx]
    near = lut[lab_idx]
    ring = (inv > 0) & (dist <= r)
    rn = np.bincount(near[ring], minlength=ns).astype(np.float64)
    rg = np.bincount(near[ring & G], minlength=ns).astype(np.float64)
    ring_g = rg / np.maximum(rn, 1)
    # props: non-cloth, non-embroidery areas connected to the frame edge (hanger body, wall, table). An edge/shading
    # piece lying along a prop, in a colour none of the on-cloth work has, belongs to that prop even on the cloth.
    prop_small = (~G_small) & (emb_small < 0.3)
    n_p, cc_p, _, _ = cv2.connectedComponentsWithStats(prop_small.astype(np.uint8), 8)
    edge_ids = np.unique(np.concatenate([cc_p[0], cc_p[-1], cc_p[:, 0], cc_p[:, -1]]))
    edge_ids = edge_ids[edge_ids > 0]
    prop = cv2.resize(np.isin(cc_p, edge_ids).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    rp = np.bincount(near[ring & prop], minlength=ns).astype(np.float64)
    ring_prop = rp / np.maximum(rn, 1)
    # seeds: work clearly stitched on the cloth (mostly cloth around it, not along a prop's edge)
    seeds = (rn >= 3) & (ring_g >= 0.5) & (ring_prop < 0.2) & (area >= 4)
    seeds[0] = False
    if not seeds.any():
        return raw, info

    # garment silhouette at the small scale
    seed_small = cv2.resize(seeds[sc].astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.2
    S = (G_small | seed_small).astype(np.uint8)
    S = cv2.morphologyEx(S, cv2.MORPH_CLOSE, _ell(0.08 * min(sh, sw)))
    S = ndimage.binary_fill_holes(S).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(S, 8)
    keepc = np.nonzero(st[:, cv2.CC_STAT_AREA] >= 0.03 * sh * sw)[0]
    keepc = keepc[keepc > 0]
    S = np.isin(cc, keepc).astype(np.uint8)
    frac = float(S.mean())
    info["garmentFrac"] = frac
    if frac > 0.97 or frac < 0.08:
        return raw, info  # close-up (garment fills the frame) or no clear garment: nothing to isolate
    Sf = cv2.resize(S, (W, H), interpolation=cv2.INTER_LINEAR) > 0
    Sf = cv2.dilate(Sf.astype(np.uint8), _ell(2 * round(3.0 * px_mm) + 1)) > 0
    info["silhouette"] = Sf

    inside = np.bincount(flat, weights=Sf.ravel().astype(np.float64), minlength=ns) / np.maximum(area, 1)
    # border contact
    bmask = np.zeros((H, W), bool)
    bmask[:2], bmask[-2:], bmask[:, :2], bmask[:, -2:] = True, True, True, True
    touch = np.bincount(flat[bmask.ravel()], minlength=ns) > 0
    # colour match with on-garment (seed) embroidery
    labw = (lab_n * LW).reshape(-1, 3)
    mean_c = np.stack([np.bincount(flat, weights=labw[:, c], minlength=ns) for c in range(3)], 1) / np.maximum(area, 1)[:, None]
    # cloth-coloured pieces (texture spill along edges, tone-on-tone work) do not define the thread colours
    gc = np.array([np.asarray(c, np.float64) * LW for c in info["garmentColours"]])
    clothlike = np.sqrt(((mean_c[:, None, :] - gc[None]) ** 2).sum(-1)).min(1) < 10
    seed_ids = np.nonzero(seeds & ~clothlike)[0]
    if len(seed_ids) == 0:
        seed_ids = np.nonzero(seeds)[0]
    sw_area = area[seed_ids]
    big_seed = seed_ids[sw_area >= max(20.0, 0.5 * px_mm * px_mm)]
    if len(big_seed) == 0:
        big_seed = seed_ids
    dmin = np.full(ns, 1e9)
    for i in range(0, len(big_seed), 256):
        sc_ = mean_c[big_seed[i:i + 256]]
        dd = np.sqrt(((mean_c[:, None, :] - sc_[None]) ** 2).sum(-1)).min(1)
        dmin = np.minimum(dmin, dd)
    match = dmin < 14.0
    clutter = ((inside < 0.4) & (touch | (ring_g < 0.2) | ~match)) | ((ring_prop >= 0.4) & ~match)
    # cloth-coloured pieces within ~4 mm of a prop are texture spill of the prop's edge, not tone-on-tone work
    dprop = cv2.distanceTransform((~prop).astype(np.uint8), cv2.DIST_L2, 3)
    dmin_prop = np.full(ns, np.inf)
    np.minimum.at(dmin_prop, flat, dprop.ravel())
    clutter[0] = False
    clutter &= ~seeds
    # ... except cloth-coloured seeds hugging a prop: texture spill along the prop's edge
    clutter |= clothlike & (dmin_prop < 4.0 * px_mm)
    clutter[0] = False
    # fragments of a removed prop that reach onto the cloth (hanger corner, clip edge): next to removed clutter or to
    # the prop / background behind it, in no colour of the on-cloth work, and either in the colour of that clutter
    # or small and only half surrounded by cloth
    nong = (~G) & (raw == 0)
    n_e, cc_e = cv2.connectedComponents(nong.astype(np.uint8), connectivity=8)
    near_lim = max(2.0, 0.5 * px_mm)
    for _ in range(2):
        cm = clutter[sc]
        ext = cm | prop
        hit = np.unique(cc_e[cv2.dilate(ext.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])
        ext |= np.isin(cc_e, hit[hit > 0])
        de = cv2.distanceTransform((~ext).astype(np.uint8), cv2.DIST_L2, 3).ravel()
        dmin_e = np.full(ns, np.inf)
        np.minimum.at(dmin_e, flat, de)
        dcol = np.full(ns, np.inf)
        if cm.any():
            inv_c = (~cm).astype(np.uint8)
            dc, idx_c = cv2.distanceTransformWithLabels(inv_c, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            cy_, cx_ = np.nonzero(inv_c == 0)
            lut_c = np.zeros(int(idx_c.max()) + 1, np.int64)
            lut_c[1:len(cy_) + 1] = sc[cy_, cx_]
            dcf = dc.ravel()
            dmin_c = np.full(ns, np.inf)
            np.minimum.at(dmin_c, flat, dcf)
            sel = np.nonzero((dcf <= dmin_c[flat]) & (flat > 0) & (dcf <= near_lim))[0]
            nb = np.zeros(ns, np.int64)
            nb[flat[sel]] = lut_c[idx_c.ravel()[sel]]
            ok = nb > 0
            dcol[ok] = np.sqrt(((mean_c[ok] - mean_c[nb[ok]]) ** 2).sum(-1))
        add = (~clutter) & ~match & (dmin_e <= near_lim) & (
            (dcol < np.minimum(dmin, 14.0)) | ((area < 4.0 * px_mm * px_mm) & (ring_g < 0.7)))
        add[0] = False
        if not add.any():
            break
        clutter |= add
    out = (raw > 0) & ~clutter[sc]
    info.update({"applied": True, "removed": int((clutter & (area >= 0.5 * px_mm * px_mm)).sum()),
                 "removedFrac": float(1.0 - out.sum() / max(raw.sum(), 1))})
    return out.astype(np.uint8), info
