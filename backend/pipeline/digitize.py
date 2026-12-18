"""Image -> editable embroidery objects  (v3: texture-aware detection, fragment cleanup, detail-preserving vectorisation).

Designed for real phone photos of garment embroidery (kurti necklines, blouse sleeves, borders, phulkari, aari, chikan):
  * preprocess.detect_embroidery separates thread from fabric with a LOCAL fabric-colour model, an illumination field
    (fold shading / uneven light divided out) and a thread-texture cue (stitches = fine oriented ridges; plain or printed
    fabric and fold shading are smooth). Full-coverage work (every dominant colour is textured) keeps all colours.
  * textured thread areas are flattened with mean-shift so each stitched area gets ONE thread colour; fragments smaller
    than thread scale are merged into their neighbours (no more hundreds of specks);
  * the design is split into structural kinds, each digitized differently:
        - thin lines  (chain/stem/kantha outlines, stems, border rows) -> centre-line paths with their own measured width
        - bodies      (petals, buds, leaves, fills)                    -> one fill object per region
        - dots        (sequins / stones / french knots)                -> satin dots; rows of beads -> one bead-row line
  * objects are grouped into garment regions (neckline, border, butti, motif) -> analysis["regions"].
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

from engine.autofix import auto_fix, drop_empty
from engine.autoparams import choose_body, choose_dot, choose_line, fabric_profile
from engine.compile import design_stats, get_stitches
from engine.optimize import auto_entry_exit, optimize_order
from engine.quality import shape_metrics
from engine.stitches import build_geometry

from . import chains
from .analyze import Stages, _data_url, chaikin, classify, decode_image, lab_to_hex, split_lobes, texture_orientation
from .preprocess import LW, detect_embroidery, lab_float, lab_to_bgr
from .regions import find_regions
from .selfcheck import self_check

MAX_SIDE = 1400
MAX_SIDE_HI = 2800      # long side limit when the design is large in mm (see stage 2)
MAX_PIXELS = 3.6e6      # pixel budget for that case (runtime)
TARGET_PX_MM = 7.0      # working resolution aimed for when the photo has the pixels
DEBUG = None  # set to a dict to capture intermediate label maps (diagnosis only)
FAST_ORDER_OBJECTS = 250  # above this, sequencing uses a fast greedy order (engine optimiser is O(n^2) in objects)
MIN_SIDE = 1100  # small crops are upscaled so thin lines keep a few pixels of width
FABRIC_LAB: list = []  # Lab centres of the fabric colours found by the fabric model (last run)


# ============================================================================ colours
def thread_colours(lab_ms: np.ndarray, valid: np.ndarray, max_colors: int, merge_de: float,
                   fabric: Optional[list] = None) -> np.ndarray:
    """Thread palette: k-means (max_colors + 6 clusters) in lightness-weighted CIELAB, then
      1. near-identical clusters (< merge_de) are merged;
      2. blend clusters - small clusters lying on the colour segment between a bigger cluster and the fabric
         (blurred stitch edges) - are absorbed by the thread (its colour is kept) or dropped when nearer the fabric;
      3. while more than max_colors remain, the pair whose merge adds the least variance is merged (Ward);
      4. tiny clusters join their nearest colour unless clearly distinct."""
    ys, xs = np.nonzero(valid)
    pix = lab_ms[ys, xs]
    pix = pix[pix[:, 0] > 9]  # deep shadows between stitches are not a thread colour
    if len(pix) < 50:
        raise ValueError("No embroidery found in the image (try 'Keep whole image' or crop closer).")
    rng = np.random.RandomState(1)
    samp = (pix[rng.choice(len(pix), min(len(pix), 60000), replace=False)] * LW).astype(np.float32)
    K = int(min(max_colors + 6, 20))
    cv2.setRNGSeed(11)
    _, lbl, C = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 4, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=K).astype(float)
    cent, wts, alive = [c.astype(np.float64) for c in C], list(w), [k for k in range(K) if w[k] > 0]
    Fw = [np.asarray(f, np.float64) * LW for f in (fabric or [])]

    def merge(i, j, keep_i=False):
        tot = wts[i] + wts[j]
        if not keep_i:
            cent[i] = (cent[i] * wts[i] + cent[j] * wts[j]) / tot
        wts[i] = tot
        alive.remove(j)

    def nearest_pair():
        A = np.array([cent[k] for k in alive])
        Dm = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)) + np.eye(len(alive)) * 1e9
        i, j = np.unravel_index(np.argmin(Dm), Dm.shape)
        return alive[i], alive[j], float(Dm[i, j])

    # 1. near-identical
    while len(alive) > 1:
        a, b, dmin = nearest_pair()
        if dmin >= merge_de:
            break
        merge(a, b) if wts[a] >= wts[b] else merge(b, a)
    # 2. blends
    total = sum(wts[k] for k in alive)
    changed = True
    while changed and len(alive) > 2:
        changed = False
        for k in sorted(alive, key=lambda k: wts[k]):
            if wts[k] / total > 0.06:
                continue
            # only thread <-> fabric mixtures: a colour between two threads (light pink between pink and white,
            # orange between red and yellow) is usually a real thread
            ends = [(cent[j], j) for j in alive if j != k and wts[j] > wts[k]] + [(f, -1) for f in Fw]
            best = None
            for ia in range(len(ends)):
                for ib in range(ia + 1, len(ends)):
                    (pa, ja), (pb, jb) = ends[ia], ends[ib]
                    if (ja < 0) == (jb < 0):
                        continue
                    v = pb - pa
                    vv = float((v * v).sum())
                    if vv < 15.0 ** 2:
                        continue
                    t = float(((cent[k] - pa) * v).sum() / vv)
                    perp = float(np.linalg.norm(cent[k] - (pa + t * v)))
                    if 0.15 < t < 0.85 and perp < 3.0 + 0.05 * math.sqrt(vv) and (best is None or perp < best[0]):
                        best = (perp, (ja if t < 0.5 else jb), (jb if t < 0.5 else ja))
            if best is not None:
                near, far = best[1], best[2]
                if near < 0:          # mostly fabric: drop (its pixels fall to the fabric at assignment)
                    alive.remove(k)
                else:
                    merge(near, k, keep_i=True)
                changed = True
                break
    # 3. Ward merging down to max_colors
    while len(alive) > max(1, max_colors):
        A = np.array([cent[k] for k in alive])
        Wt = np.array([wts[k] for k in alive])
        D2 = ((A[:, None] - A[None]) ** 2).sum(-1)
        cost = D2 * (Wt[:, None] * Wt[None]) / (Wt[:, None] + Wt[None]) + np.eye(len(alive)) * 1e18
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        a, b = alive[i], alive[j]
        merge(a, b) if wts[a] >= wts[b] else merge(b, a)
    # 4. tiny clusters (sheen, mixed edge pixels) join their nearest colour unless they are a clearly distinct thread
    total = sum(wts[k] for k in alive)
    for k in sorted(alive, key=lambda k: wts[k]):
        if len(alive) <= 1:
            break
        others = [j for j in alive if j != k]
        j = min(others, key=lambda j: np.linalg.norm(cent[j] - cent[k]))
        dist = float(np.linalg.norm(cent[j] - cent[k]))
        if wts[k] / total < 0.004 or (wts[k] / total < 0.012 and dist < 22):
            merge(j, k)
    alive.sort(key=lambda k: -wts[k])
    return np.array([cent[k] / LW for k in alive], np.float32)


def assign_labels(lab: np.ndarray, mask: np.ndarray, centers: np.ndarray, fabric: Optional[list] = None,
                  keep: Optional[np.ndarray] = None) -> np.ndarray:
    """Nearest thread colour per mask pixel. With `fabric` colours given, a pixel nearer to a fabric colour than to
    every thread colour (thread/fabric blend at a stitch edge, cloth showing between stitches) is left unlabelled,
    except where `keep` is set (tone-on-tone work, which is fabric-coloured by definition)."""
    H, W = mask.shape
    out = np.full((H, W), 255, np.uint8)
    ys, xs = np.nonzero(mask)
    p = lab[ys, xs] * LW
    best = np.zeros(len(p), np.uint8)
    bd = np.full(len(p), np.inf, np.float32)
    for k, c in enumerate(centers):
        d = ((p - c * LW) ** 2).sum(1)
        m = d < bd
        bd[m] = d[m]
        best[m] = k
    if fabric:
        fd = np.full(len(p), np.inf, np.float32)
        for f in fabric:
            fd = np.minimum(fd, ((p - np.asarray(f, np.float32) * LW) ** 2).sum(1))
        drop = fd < bd
        if keep is not None:
            drop &= ~keep[ys, xs]
        best[drop] = 255
    out[ys, xs] = best
    return out


def _votes(L: np.ndarray, K: int, allowed: np.ndarray, ksize: int) -> Tuple[np.ndarray, np.ndarray]:
    """Majority label in a ksize window among `allowed` pixels. Returns (best label, best vote count)."""
    best = np.zeros(L.shape, np.uint8)
    bv = np.zeros(L.shape, np.float32)
    for k in range(K):
        v = cv2.boxFilter(((L == k) & allowed).astype(np.float32), -1, (ksize, ksize), normalize=False)
        m = v > bv
        bv[m] = v[m]
        best[m] = k
    return best, bv


def clean_labels(L: np.ndarray, K: int, px_mm: float, a_frag: float, a_speck: float) -> Tuple[np.ndarray, Dict]:
    """Remove colour fragmentation: majority filter, then every same-colour fragment smaller than thread scale is merged
    into the neighbouring colour it touches most; isolated specks are dropped."""
    fg = L != 255
    k1 = max(3, int(round(0.4 * px_mm)) | 1)
    best, bv = _votes(L, K, fg, k1)
    # majority filter for NOISE only: a pixel is relabelled when its own colour is a small minority in the window.
    # A pure majority filter erodes 1-3 px thread lines (satin ribs, ladder bars, outline runs) into broken bits
    # that the fragment rule below then deletes; a line pixel always has >= k1 own votes along the line.
    # Structures thinner than ~0.65 mm are thread texture / satin sheen (single strands, highlight ridges): those still
    # get the plain majority vote. Wider lines are design elements and are only touched where they are noise.
    own = np.zeros(L.shape, np.float32)
    tex = np.zeros(L.shape, bool)
    d_tex = int(round(0.65 * px_mm))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_tex, d_tex)) if d_tex >= 2 else None
    for k in range(K):
        mk = (L == k) & fg
        if mk.any():
            own[mk] = cv2.boxFilter(mk.astype(np.float32), -1, (k1, k1), normalize=False)[mk]
            if ker is not None:
                tex |= mk & (cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, ker) == 0)
    L = np.where(fg & (bv > 0) & ((own < k1) | tex), best, L).astype(np.uint8)
    small = np.zeros(L.shape, bool)
    n_frag = 0
    w_thread = max(2.0, 0.55 * px_mm)  # narrower than ~0.55 mm: a blend fringe along a colour edge or a sheen ridge
    n_kept = 0
    for k in range(K):
        n, cc, st, _ = cv2.connectedComponentsWithStats((L == k).astype(np.uint8), 8)
        if n <= 1:
            continue
        area = st[:, cv2.CC_STAT_AREA]
        lut = area < a_frag
        lut[0] = False
        if lut.any():
            # Thread-scale STRUCTURE is not noise: a satin rib of a petal, a ladder bar, a dash of a running outline is
            # small in area but long and thin and in its own colour. Noise is small in every direction. Keep the
            # elongated pieces (sheen streaks among them are judged later by merge_shades' local-dominance test).
            ys, xs = np.nonzero(cc)
            ids = cc[ys, xs]
            a = np.maximum(area.astype(float), 1.0)
            xs_f, ys_f = xs.astype(float), ys.astype(float)
            mx, my = np.bincount(ids, xs_f, n) / a, np.bincount(ids, ys_f, n) / a
            sxx = np.bincount(ids, xs_f * xs_f, n) / a - mx * mx
            syy = np.bincount(ids, ys_f * ys_f, n) / a - my * my
            sxy = np.bincount(ids, xs_f * ys_f, n) / a - mx * my
            half_tr = (sxx + syy) / 2
            disc = np.sqrt(np.maximum(half_tr * half_tr - (sxx * syy - sxy * sxy), 0))
            l1, l2 = half_tr + disc, np.maximum(half_tr - disc, 1.0 / 12)
            length = np.sqrt(12 * np.maximum(l1, 1.0 / 12))
            thread_like = (np.sqrt(l1 / l2) >= 2.2) & (length >= 1.5 * px_mm) & (area / length >= w_thread)
            n_kept += int((lut & thread_like).sum())
            lut &= ~thread_like
        n_frag += int(lut.sum())
        small |= lut[cc]
    good = fg & ~small
    absorbed = 0
    for _ in range(6):
        if not small.any():
            break
        best, bv = _votes(L, K, good, 3)
        upd = small & (bv > 0)
        if not upd.any():
            break
        L[upd] = best[upd]
        absorbed += int(upd.sum())
        small &= ~upd
        good |= upd
    # leftovers: isolated fragments. Keep the ones big enough to be a dot / knot, drop specks.
    dropped = 0
    if small.any():
        n, cc, st, _ = cv2.connectedComponentsWithStats(small.astype(np.uint8), 8)
        lut = st[:, cv2.CC_STAT_AREA] < a_speck
        lut[0] = False
        drop = lut[cc]
        dropped = int(lut.sum())
        L[drop] = 255
    return L, {"fragments": n_frag, "absorbedPx": absorbed, "specks": dropped, "threadPiecesKept": n_kept}


def merge_shades(L: np.ndarray, K: int, centers: np.ndarray, px_mm: float) -> int:
    """Sheen and shading split one thread area (zari, beads, satin) into highlight / mid-tone / shadow labels. A component
    of colour i that is mostly enclosed by colour j is relabelled j when i is a shade of j (same hue, small patch) or an
    achromatic highlight/shadow (small patch). Returns the number of relabelled components."""
    C = np.asarray(centers, float)
    chroma = np.hypot(C[:, 1], C[:, 2])
    hue = np.degrees(np.arctan2(C[:, 2], C[:, 1]))
    same = np.zeros((K, K), bool)
    close = np.zeros((K, K), bool)
    achrom = np.zeros((K, K), bool)
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            dh = abs((hue[i] - hue[j] + 180) % 360 - 180)
            de = np.linalg.norm((C[i] - C[j]) * LW)
            same[i, j] = chroma[i] > 10 and chroma[j] > 10 and dh < 25 and de < 30
            # a sheen highlight is a moderate shift; dark red vs pink vs light pink are separate threads
            close[i, j] = same[i, j] and de < 16
            achrom[i, j] = chroma[i] < 14 and abs(C[i, 0] - C[j, 0]) > 8
    lim_same, lim_ach, lim_tiny = 8.0 * px_mm * px_mm, 3.0 * px_mm * px_mm, 2.0 * px_mm * px_mm
    thin_px = 0.55 * px_mm  # sheen stripes on satin/floss are narrower than ~1 mm (max half-width 0.55 mm)
    changed = 0
    for _ in range(3):
        sizes = np.bincount(L[L != 255].ravel(), minlength=K)
        for i in np.argsort(sizes):  # smaller colours are absorbed into larger ones
            Mi = (L == i).astype(np.uint8)
            n, cc, st, _ = cv2.connectedComponentsWithStats(Mi, 8)
            if n <= 1:
                continue
            dt_ = cv2.distanceTransform(Mi, cv2.DIST_L2, 3)
            sel = Mi > 0
            dmax = np.zeros(n, np.float32)
            np.maximum.at(dmax, cc[sel], dt_[sel])
            ccd = cv2.dilate(cc.astype(np.float32), np.ones((3, 3), np.uint8))
            ring = (ccd > 0) & (Mi == 0)
            comp = ccd[ring].astype(np.int64)
            nl = L[ring].astype(np.int64)
            nl[nl == 255] = K
            hist = np.bincount(comp * (K + 1) + nl, minlength=n * (K + 1)).reshape(n, K + 1)
            tot = np.maximum(hist.sum(1), 1)
            best = hist[:, :K].argmax(1)
            frac = hist[np.arange(n), best] / tot
            area = st[:, 4]
            bigger = sizes[best] > sizes[i]
            ok = (frac > 0.6) & ((same[i, best] & (area < lim_tiny))
                                 | (close[i, best] & ((area < lim_same) | ((dmax <= thin_px) & bigger)))
                                 | (achrom[i, best] & (area < lim_ach)))
            ok[0] = False
            # Local-dominance veto (sheen vs a real lighter/darker thread): a sheen highlight is a minority streak
            # inside its base colour; a ribbed pink petal inside a dark-red border is cut by its ribs into small
            # strips, but within ~3 mm pink + its same-side shades are the MAJORITY. Such pieces are kept, so the
            # strips -> ribs -> whole flower cascade into the dark red no longer happens.
            cand = np.nonzero(ok & ~(achrom[i, best] & ~same[i, best]) & (area >= lim_tiny))[0]
            if len(cand):
                fam_cache: Dict[tuple, np.ndarray] = {}
                win = max(3, int(round(3.0 * px_mm)) * 2 + 1)
                lab_sum = None
                for c in cand:
                    j = int(best[c])
                    side = np.sign(C[i, 0] - C[j, 0])
                    members = tuple(k for k in range(K) if k != j and (k == i or (same[i, k] and np.sign(C[k, 0] - C[j, 0]) == side)))
                    if members not in fam_cache:
                        fam_cache[members] = cv2.boxFilter(np.isin(L, members).astype(np.float32), -1, (win, win),
                                                           normalize=True, borderType=cv2.BORDER_REFLECT)
                    F = fam_cache[members]
                    if lab_sum is None:
                        lab_sum = {}
                    if members not in lab_sum:
                        lab_sum[members] = np.bincount(cc[sel], weights=F[sel], minlength=n)
                    if lab_sum[members][c] / max(area[c], 1) >= 0.5:
                        ok[c] = False
            if ok.any():
                lut = np.where(ok, best, i).astype(np.uint8)
                m = Mi > 0
                L[m] = lut[cc[m]]
                changed += int(ok.sum())
    return changed


def _lin_chromaticity(C: np.ndarray) -> np.ndarray:
    """Lab centres -> chromaticity r,g,b / (r+g+b) of LINEAR RGB. Shading (relief, the lit and the shadow side of raised
    satin, grooves between petals) scales linear RGB, so it keeps this chromaticity; a different thread or a tint
    (pink = red + white) changes it."""
    rgb = cv2.cvtColor(np.asarray(C, np.float32).reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(-1, 3).astype(np.float64)
    rgb = np.clip(rgb, 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) + 1e-4
    return lin / lin.sum(1, keepdims=True)


def merge_shade_families(L: np.ndarray, centers: np.ndarray, px_mm: float, max_colors: int) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """One thread photographed under relief lighting shows up as 2-4 colour clusters: the lit and the shadow half of a
    satin leaf, light petal tips and dark grooves, a twisted outline alternating light/dark every stitch. Digitizers
    use ONE thread for all of them. Two labels are a shade family when
      * colour: same hue, a shading-invariant chromaticity (linear RGB) within 0.13, chroma ratio 0.5..1.9 and lightness
        within 32 (a tint such as pink next to dark red, or cream next to olive, fails), and
      * space: they are interleaved - most of the smaller label lies within ~1.2 mm of the other, and a fair share of
        the larger one lies within ~1.2 mm of the smaller (shading runs through every leaf/petal/line of the thread;
        two separate threads meet only along their common border).
    Families are merged (union-find); afterwards, if more than max_colors remain, the closest pair (Ward) is merged.
    Returns (relabelled L, new centres, families as lists of old label ids)."""
    C = np.asarray(centers, np.float64)
    K = len(C)
    if K < 2:
        return L, np.asarray(centers, np.float32), [[k] for k in range(K)]
    cnt = np.bincount(L[L != 255].ravel(), minlength=K)[:K].astype(np.float64)
    chroma = np.hypot(C[:, 1], C[:, 2])
    hue = np.degrees(np.arctan2(C[:, 2], C[:, 1]))
    chrom = _lin_chromaticity(C)
    R = max(2, int(round(1.2 * px_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))
    near = np.zeros((K, K))  # near[i, j] = fraction of label j's pixels within R of label i
    for i in range(K):
        if cnt[i] == 0:
            continue
        Di = cv2.dilate((L == i).astype(np.uint8), ker) > 0
        hits = np.bincount(L[Di & (L != 255)].ravel(), minlength=K)[:K]
        near[i] = hits / np.maximum(cnt, 1)
    parent = list(range(K))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            if cnt[i] == 0 or cnt[j] == 0 or chroma[i] < 6 or chroma[j] < 6:
                continue
            dh = abs((hue[i] - hue[j] + 180) % 360 - 180)
            dchr = float(np.linalg.norm(chrom[i] - chrom[j]))
            cr = chroma[i] / chroma[j]
            dl = abs(C[i, 0] - C[j, 0])
            if dh > 15 or dchr > 0.13 or not (0.5 < cr < 1.9) or dl > 32:
                continue
            s, b = (i, j) if cnt[i] <= cnt[j] else (j, i)
            if near[b, s] >= 0.55 and near[s, b] >= 0.12:
                pairs.append((dchr + dl / 200.0, i, j))
    for _, i, j in sorted(pairs):
        parent[find(i)] = find(j)
    fam: Dict[int, List[int]] = {}
    for k in range(K):
        fam.setdefault(find(k), []).append(k)
    groups = sorted(fam.values(), key=lambda g: -cnt[g].sum())
    # Ward reduction to max_colors on the merged families
    cen = [np.average(C[g], axis=0, weights=np.maximum(cnt[g], 1)) for g in groups]
    wts = [float(cnt[g].sum()) for g in groups]
    while len(groups) > max(1, max_colors):
        A = np.array(cen) * LW
        Wt = np.array(wts)
        D2 = ((A[:, None] - A[None]) ** 2).sum(-1)
        cost = D2 * (Wt[:, None] * Wt[None]) / np.maximum(Wt[:, None] + Wt[None], 1) + np.eye(len(groups)) * 1e18
        a, b = np.unravel_index(np.argmin(cost), cost.shape)
        a, b = (a, b) if wts[a] >= wts[b] else (b, a)
        tot = max(wts[a] + wts[b], 1)
        cen[a] = (cen[a] * wts[a] + cen[b] * wts[b]) / tot
        wts[a] = tot
        groups[a] = groups[a] + groups[b]
        del groups[b], cen[b], wts[b]
    lut = np.full(256, 255, np.uint8)
    for n, g in enumerate(groups):
        lut[g] = n
    return lut[L], np.array(cen, np.float32), groups


def unmix_blends(L: np.ndarray, K: int, centers: np.ndarray, fabric_cols: list, px_mm: float) -> int:
    """Edge pixels of a thread are a blend of thread and fabric colour (blur, fuzz, translucent net). If a label's colour
    lies on the segment fabric -> another thread colour j, its pixels next to j are given to j (mostly thread) or to the
    fabric (mostly fabric). Blend-coloured areas away from j stay (they may be a real mid-tone thread)."""
    if not fabric_cols or K < 2:
        return 0
    C = np.asarray(centers, float) * LW
    Fs = [np.asarray(f, float) * LW for f in fabric_cols]
    changed = 0
    r = max(3, int(round(0.35 * px_mm)) | 1)
    for k in range(K):
        best = None
        for F in Fs:
            for j in range(K):
                if j == k:
                    continue
                v = C[j] - F
                vv = float((v * v).sum())
                if vv < 400:  # thread j must differ clearly from the fabric
                    continue
                a = float(((C[k] - F) * v).sum() / vv)
                perp = float(np.linalg.norm(C[k] - (F + a * v)))
                if 0.12 < a < 0.88 and perp < 7 + 0.1 * math.sqrt(vv) and (best is None or perp < best[0]):
                    best = (perp, j, a)
        if best is None:
            continue
        _, j, a = best
        mk = L == k
        near = cv2.dilate((L == j).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0
        rim = mk & near
        if rim.any():
            L[rim] = j if a >= 0.5 else 255
            changed += int(rim.sum())
    return changed


# ============================================================================ skeleton -> polylines
_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _drop_spurs(adj: Dict[Tuple[int, int], List[Tuple[int, int]]], spur_px: float) -> None:
    """Delete skeleton side branches that run from a free end to a junction and are shorter than spur_px (bumps of a
    ragged hand-stitched edge). Free-standing segments and long branches stay."""
    for _ in range(2):
        changed = False
        for e in [p for p in adj if len(adj[p]) == 1]:
            if e not in adj or len(adj[e]) != 1:
                continue
            chain, prev, cur = [e], None, e
            spur = False
            while len(chain) <= spur_px:
                nxt = [q for q in adj[cur] if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                if len(adj[cur]) >= 3:
                    spur = True
                    break
                if len(adj[cur]) == 1:
                    break
                chain.append(cur)
            if spur:
                for q in chain:
                    for r in adj.pop(q, []):
                        if r in adj and q in adj[r]:
                            adj[r].remove(q)
                changed = True
        if not changed:
            break


def _smooth_path(p: np.ndarray, k: int) -> np.ndarray:
    """Moving average over 2k+1 skeleton pixels (removes the pixel staircase); ends stay fixed, loops wrap."""
    if k < 1 or len(p) < 2 * k + 3:
        return p
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    closed = np.linalg.norm(p[0] - p[-1]) < 1.5
    if closed:
        pad = np.vstack([p[-k - 1:-1], p, p[1:k + 1]])
    else:
        pad = np.vstack([np.repeat(p[:1], k, 0), p, np.repeat(p[-1:], k, 0)])
    q = np.column_stack([np.convolve(pad[:, 0], ker, "valid"), np.convolve(pad[:, 1], ker, "valid")])
    if not closed:
        q[0], q[-1] = p[0], p[-1]
    return q


def trace_skeleton(mask: np.ndarray, min_len_px: float = 20, join_gap_px: float = 9, spur_px: float = 0,
                   smooth_px: int = 0) -> List[np.ndarray]:
    """Skeletonize a line mask and decompose it into smooth polylines (x, y). Paths continue straight
    through junctions; short gaps between collinear pieces (dashed running stitches) are bridged.
    spur_px > 0 removes edge spurs first; smooth_px > 0 smooths each path before simplification."""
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
    if spur_px > 0:
        _drop_spurs(adj, spur_px)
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
        p = _smooth_path(p, int(smooth_px))
        ap = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 1.0 if not smooth_px else 0.6, False).reshape(-1, 2).astype(float)
        if len(ap) >= 2:
            out.append(ap)
    return out


def _end_tangent(p: np.ndarray, at_end: bool, arc: float) -> np.ndarray:
    """Outward unit direction at one end of a polyline, measured over `arc` px of its length (robust to sparse points)."""
    pts = p[::-1] if at_end else p
    acc, q = 0.0, pts[min(1, len(pts) - 1)]
    for a, b in zip(pts, pts[1:]):
        acc += float(np.hypot(*(b - a)))
        q = b
        if acc >= arc:
            break
    v = pts[0] - q
    return v / (np.linalg.norm(v) + 1e-9)


def join_line_paths(paths: List[np.ndarray], widths: List[float], other: np.ndarray, px_mm: float,
                    free_gap_mm: float = 1.5, cover_gap_mm: float = 6.0) -> Tuple[List[np.ndarray], List[float], int, List[List[np.ndarray]]]:
    """Re-join the pieces of one thread's lines (pixel coordinates).

    A stitched line is continuous; in a photo it breaks where another element covers it (a leaf over a stem, a flower over
    a vine), where shine or a loose stitch hides a few millimetres, or where the colour segmentation drops a pixel run.
    Two piece ends are joined when the gap continues both ends' directions (<= 35 deg each, ends facing each other within
    50 deg), the pieces have similar widths (ratio <= 1.8), and the gap is either short (<= free_gap, and <= 2.5 x width)
    or mostly (>= 60 %) covered by other embroidery (`other` mask), up to cover_gap. The bridge is a cubic curve that keeps
    both tangents, so a curve stays a curve. Cheapest joins first; each end is joined at most once.
    Returns (paths, widths, number of joins, bridges per path) - the bridges are hidden parts of the line, so they must
    not decide whether the line is sewn under or over the fills (see set_layers)."""
    H, W = other.shape
    paths = [np.asarray(p, float) for p in paths]
    widths = list(widths)
    alive = [True] * len(paths)
    bridges: List[List[np.ndarray]] = [[] for _ in paths]
    cos35, cos50 = math.cos(math.radians(35)), math.cos(math.radians(50))
    joins = 0

    def length(p):
        return float(np.hypot(*np.diff(p, axis=0).T).sum())

    def covered(a, b):
        n = max(int(np.hypot(*(b - a))), 2)
        t = np.linspace(0.15, 0.85, n)[:, None]
        q = a + (b - a) * t
        xi = np.clip(np.round(q[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(q[:, 1]).astype(int), 0, H - 1)
        return float(other[yi, xi].mean())

    while True:
        idx = [i for i in range(len(paths)) if alive[i] and len(paths[i]) >= 2]
        if len(idx) < 2:
            break
        E = []  # (path, at_end, point, outward tangent)
        for i in idx:
            arc = max(1.5 * px_mm, 3.0 * widths[i])
            E.append((i, False, paths[i][0], _end_tangent(paths[i], False, arc)))
            E.append((i, True, paths[i][-1], _end_tangent(paths[i], True, arc)))
        P = np.array([e[2] for e in E])
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        best = None
        for a, b in zip(*np.nonzero(np.triu(D <= cover_gap_mm * px_mm, 1))):
            ia, fa, qa, da = E[a]
            ib, fb, qb, db = E[b]
            if ia == ib:
                continue
            wa, wb = max(widths[ia], 1.0), max(widths[ib], 1.0)
            if max(wa, wb) / min(wa, wb) > 1.8:
                continue
            g = qb - qa
            gl = float(np.linalg.norm(g))
            if gl < 1e-6:
                ca = cb = 1.0
            else:
                u = g / gl
                ca, cb = float(da @ u), float(-(db @ u))
            if gl > 0.5 * px_mm and (ca < cos35 or cb < cos35):
                continue
            if float(-(da @ db)) < cos50:
                continue
            limit_free = min(free_gap_mm * px_mm, max(2.5 * max(wa, wb), 0.8 * px_mm))
            if gl > limit_free and covered(qa, qb) < 0.6:
                continue
            cost = gl * (1.0 + (2.0 - ca - cb))
            if best is None or cost < best[0]:
                best = (cost, ia, fa, ib, fb, gl)
        if best is None:
            break
        _, ia, fa, ib, fb, gl = best
        a_ = paths[ia] if fa else paths[ia][::-1]  # a_ ends at the joined end
        b_ = paths[ib] if not fb else paths[ib][::-1]  # b_ starts at the joined end
        p0, p3 = a_[-1], b_[0]
        ta = _end_tangent(a_, True, max(1.5 * px_mm, 3.0 * widths[ia]))
        tb = _end_tangent(b_, False, max(1.5 * px_mm, 3.0 * widths[ib]))
        bridge = []
        if gl > 1.0:
            t = np.linspace(0, 1, max(3, int(gl / max(px_mm * 0.5, 1)) + 2))[1:-1, None]
            c1, c2 = p0 + ta * gl / 3, p3 + tb * gl / 3
            bridge = [((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * (t ** 2) * c2 + (t ** 3) * p3]
        la, lb = length(paths[ia]), length(paths[ib])
        paths[ia] = np.vstack([a_] + bridge + [b_])
        widths[ia] = (widths[ia] * la + widths[ib] * lb) / max(la + lb, 1e-6)
        bridges[ia] = bridges[ia] + [np.vstack([p0[None]] + bridge + [p3[None]])] + bridges[ib]
        alive[ib] = False
        joins += 1
    keep = [i for i in range(len(paths)) if alive[i]]
    return [paths[i] for i in keep], [widths[i] for i in keep], joins, [bridges[i] for i in keep]




# ============================================================================ structure: dots / bead rows / lines / bodies
def _disk(d: int):
    d = max(1, int(d))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def find_dots(L: np.ndarray, K: int, px_mm: float, a_speck: float):
    """Small, round, isolated blobs: sequins, stones, beads, french knots."""
    fgm = (L != 255).astype(np.uint8)
    n, cc, st, cen = cv2.connectedComponentsWithStats(fgm, 8)
    a, w, h = st[:, 4].astype(float), st[:, 2].astype(float), st[:, 3].astype(float)
    dot_max = max(30.0, (3.6 * px_mm) ** 2 * math.pi / 4)  # up to ~3.6 mm across
    ok = (a >= max(a_speck, 6)) & (a <= dot_max) & (np.maximum(w, h) <= 1.5 * np.minimum(w, h) + 2) & (a >= 0.5 * w * h)
    ok[0] = False
    dots = []
    for i in np.nonzero(ok)[0]:
        x, y, bw, bh, ar = st[i]
        ks = L[y:y + bh, x:x + bw][cc[y:y + bh, x:x + bw] == i]
        dots.append({"cx": float(cen[i][0]), "cy": float(cen[i][1]), "r": max(math.sqrt(ar / math.pi), 1.0),
                     "k": int(np.bincount(ks, minlength=K).argmax()), "area": int(ar)})
    return dots, ok[cc]


def bead_rows(dots: List[dict], px_mm: float, shape) -> Tuple[List[dict], List[dict]]:
    """Beads / pearls / stones set closely in a row -> ONE bead-row path instead of dozens of separate dots (each separate
    dot costs a jump). Returns (rows, remaining dots)."""
    if len(dots) < 4:
        return [], dots
    from scipy.spatial import cKDTree
    P = np.array([[d["cx"], d["cy"]] for d in dots])
    R = np.array([d["r"] for d in dots])
    pairs = cKDTree(P).query_pairs(r=float(R.max() * 2 * 1.8))
    parent = list(range(len(dots)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for i, j in pairs:
        gap = float(np.hypot(*(P[i] - P[j]))) - R[i] - R[j]
        if gap <= 1.2 * max(R[i], R[j]) and max(R[i], R[j]) / min(R[i], R[j]) < 1.7:
            parent[find(i)] = find(j)
            links.append((i, j))
    groups: Dict[int, List[int]] = {}
    for i in range(len(dots)):
        groups.setdefault(find(i), []).append(i)
    rows, used = [], set()
    H, W = shape
    for g in groups.values():
        if len(g) < 4:
            continue
        gs = set(g)
        x0, y0 = P[g].min(0) - R[g].max() * 2 - 2
        x1, y1 = P[g].max(0) + R[g].max() * 2 + 2
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1) + 1, W), min(int(y1) + 1, H)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for i in g:
            cv2.circle(m, (int(round(P[i][0] - x0)), int(round(P[i][1] - y0))), int(round(R[i])), 1, -1)
        for i, j in links:
            if i in gs:
                cv2.line(m, (int(round(P[i][0] - x0)), int(round(P[i][1] - y0))), (int(round(P[j][0] - x0)), int(round(P[j][1] - y0))), 1,
                         max(1, int(round(min(R[i], R[j])))))
        paths = trace_skeleton(m, min_len_px=float(np.median(R[g])) * 3, join_gap_px=float(np.median(R[g])) * 2)
        tot = sum(float(np.hypot(*np.diff(p, axis=0).T).sum()) for p in paths)
        if not paths or tot < 0.5 * len(g) * 2 * float(np.median(R[g])):
            continue  # a clump, not a row
        k = Counter(dots[i]["k"] for i in g).most_common(1)[0][0]
        for p in paths:
            rows.append({"pts": p + np.array([x0, y0]), "width": 2 * float(np.median(R[g])), "k": k, "n": len(g)})
        used |= gs
    return rows, [d for i, d in enumerate(dots) if i not in used]


_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # N, NE, E, SE, S, SW, W, NW


def _ring(sk: np.ndarray):
    P = np.pad(sk.astype(np.uint8), 1)
    H, W = sk.shape
    return [P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in _RING]


def _prune_spurs(sk: np.ndarray, n: int) -> np.ndarray:
    """Remove skeleton end pixels n times: side spurs shorter than n (ragged edges of a hand-stitched line) vanish."""
    sk = sk.copy()
    k = np.ones((3, 3), np.float32)
    for _ in range(max(0, int(n))):
        nb = cv2.filter2D(sk.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT) - sk
        ends = sk & (nb <= 1)
        if not ends.any():
            break
        sk &= ~ends
    return sk


def _fill_pinholes(m: np.ndarray, max_area: float) -> np.ndarray:
    """Fill holes smaller than max_area px (gaps between stitches inside a line): they turn a line's skeleton into loops."""
    m = m > 0
    holes = ndimage.binary_fill_holes(m) & ~m
    if not holes.any():
        return m
    n, cc, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 4)
    small = st[:, 4] <= max_area
    small[0] = False
    return m | small[cc]


def skeleton_junctions(sk: np.ndarray, cc: np.ndarray, n: int, spur: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per component of `cc`: (number of real branch points, pruned skeleton length). A branch point has a crossing
    number >= 3 (three separate arms) after spurs shorter than `spur` px are pruned; touching branch pixels count once.
    (Counting pixels with >= 3 skeleton neighbours also fires on every diagonal staircase step of a plain line.)"""
    sp = _prune_spurs(sk, spur)
    ring = _ring(sp)
    trans = np.zeros(sk.shape, np.uint8)
    for i in range(8):
        trans += ((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.uint8)
    bp = sp & (trans >= 3)
    length = np.bincount(cc[sp], minlength=n).astype(float)
    if not bp.any():
        return np.zeros(n), length
    nb_, bl = cv2.connectedComponents(cv2.dilate(bp.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    ys, xs = np.nonzero(bp)
    pairs = np.unique(np.stack([bl[ys, xs], cc[ys, xs]], 1), axis=0)
    return np.bincount(pairs[:, 1], minlength=n).astype(float), length


def split_lines(L: np.ndarray, K: int, px_mm: float, detail: float):
    """Per thread colour: parts narrower than D (morphological opening) that are long and not webby are LINES;
    everything else is BODY. Very thin slivers along other colours (shading fringes) are given back to the neighbours."""
    D = max(3, int(round((1.5 + 0.6 * (1 - detail)) * px_mm)) | 1)
    w_min = max(1.6, 0.3 * px_mm)  # thinner than ~0.3 mm: an edge fringe, not a thread line
    spur = max(3, int(round(1.0 * px_mm)))  # skeleton side-spurs shorter than ~1 mm are edge raggedness
    lines = np.full(L.shape, 255, np.uint8)
    body = np.full(L.shape, 255, np.uint8)
    fringe = np.zeros(L.shape, bool)
    ell = _disk(D)
    k3 = np.ones((3, 3), np.uint8)
    for k in range(K):
        Mk = (L == k).astype(np.uint8)
        if Mk.sum() < 10:
            continue
        op = cv2.morphologyEx(Mk, cv2.MORPH_OPEN, ell)
        bk = Mk & cv2.dilate(op, k3)  # opening clips convex corners: give the boundary back to the body
        thin = (Mk & (1 - bk)).astype(np.uint8)
        acc = np.zeros(L.shape, bool)
        if thin.any():
            n, cc, st, _ = cv2.connectedComponentsWithStats(thin, 8)
            sk = skeletonize(_fill_pinholes(thin, 1.0 * px_mm * px_mm))
            sk_len = np.bincount(cc[sk], minlength=n).astype(float)
            # length / width / branch points from the skeleton with edge spurs pruned (a ragged 1 mm line otherwise
            # measures as a web of hundreds of junctions and half its real width)
            junc, plen = skeleton_junctions(sk, cc, n, spur)
            length = np.minimum(sk_len, np.where(plen > 0, plen + 2 * spur, sk_len))
            area = st[:, 4].astype(float)
            width = area / np.maximum(length, 1)
            is_line = (length >= np.maximum(3 * width, 2.0 * px_mm)) & (junc <= np.maximum(2, length / (4.0 * px_mm))) & (width >= w_min)
            is_line[0] = False
            is_fringe = (width < w_min) & (area < 40 * px_mm)
            is_fringe[0] = False
            acc = is_line[cc] & (thin > 0)
            fringe |= is_fringe[cc] & (thin > 0)
        # whole components that are mostly thin and long (a chain-stitch line with a few bulges) are ONE line
        n2, c2, s2, _ = cv2.connectedComponentsWithStats(Mk, 8)
        if n2 > 1:
            body_frac = np.bincount(c2[bk > 0], minlength=n2) / np.maximum(s2[:, 4], 1)
            # (up to 60 % 'body': a comb / ladder / fern-stitch piece keeps small blobs where its strokes meet)
            cand = np.nonzero((body_frac > 0) & (body_frac < 0.6) & (s2[:, 4] >= 3 * px_mm))[0]
            cand = cand[cand > 0]
            if len(cand):
                sk2 = skeletonize(_fill_pinholes(np.isin(c2, cand), 1.0 * px_mm * px_mm))
                L2r = np.bincount(c2[sk2], minlength=n2).astype(float)
                j2, pl2 = skeleton_junctions(sk2, c2, n2, spur)
                L2 = np.minimum(L2r, np.where(pl2 > 0, pl2 + 2 * spur, L2r))
                w2 = s2[:, 4] / np.maximum(L2, 1)
                whole = np.zeros(n2, bool)
                bf = body_frac[cand]
                # a chain-stitch line with a few bulges ...
                one_line = (bf < 0.3) & (j2[cand] <= np.maximum(2, L2[cand] / (4.0 * px_mm)))
                # ... or a NETWORK of thin strokes (comb, ladder, fern / fly stitch): thin on average (<= 0.45 D, ~0.7 mm)
                # with many branch points. A fill is never that thin for its skeleton length.
                network = (w2[cand] <= 0.45 * D) & (j2[cand] <= np.maximum(2, L2[cand] / (1.5 * px_mm)))
                whole[cand] = (L2[cand] >= 5 * w2[cand]) & (w2[cand] <= D) & (one_line | network)
                acc |= whole[c2] & (Mk > 0)
        lines[acc] = k
        body[(Mk > 0) & ~acc] = k
    if fringe.any():
        body[fringe] = 255
        allowed = body != 255
        best, bv = _votes(body, K, allowed, 5)
        upd = fringe & (bv > 0)
        body[upd] = best[upd]
    return lines, body, D


def split_necks(mask: np.ndarray, min_area_px: float, px_mm: float) -> Optional[List[np.ndarray]]:
    """Lobes of one thread colour that touch through a narrow neck - leaves meeting at a stem node, a bud against a
    leaf, petals of a bud - are separate embroidery objects. Distance-transform watershed from the lobe centres, then
    neighbouring lobes are merged again unless the neck between them is narrower than 0.65 x the smaller lobe (an
    even-width band or a band junction has no such neck and stays one object). Returns masks or None."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    m = mask > 0
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dts = cv2.GaussianBlur(dt, (0, 0), max(1.0, 0.25 * px_mm))
    peaks = peak_local_max(dts, min_distance=max(3, int(round(1.2 * px_mm))), threshold_abs=0.9 * px_mm,
                           labels=m.astype(np.int32), exclude_border=False)
    if len(peaks) < 2 or len(peaks) > 60:
        return None
    markers = np.zeros(m.shape, np.int32)
    for i, (y, x) in enumerate(peaks):
        markers[y, x] = i + 1
    lab = watershed(-dts, markers, mask=m)
    n = len(peaks) + 1
    rmax = np.zeros(n)
    np.maximum.at(rmax, lab[m], dt[m])
    area = np.bincount(lab[m], minlength=n).astype(float)
    neck: Dict[Tuple[int, int], float] = {}
    for A, B, dA, dB in ((lab[:, :-1], lab[:, 1:], dt[:, :-1], dt[:, 1:]), (lab[:-1], lab[1:], dt[:-1], dt[1:])):
        sel = (A != B) & (A > 0) & (B > 0)
        if not sel.any():
            continue
        a, b, v = np.minimum(A[sel], B[sel]), np.maximum(A[sel], B[sel]), np.minimum(dA[sel], dB[sel])
        key = a.astype(np.int64) * n + b
        order = np.argsort(key)
        key, v = key[order], v[order]
        uk, start = np.unique(key, return_index=True)
        for kk, mx in zip(uk, np.maximum.reduceat(v, start)):
            pr = (int(kk // n), int(kk % n))
            neck[pr] = max(neck.get(pr, 0.0), float(mx))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    gr, ga = rmax.copy(), area.copy()
    for (a, b), nk in sorted(neck.items(), key=lambda t: -t[1]):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if nk > 0.65 * min(gr[ra], gr[rb]) or min(ga[ra], ga[rb]) < min_area_px:
            parent[rb] = ra
            gr[ra], ga[ra] = max(gr[ra], gr[rb]), ga[ra] + ga[rb]
    roots = sorted({find(i) for i in range(1, n) if area[i] > 0})
    if len(roots) < 2:
        return None
    lut = np.array([find(i) if i > 0 else 0 for i in range(n)])
    glab = lut[lab]
    parts = [(glab == r).astype(np.uint8) for r in roots]
    parts = [p for p in parts if p.sum() >= min_area_px]
    return parts if len(parts) >= 2 else None


def _tex_orient(g: np.ndarray, m: np.ndarray):
    """Thread direction from the gradient structure tensor inside a region (crop version of analyze.texture_orientation)."""
    if m.sum() < 30:
        return 0.0, 0.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mm = m > 0
    jxx, jyy, jxy = float((gx[mm] ** 2).sum()), float((gy[mm] ** 2).sum()), float((gx[mm] * gy[mm]).sum())
    theta = 0.5 * math.atan2(2 * jxy, jxx - jyy)
    thread = theta + math.pi / 2
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / max(jxx + jyy, 1e-9)
    return math.degrees(math.atan2(-math.sin(thread), math.cos(thread))) % 180, float(coh)


def _log_hu(cnt) -> np.ndarray:
    h = cv2.HuMoments(cv2.moments(cnt)).ravel()[:6]
    return np.sign(h) * np.log10(np.abs(h) + 1e-30)


def motif_groups(feats: List[dict]) -> int:
    """Repeated shapes (petals of one flower, buttis, leaves of a chain) -> motif groups. Vectorised Hu-moment matching
    (CONTOURS_MATCH_I1 on log-Hu) + similar area + same thread colour."""
    n = len(feats)
    if n < 2:
        return 0
    M = np.array([f["logHu"] for f in feats])
    inv = 1.0 / np.where(np.abs(M) < 1e-9, 1e-9, M)
    A = np.array([f["area"] for f in feats], float)
    Kc = np.array([f["k"] for f in feats])
    gid = 0
    for i in np.argsort(-A):
        if feats[i]["motifId"] is not None:
            continue
        free = np.array([f["motifId"] is None for f in feats])
        d = np.abs(inv - inv[i]).sum(1)
        ratio = A / max(A[i], 1)
        cand = np.nonzero(free & (d < 0.25) & (ratio > 0.55) & (ratio < 1.8) & (Kc == Kc[i]))[0]
        if len(cand) >= 2:
            gid += 1
            for j in cand:
                feats[j]["motifId"], feats[j]["motifCount"] = gid, int(len(cand))
    return gid


def _odd(v):
    v = int(round(v))
    return v if v % 2 else v + 1


# ============================================================================ main
def relabel_by_lit_tone(body_lab: np.ndarray, lab: np.ndarray, centers: np.ndarray, a_min: float, px_mm: float,
                        fabric: Optional[list] = None) -> int:
    """Element-level thread decision. Raised work (ribbed satin, padded petals) shows its thread colour on the lit ridges and
    a much darker colour in the grooves; pixel clustering then gives a ribbed PINK petal to the darker CRIMSON thread next
    to it. The thread of a fill element is the one its lit tone matches: median of its brightest 30 % of pixels. An element
    whose lit tone is far from its own thread (dE > 10) and close to another one (dE < 8 and < half) is moved to that
    thread. Only the element's interior is measured (0.4 mm in from its edge): edge pixels blend with the fabric and
    neighbours, so thin elements (strokes, rungs) are left alone. Open work (cross stitch, sparse fills) shows the cloth
    between stitches: a lit tone that is just the element's thread mixed with the cloth is not another thread.
    Returns the number of elements moved."""
    fabs = [np.asarray(f, np.float32) for f in (fabric or [])]

    def on_mix(p, a, b):  # distance from p to the segment a-b (thread + cloth mixtures)
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-6), 0, 1))
        return float(np.linalg.norm(p - (a + t * ab)))

    K = len(centers)
    moved = 0
    r = max(1, int(round(0.4 * px_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for k in range(K):
        n, cc, st, _ = cv2.connectedComponentsWithStats((body_lab == k).astype(np.uint8), 4)
        for i in range(1, n):
            if st[i, 4] < a_min:
                continue
            x, y, w, h, _ = st[i]
            m = cc[y:y + h, x:x + w] == i
            core = cv2.erode(np.pad(m, r).astype(np.uint8), ker)[r:-r, r:-r] > 0
            if core.sum() < max(30, 0.3 * m.sum()):
                continue
            pk = lab[y:y + h, x:x + w][core]
            top = pk[pk[:, 0] >= np.percentile(pk[:, 0], 70)]
            lit = np.median(top, axis=0)
            dE = np.linalg.norm(centers - lit, axis=1)
            j = int(np.argmin(dE))
            # a real element of thread k has its own shadows, darker than thread k's colour; the grooves of a lighter
            # thread's ribbed work are not (k1 kurti: 0-6 % vs 20 % for two-shade cross stitch that IS partly thread k)
            darker = float(np.mean(pk[:, 0] < centers[k][0] - 5.0))
            if j != k and dE[k] > 10.0 and dE[j] < 8.0 and dE[j] < 0.5 * dE[k] and darker < 0.10 \
                    and not any(on_mix(lit, centers[k], f) < dE[j] for f in fabs):
                body_lab[y:y + h, x:x + w][m] = j
                moved += 1
    return moved


def set_layers(objects: List[dict]) -> None:
    """Stacking layer per object (meta['layer']): 0 = lines that run between fills (stems, tendrils, neckline / border
    lines) - sewn first, fills cover their ends; 1 = fills; 2 = lines lying on fills of another colour (outlines,
    veins, details) - sewn on top; 3 = dots / knots."""
    from shapely.strtree import STRtree
    bodies = [(o, build_geometry(o)) for o in objects if o["meta"].get("kind") == "body"]
    bodies = [(o, g) for o, g in bodies if g is not None and not g.is_empty]
    tree = STRtree([g for _, g in bodies]) if bodies else None
    for o in objects:
        kind = o["meta"].get("kind")
        if kind == "dot":
            o["meta"]["layer"] = 3
        elif kind == "body":
            o["meta"]["layer"] = 1
        else:
            lay = 2
            P = o.get("points") or []
            if len(P) >= 2 and tree is not None:
                from shapely.geometry import LineString
                ln = LineString(P)
                # re-joined lines: the bridged gaps were hidden under other embroidery in the photo, so only the
                # visible pieces decide the layer (a stem joined under a leaf stays under the leaf)
                hid = [LineString(b) for b in o["meta"].get("_bridges") or [] if len(b) >= 2]
                inside = 0.0
                for i in tree.query(ln):
                    bo, bg = bodies[int(i)]
                    if (bo.get("color") or "").lower() != (o.get("color") or "").lower():
                        inside += ln.intersection(bg).length - sum(h.intersection(bg).length for h in hid)
                vis = ln.length - sum(h.length for h in hid)
                lay = 0 if inside < 0.3 * max(vis, 1e-6) else 2
            elif len(P) >= 2:
                lay = 0
            o["meta"]["layer"] = lay


def _fast_order(objects: List[dict]) -> List[str]:
    """Greedy sequence for large designs: keep the stacking layers (meta['layer'], see set_layers) given by
    o['sequence'], inside a layer group by colour (colour of the largest object first) and walk nearest-neighbour
    between object centres."""
    out: List[str] = []
    cur = np.zeros(2)
    # layers 0 (lines under the fills) and 1 (fills) are one colour-grouped pass: a thread's stems and its leaves are
    # sewn together; colours that have under-lines go first so those lines still end up beneath other colours' fills
    for lays in ((0, 1), (2,), (3,)):
        objs = sorted([o for o in objects if o["meta"].get("layer", 1) in lays], key=lambda o: o["sequence"])
        cols: List[str] = []
        for o in objs:  # sequence order = layer first, so colours with under-lines come first
            c = (o.get("color") or "").lower()
            if c not in cols:
                cols.append(c)
        for c in cols:
            grp = [o for o in objs if (o.get("color") or "").lower() == c]
            P = np.array([np.mean(np.asarray(o["points"], float), axis=0) for o in grp])
            left = np.ones(len(grp), bool)
            for _ in range(len(grp)):
                d = np.where(left, np.hypot(P[:, 0] - cur[0], P[:, 1] - cur[1]), np.inf)
                i = int(np.argmin(d))
                left[i] = False
                out.append(grp[i]["id"])
                cur = np.asarray(grp[i]["points"][-1], float)
    return out


def run_pipeline(data: bytes, target_width_mm: float = 150.0, max_colors: int = 10, min_object_mm2: float = 1.0,
                 remove_bg: str = "auto", detail: float = 0.6, demo: bool = False, machine: Optional[dict] = None,
                 default_density: float = 0.4, crop: Optional[List[float]] = None, fabric: Optional[str] = None,
                 bead_rows_as_lines: bool = True, use_sam: bool = True, chains_on: bool = True) -> dict:
    stages = Stages()
    fab = fabric_profile(fabric)
    src = "demo" if demo else "rule-based"
    detail = float(np.clip(detail, 0.0, 1.0))

    # ---------------------------------------------------------------- 1. decode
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

    # ---------------------------------------------------------------- 2. preprocess
    t0 = time.time()
    side = max(bgr0.shape[:2])
    s = MAX_SIDE / side if side > MAX_SIDE else (MIN_SIDE / side if side < MIN_SIDE else 1.0)
    # a large design photographed whole (a kurti yoke at ~270 mm) needs more pixels per mm than 1400 px give:
    # aim for ~7 px/mm (a 0.6 mm rung or a 1.5 mm bead = 4-10 px) when the photo has them, within a pixel budget
    w_src = bgr0.shape[1]
    if s < 1.0 and target_width_mm > 0:
        s_need = min(1.0, TARGET_PX_MM * target_width_mm / w_src)
        s_budget = min(1.0, math.sqrt(MAX_PIXELS / float(bgr0.shape[0] * bgr0.shape[1])), MAX_SIDE_HI / side)
        s = max(s, min(s_need, s_budget))
    bgr = cv2.resize(bgr0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else bgr0.copy()
    if alpha is not None and s != 1:
        alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    mm_px = target_width_mm / W
    px_mm = 1.0 / mm_px
    up = max(1.0, s, max(H, W) / MAX_SIDE)  # texture filters keep their physical scale in the high-resolution mode
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = detect_embroidery(bgr, up=up, px_mm=px_mm)
    lab_n = det["lab_n"]
    # mean-shift on the shading-normalised image: stitch texture -> one flat colour per thread area
    ms = cv2.pyrMeanShiftFiltering(lab_to_bgr(lab_n), 7, 24, maxLevel=1)
    lab_ms = lab_float(ms)
    stages.add("2. Preprocessing", "resize (<=1400 px, up to 2.6 MP for large designs so that ~5 px/mm) + illumination field per fabric colour divided out + thread-texture map (contrast-normalised "
               "band-pass energy minus step-edge term) + mean-shift flattening", "rule-based", t0,
               f"working size {W}x{H}px, {mm_px:.3f} mm/px" + (f", upscaled x{s:.2f}" if s > 1 else "") + "; " + "; ".join(n for n in det["notes"] if n.startswith("illum")),
               "Illumination model assumes the fabric is one or a few flat colours; strong specular glare on zari/satin is not removed.")

    # ---------------------------------------------------------------- 3. fabric / embroidery separation
    t0 = time.time()
    FABRIC_LAB.clear()
    FABRIC_LAB.extend(det["model"].get("centres", []))
    if alpha is not None and (alpha < 250).mean() > 0.02:
        fg_raw = fg = (alpha > 128).astype(np.uint8)
        how, lim = "alpha channel", "Used PNG transparency."
    elif remove_bg == "off":
        fg_raw = fg = np.ones((H, W), np.uint8)
        how, lim = "disabled by user", "Whole image treated as embroidery."
    else:
        fg_raw, fg = det["fg_raw"], det["fg"]
        cols = ", ".join(lab_to_hex(c) for c in det["model"].get("centres", [])) or "none"
        how = ("full-coverage mode: all dominant colours carry thread texture" if det["full"] else
               f"local fabric-colour model ({cols}) + thread-texture gating + fold/print removal per colour piece + "
               "garment isolation (main cloth colour, silhouette, ring-of-cloth test; hanger/clips/background removed)")
        lim = ("Thread nearly identical to the fabric in colour AND texture (fine white-on-white chikan) is only partly found; "
               "woven/brocade patterns with raised texture can still be taken for embroidery; in full-coverage pieces the base cloth "
               "showing between motifs is digitized too. Garment isolation is colour/geometry based: a prop lying on the cloth in a thread "
               "colour the garment also uses is kept, and off-edge work (tassels) in a unique colour can be cut.")
    det_notes = [n for n in det["notes"] if not n.startswith("illum")]
    stages.add("3. Background / fabric removal", how, "rule-based", t0, f"embroidery = {fg.mean():.1%} of image" + ("; " + "; ".join(det_notes) if det_notes else ""), lim)

    # ---------------------------------------------------------------- 4. colours
    t0 = time.time()
    # dark red / red / pink are different threads that differ mostly in lightness: merge only near-identical clusters
    merge_de = 4 + 6 * (1 - detail)
    valid = (fg_raw > 0) & (lab_ms[:, :, 0] > 9)
    fab_cols = det["model"].get("centres", []) if (not det["full"] and "d" in det and remove_bg != "off" and alpha is None) else []
    if fab_cols and det.get("garment", {}).get("garmentColours"):
        fab_cols = det["garment"]["garmentColours"]  # the cloth the work is stitched on (not the hanger / wall / floor)
    if fab_cols:
        # thread colours are estimated on clearly-not-fabric pixels: blends at stitch edges would otherwise use up clusters
        core = valid & ((det["d"] > 9) | det["tone"])
        if core.sum() > 200:
            valid = core
    # 4 extra clusters: shading splits one thread into several clusters; they are merged back by merge_shade_families
    # below, so they must not use up the slots of genuinely different threads
    centers = thread_colours(lab_ms, valid, int(max_colors) + (2 if fab_cols else 0) + 4, merge_de, fab_cols)
    # the cloth colour itself and cast shadows of raised work on the cloth (a darker shade of the cloth colour: same
    # hue, lower lightness and chroma) are not threads; their pixels are left unlabelled (except tone-on-tone work).
    shadows = []
    tone_m = np.zeros((H, W), bool)
    if fab_cols:
        # tone-on-tone work (texture-only detection) counts only when it is a real area, not texture spill along edges
        tone_m = det["tone"] & (fg > 0)
        if tone_m.sum() < max(30.0 * px_mm * px_mm, 0.02 * float((fg > 0).sum())):
            tone_m[:] = False
        # ... and only when the palette has a cloth-coloured thread to give it (else it would get a foreign colour)
        if not any(np.linalg.norm((np.asarray(c, float) - np.asarray(f, float)) * LW) < 10 for c in centers for f in fab_cols):
            tone_m[:] = False
        keep_c = []
        for c in centers:
            ch = math.hypot(c[1], c[2])
            is_sh = False
            for f in fab_cols:
                if np.linalg.norm((np.asarray(c, float) - np.asarray(f, float)) * LW) < 10:
                    is_sh = is_sh or not tone_m.any()  # the cloth colour itself (cloth at stitch / garment edges)
                    continue
                chf = math.hypot(f[1], f[2])
                if chf < 20 or ch < 6:
                    continue
                dh = abs((math.degrees(math.atan2(c[2], c[1]) - math.atan2(f[2], f[1])) + 180) % 360 - 180)
                lr, cr = c[0] / max(f[0], 1.0), ch / chf
                if dh < 15 and 0.2 < lr < 0.85 and 0.2 < cr < 0.95 and abs(cr - lr) < 0.35:
                    is_sh = True
            (shadows if is_sh else keep_c).append(c)
        if keep_c:
            centers = np.array(keep_c, np.float32)
        else:
            shadows = []
    K = len(centers)
    hexes = [lab_to_hex(c) for c in centers]
    L = assign_labels(lab_ms, fg > 0, centers, fab_cols, (tone_m | (det["d"] >= 12)) if fab_cols else None)
    if shadows:
        Ls = assign_labels(lab_ms, L != 255, np.concatenate([centers, np.array(shadows, np.float32)]))
        L[(Ls >= K) & (Ls != 255) & ~tone_m] = 255
    n_fablike = int(((fg > 0) & (L == 255)).sum()) if fab_cols else 0
    # labels that are essentially the fabric colour (blend pixels at thread edges, gaps closed between stitches) only
    # survive where the texture-only rule found tone-on-tone work
    if fab_cols:
        for k in range(K):
            mk = L == k
            if mk.any() and float(np.median(det["d"][mk])) < 7.0:
                L[mk & ~tone_m] = 255
    # one thread under relief lighting -> several clusters (lit / shadow side, grooves): merge them into one thread,
    # then cap at max_colors
    L, centers, fams = merge_shade_families(L, centers, px_mm, int(max_colors))
    n_fam = sum(len(g) - 1 for g in fams if len(g) > 1)
    K = len(centers)
    hexes = [lab_to_hex(c) for c in centers]
    # smallest fill object: the user's minimum, raised for physically large designs (a 270x480 mm yoke -> ~6 mm2):
    # elements below ~2 mm across are not digitized as separate fills there, they would only add trims
    min_obj = max(float(min_object_mm2), 2.0e-5 * (W * W + H * H) * mm_px * mm_px)
    a_min = max(min_obj * px_mm * px_mm, 20.0)
    a_frag = max(0.7 * min_obj * px_mm * px_mm, 12.0)         # same-colour fragment that is merged into a neighbour
    a_speck = max(0.5 * px_mm * px_mm, 8.0)                          # isolated blob smaller than ~0.5 mm2 (0.8 mm across) is lint/noise
    n_unmix = unmix_blends(L, K, centers, det["model"].get("centres", []) if not det["full"] else [], px_mm) if remove_bg != "off" else 0
    L, cstats = clean_labels(L, K, px_mm, a_frag, a_speck)
    n_shade = merge_shades(L, K, centers, px_mm)
    # fabric showing between the twists / stitches of a thread area leaves 1-3 px unlabelled pinholes; they cut a 1 mm
    # line into loops (fragmented tracing) and make its measured width half the real one. The thread covers them.
    pin_area = max(4.0, 0.4 * px_mm * px_mm)
    n_pin = 0
    for k in range(K):
        mk = L == k
        if mk.any():
            add = _fill_pinholes(mk, pin_area) & (L == 255)
            n_pin += int(add.sum())
            L[add] = k
    # thread colour of each final thread area: median hue (a, b) and the LIT tone (60th percentile of lightness) of its
    # pixels. The mean of the lit and shadow clusters reads darker and greyer than the thread on the garment.
    lab_src = det["lab_n"]
    for k in range(K):
        pk = lab_src[L == k]
        if len(pk) >= 30:
            centers[k] = (float(np.percentile(pk[:, 0], 60)), float(np.median(pk[:, 1])), float(np.median(pk[:, 2])))
    # two threads whose final colours are within dE 7 (CIE76) are one thread: no digitizer loads two needles with them
    n_dup = 0
    while K > 1:
        Cd = np.asarray(centers, np.float64)
        Dd = np.sqrt(((Cd[:, None] - Cd[None]) ** 2).sum(-1)) + np.eye(K) * 1e9
        i, j = np.unravel_index(np.argmin(Dd), Dd.shape)
        if Dd[i, j] >= 7.0:
            break
        cnt_ = np.bincount(L[L != 255].ravel(), minlength=K)
        big_, small_ = (i, j) if cnt_[i] >= cnt_[j] else (j, i)
        lut = np.arange(256, dtype=np.uint8)
        lut[small_] = big_
        lut[small_ + 1:K] = np.arange(small_, K - 1, dtype=np.uint8)
        lut[255] = 255
        big_new = big_ - (1 if big_ > small_ else 0)
        L = lut[L]
        centers = np.delete(np.asarray(centers, np.float32), small_, axis=0)
        K -= 1
        pk = lab_src[L == big_new]
        if len(pk) >= 30:
            centers[big_new] = (float(np.percentile(pk[:, 0], 60)), float(np.median(pk[:, 1])), float(np.median(pk[:, 2])))
        n_dup += 1
    hexes = [lab_to_hex(c) for c in centers]
    stages.add("4. Thread-colour segmentation", f"k-means in weighted CIELAB on shading-normalised, mean-shifted pixels; merge ΔE<{merge_de:.0f}, max {max_colors}; "
               "majority filter + fragment merging", "rule-based", t0,
               f"{K} thread colours; {cstats['fragments']} sub-thread-scale fragments merged into neighbours, {cstats['specks']} specks dropped"
               + (f"; {n_fam} shading cluster(s) (lit/shadow side of the same thread) merged into their thread" if n_fam else "")
               + (f"; {n_dup} near-duplicate thread colour(s) (dE < 7) merged" if n_dup else "")
               + (f"; {n_shade} sheen/shade patches merged into the enclosing thread colour" if n_shade else "")
               + (f"; {n_unmix} thread/fabric blend pixels at thread edges un-mixed" if n_unmix else "")
               + (f"; {n_fablike} fabric-coloured blend pixels at stitch edges left unlabelled" if n_fablike else "")
               + (f"; {len(shadows)} cloth / cloth-shadow colour cluster(s) ignored" if shadows else ""),
               "Colour-based: two threads of nearly the same colour become one; strong sheen can still create an extra shade.")

    # ---------------------------------------------------------------- 5. structure
    t0 = time.time()
    dots, dot_mask = find_dots(L, K, px_mm, a_speck)
    Lr = L.copy()
    Lr[dot_mask] = 255
    rows, dots = bead_rows(dots, px_mm, (H, W)) if bead_rows_as_lines else ([], dots)
    lines_lab, body_lab, D = split_lines(Lr, K, px_mm, detail)
    if isinstance(DEBUG, dict):  # developer hook: intermediate maps for diagnosis scripts (never set in production)
        DEBUG.update(L=L.copy(), body_lab=body_lab, lines_lab=lines_lab, hexes=hexes, px_mm=px_mm, bgr=bgr, lab=det["lab_n"], dots=dots, rows=rows)
    # small body pieces (< min object) that touch another colour are merged into it; isolated ones are dropped
    bfg = body_lab != 255
    n_small = 0
    for k in range(K):
        n, cc, st, _ = cv2.connectedComponentsWithStats((body_lab == k).astype(np.uint8), 4)
        lut = st[:, 4] < a_min
        lut[0] = False
        if lut.any():
            sm = lut[cc]
            n_small += int(lut.sum())
            body_lab[sm] = 255
    best, bv = _votes(body_lab, K, body_lab != 255, 5)
    upd = bfg & (body_lab == 255) & (bv > 0)
    body_lab[upd] = best[upd]
    n_lit = relabel_by_lit_tone(body_lab, det["lab_n"], np.asarray(centers, np.float32), a_min, px_mm,
                                det["model"].get("centres", []) if not det["full"] else [])
    lines = lines_lab != 255
    stages.add("5. Structure detection", f"per-colour morphological opening ({D}px ≈ {D * mm_px:.1f} mm) separates thin lines (long, not webby) from filled bodies; "
               "round isolated blobs = dots; touching dots in a row = bead rows", "rule-based", t0,
               f"{len(dots)} dots, {len(rows)} bead rows, {int(lines.sum())} line pixels; {n_small} sub-minimum body pieces merged/dropped"
               + (f"; {n_lit} raised element(s) moved to the thread of their lit tone (ribbed / padded work)" if n_lit else ""),
               f"Lines narrower than ~{D * mm_px:.1f} mm are traced as centre lines; touching petals of one colour stay one region unless lobe-split.")

    # ---------------------------------------------------------------- 6./8. identify + vectorise
    t0 = time.time()
    conf_map = det["conf_map"]
    eps_px = float(np.clip(0.11 * px_mm * (1.5 - detail), 0.5, 2.0))

    def to_mm(p):
        return [[round((float(x) - W / 2) * mm_px, 3), round((float(y) - H / 2) * mm_px, 3)] for x, y in p]

    # Segment Anything (MobileSAM, offline): sees where one petal / leaf ends and the next begins inside a same-colour
    # region; used to split fused fill regions into their elements. Optional: without the model files the pipeline runs
    # as before (neck / lobe splitting only).
    sam_ctx, sam_note, sam_split, sam_parts = None, "", 0, 0
    t_sam = time.time()
    if use_sam:
        try:
            from . import sam as sam_mod
            if sam_mod.available():
                sam_ctx = sam_mod.Context(bgr, point_budget=140, time_budget_s=12.0)
            else:
                sam_note = "SAM model not installed (python backend/tools/get_sam.py)"
        except Exception as e:  # never fail an upload because of the optional model
            sam_ctx, sam_note = None, f"SAM unavailable: {type(e).__name__}"
    sam_min = max(6 * a_min, 60.0 * px_mm * px_mm)  # elements worth splitting: fused leaves / petals, not single buds
    feats = []
    for k in range(K):
        Bk = (body_lab == k).astype(np.uint8)
        if Bk.sum() < a_min:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(Bk, 4)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < a_min:
                continue
            x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), min(x + w + 2, W), min(y + h + 2, H)
            m = (cc[y0:y1, x0:x1] == i).astype(np.uint8)
            holes = ndimage.binary_fill_holes(m).astype(np.uint8) - m
            big_hole = False
            if holes.any():
                nh, ch, sh_, _ = cv2.connectedComponentsWithStats(holes, 4)
                fill = np.nonzero(sh_[:, 4] < a_min)[0]
                m[np.isin(ch, fill[fill > 0])] = 1
                big_hole = bool((sh_[1:, 4] >= a_min).any())
            parts = None
            if sam_ctx is not None and a >= sam_min:
                try:
                    parts = sam_mod.split_region(sam_ctx, m, (x0, y0), max(a_min, 3.0 * px_mm * px_mm), px_mm)
                except Exception:
                    parts = None
                if parts:
                    sam_split += 1
                    sam_parts += len(parts)
            # leaves / buds touching in one colour -> one object each (a flower ring around its centre stays whole)
            if parts is None:
                parts = split_necks(m, max(a_min, 3.0 * px_mm * px_mm), px_mm) if (not big_hole and a >= 4 * a_min) else None
            if parts is None and a > 0.01 * H * W:
                parts = split_lobes(m, a_min)
            for pm in (parts if parts else [m]):
                pm = pm.astype(np.uint8)
                cnts, hier = cv2.findContours(pm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                if not cnts:
                    continue
                hier = hier[0]
                oi = max([j for j in range(len(cnts)) if hier[j][3] == -1], key=lambda j: cv2.contourArea(cnts[j]))
                cnt = cnts[oi]
                area = cv2.contourArea(cnt)
                if area < a_min * 0.7:
                    continue
                (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                peri = cv2.arcLength(cnt, True)
                dt = cv2.distanceTransform(pm, cv2.DIST_L2, 3)
                bx, by, bw, bh = cv2.boundingRect(cnt)
                feats.append({"cnt": cnt, "cnts": cnts, "hier": hier, "oi": oi, "k": k, "mask": pm, "off": (x0, y0), "area": area,
                              "solidity": area / max(cv2.contourArea(cv2.convexHull(cnt)), 1), "circ": 4 * math.pi * area / max(peri ** 2, 1),
                              "elong": max(rw, rh) / max(min(rw, rh), 1), "thinMm": float(2 * dt.max() * mm_px), "areaFrac": area / (H * W),
                              "onBorder": bool(x0 + bx <= 3 or y0 + by <= 3 or x0 + bx + bw >= W - 3 or y0 + by + bh >= H - 3),
                              "insideBigger": False, "motifCount": 1, "motifId": None, "logHu": _log_hu(cnt),
                              "det": float(conf_map[y0:y1, x0:x1][pm > 0].mean()) if pm.any() else 0.5})
    gid = motif_groups(feats)
    objects: List[dict] = []
    counters: Counter = Counter()

    def nm(cat):
        counters[cat] += 1
        return f"{cat.replace('-', ' ').title()} {counters[cat]}"

    def det_reason(dc):
        if det["full"]:
            return "full-coverage piece: base cloth between motifs may be included"
        if dc < 0.42:
            return "weak thread texture: could be printed/woven fabric pattern or a fold - check"
        return ""

    for f in feats:
        x0, y0 = f["off"]
        mean_bgr = [int(v) for v in cv2.mean(bgr[y0:y0 + f["mask"].shape[0], x0:x0 + f["mask"].shape[1]], mask=f["mask"])[:3]]
        cat, conf, why = classify(f, mean_bgr, feats)
        if cat in ("shape", "flower") and f["elong"] >= 1.5 and f["solidity"] > 0.8:
            cat, conf, why = "petal", 0.5, f"elongated convex region (elongation {f['elong']:.1f}): petal/bud-like"
        off = np.array([x0, y0], float)
        outer = cv2.approxPolyDP(f["cnt"], eps_px, True).reshape(-1, 2).astype(float)
        if len(outer) < 3:
            continue
        outer = chaikin(outer, 1) + off
        holes = []
        for j in range(len(f["cnts"])):
            if f["hier"][j][3] == f["oi"] and cv2.contourArea(f["cnts"][j]) > a_min:
                hp = cv2.approxPolyDP(f["cnts"][j], eps_px, True).reshape(-1, 2).astype(float)
                if len(hp) >= 3:
                    holes.append(to_mm(chaikin(hp, 1) + off))
        g = gray[y0:y0 + f["mask"].shape[0], x0:x0 + f["mask"].shape[1]]
        ang_tex, coh = _tex_orient(g, f["mask"])
        dconf = f["det"]
        dr = det_reason(dconf)
        o = {"id": "", "name": nm(cat), "category": cat, "points": to_mm(outer), "closed": True, "holes": holes,
             "color": hexes[f["k"]], "visible": True, "locked": False, "stitchType": "tatami", "angle": 45.0, "density": default_density,
             "underlay": "none", "stitchLength": 3.0, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
             "meta": {"source": src, "kind": "body", "confidence": round(conf * (0.55 + 0.45 * dconf), 2), "reason": why + (f"; {dr}" if dr else ""),
                      "detectionConfidence": round(dconf, 2), "motifGroup": f["motifId"], "texture": "coherent" if coh > 0.35 else "mixed",
                      "_c": (float(outer[:, 0].mean()), float(outer[:, 1].mean()))}}
        geo = build_geometry(o)
        if geo is None:
            continue
        # grow fills slightly so outlines (stitched on top) cover the edge without gaps
        grown = geo.buffer(0.15, join_style=2).simplify(0.06)
        if grown.geom_type == "Polygon" and not grown.is_empty:
            o["points"] = [[round(x, 3), round(y, 3)] for x, y in list(grown.exterior.coords)[:-1]]
            o["holes"] = [[[round(x, 3), round(y, 3)] for x, y in list(r.coords)[:-1]] for r in grown.interiors]
        m = shape_metrics(o)
        if m is None or m["area"] < min_obj * 0.5:
            continue
        o["meta"]["textureAngle"] = round(float(ang_tex), 1)
        o["meta"]["textureCoherence"] = round(float(coh), 2)
        choose_body(o, m, fab, ang_tex, coh)
        objects.append(o)
    n_bodies = len(objects)

    # lines (each with its own measured width); shortest line 2 mm, ~3 mm on a large (yoke-size) design
    long_side = max(H, W)
    min_line_mm = max(2.0, 0.006 * math.hypot(W, H) * mm_px)
    line_joins = 0
    for k in range(K):
        lm = (lines_lab == k).astype(np.uint8)
        if lm.sum() < 15:
            continue
        dtk = cv2.distanceTransform(lm, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        cmk = conf_map
        # parallel lines (a triple neckline, a double border) touch through 1-2 px fringe pixels: those bridges become
        # rungs in the skeleton. A 3x3 opening cuts them on lines >= ~4 px wide (thinner lines are left as they are).
        ncl, ccl = cv2.connectedComponents(lm, connectivity=8)
        if ncl > 1:
            skl = skeletonize(lm > 0)
            nsk = np.bincount(ccl[skl], minlength=ncl)
            wmean = 2 * np.bincount(ccl[skl], weights=dtk[skl], minlength=ncl) / np.maximum(nsk, 1) - 1
            wide = (wmean >= 4.0)[ccl] & (lm > 0)
            if wide.any():
                opened = cv2.morphologyEx(lm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                lm = np.where(wide, opened, lm).astype(np.uint8)
        def sample(p):
            # sample the distance transform densely along the path
            dense = []
            for a_, b_ in zip(p[:-1], p[1:]):
                nseg = max(int(np.hypot(*(b_ - a_))), 1)
                tt = np.linspace(0, 1, nseg, endpoint=False)[:, None]
                dense.append(a_ + (b_ - a_) * tt)
            dense = np.vstack(dense + [p[-1:]])
            xi = np.clip(np.round(dense[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(dense[:, 1]).astype(int), 0, H - 1)
            dv = dtk[yi, xi]
            dv = dv[dv > 0]
            # 70th percentile: notches where fabric shows between stitch twists must not halve a line's width
            return xi, yi, (max(1.0, 2 * float(np.percentile(dv, 70)) - 1) if len(dv) else 2.0)

        # trace short pieces too (min length 0.4x): a piece cut off by a leaf is only too short on its own
        traced = trace_skeleton(lm, min_len_px=max(4.0, 0.4 * min_line_mm * px_mm), join_gap_px=max(5.0, 0.9 * px_mm),
                                spur_px=max(3.0, 1.2 * px_mm), smooth_px=max(1, int(round(0.35 * px_mm))))
        other = ((body_lab != 255) & (body_lab != k)) | (lines & (lines_lab != k)) | dot_mask
        traced, _, nj, hidden = join_line_paths(traced, [sample(p)[2] for p in traced], other, px_mm)
        line_joins += nj
        for p, hid in zip(traced, hidden):
            seg = np.diff(p, axis=0)
            length_px = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
            if length_px < max(10.0, min_line_mm * px_mm):
                continue
            xi, yi, width_px = sample(p)
            if width_px * mm_px < 0.3 and length_px * mm_px < 4.0:
                continue  # hair-thin short fragment: edge residue, not a stitched line
            dconf = float(cmk[yi, xi].mean())
            closed_loop = np.linalg.norm(p[0] - p[-1]) < 3 and length_px > 30
            span = max(p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min())
            if span > 0.3 * long_side:
                cat = "border"
            elif closed_loop:
                cat = "outline"
            else:
                vert = abs(p[-1][1] - p[0][1]) > 2.5 * abs(p[-1][0] - p[0][0])
                cat = "stem" if vert and length_px > 60 else "outline"
            dr = det_reason(dconf)
            objects.append({"id": "", "name": nm(cat), "category": cat, "points": to_mm(p), "closed": False, "holes": [],
                            "color": hexes[k], "visible": True, "locked": False, "stitchType": "running", "angle": 0.0, "density": 0.4,
                            "underlay": "none", "stitchLength": 2.5, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
                            "meta": {"source": src, "kind": "line", "confidence": round(0.6 * (0.55 + 0.45 * dconf), 2),
                                     "reason": f"thin thread line ({length_px * mm_px:.0f} mm long, ~{width_px * mm_px:.2f} mm wide) traced along its centre" + (f"; {dr}" if dr else ""),
                                     "widthMm": round(width_px * mm_px, 2), "detectionConfidence": round(dconf, 2),
                                     "_c": (float(p[:, 0].mean()), float(p[:, 1].mean()))}})
            if hid:
                objects[-1]["meta"]["_bridges"] = [to_mm(b) for b in hid]
            choose_line(objects[-1], fab)
    # sibling lines of one thread (the 2-3 parallel lines of a neckline, both sides of a border) are one design element:
    # a digitizer gives them one width and one stitch type. Lines >= 15 mm whose measured width is within 35 % of the
    # thread's length-weighted median width get the median.
    by_col: Dict[str, List[Tuple[dict, float]]] = {}
    for o in objects[n_bodies:]:
        P = np.asarray(o["points"], float)
        ln = float(np.hypot(*np.diff(P, axis=0).T).sum()) if len(P) > 1 else 0.0
        if ln >= 15.0 and o["meta"].get("widthMm"):
            by_col.setdefault(o["color"], []).append((o, ln))
    for grp in by_col.values():
        if len(grp) < 2:
            continue
        ws = np.array([g[0]["meta"]["widthMm"] for g in grp], float)
        ls = np.array([g[1] for g in grp])
        order = np.argsort(ws)
        cum = np.cumsum(ls[order])
        wm = float(ws[order][np.searchsorted(cum, cum[-1] / 2)])
        for (o, _), w in zip(grp, ws):
            if abs(w - wm) <= 0.35 * wm and w != wm:
                o["meta"]["widthMm"] = round(wm, 2)
                choose_line(o, fab)
    # bead rows
    for r in rows:
        p = r["pts"]
        xi = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
        objects.append({"id": "", "name": nm("bead-row"), "category": "bead-row", "points": to_mm(p), "closed": False, "holes": [],
                        "color": hexes[r["k"]], "visible": True, "locked": False, "stitchType": "running", "angle": 0.0, "density": 0.4,
                        "underlay": "none", "stitchLength": 2.5, "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0,
                        "meta": {"source": src, "kind": "line", "confidence": 0.5,
                                 "reason": f"{r['n']} touching round blobs in a row (~{r['width'] * mm_px:.1f} mm): beads/pearls/stones, digitized as one column along the row",
                                 "widthMm": round(r["width"] * mm_px, 2), "detectionConfidence": round(float(conf_map[yi, xi].mean()), 2),
                                 "uncertain": ["row of beads/pearls/stones, not thread: stitched placeholder"],
                                 "_c": (float(p[:, 0].mean()), float(p[:, 1].mean()))}})
        choose_line(objects[-1], fab)
    n_lines = len(objects) - n_bodies

    # dots
    for d in dots:
        r = max(d["r"] * mm_px, 0.6)
        cx, cy = d["cx"], d["cy"]
        pts = [[round((cx + math.cos(t) * r / mm_px - W / 2) * mm_px, 3), round((cy + math.sin(t) * r / mm_px - H / 2) * mm_px, 3)]
               for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        dconf = float(conf_map[int(np.clip(cy, 0, H - 1)), int(np.clip(cx, 0, W - 1))])
        objects.append({"id": "", "name": nm("dot"), "category": "dot", "points": pts, "closed": True, "holes": [], "color": hexes[d["k"]],
                        "visible": True, "locked": False, "stitchType": "satin", "angle": 0.0, "density": 0.35, "underlay": "none",
                        "stitchLength": 2.5, "strokeWidth": 1.0, "pullComp": 0.1, "sequence": 0,
                        "meta": {"source": src, "kind": "dot", "confidence": round(0.55 * (0.55 + 0.45 * dconf), 2),
                                 "reason": f"small round blob (~{2 * r:.1f} mm): sequin / stone / knot", "detectionConfidence": round(dconf, 2),
                                 "_c": (cx, cy)}})
        choose_dot(objects[-1], fab)
    n_dots = len(objects) - n_bodies - n_lines

    # chains: rows of one repeated unit (leaf / fishbone / diamond chains, cross-stitch borders) -> the unit repeated
    t_ch = time.time()
    ch_stats = None
    if chains_on:
        try:
            chs = chains.find_chains({k: (body_lab == k) | (lines_lab == k) for k in range(K)}, gray.astype(np.float32), det["lab_n"],
                                     [tuple(map(float, c)) for c in centers], det["model"].get("centres", []) if not det["full"] else [], px_mm)
            ch_stats = chains.rebuild(objects, chs, gray.astype(np.float32), px_mm, to_mm, hexes, fab, src, min_obj)
        except Exception as e:  # never fail an upload on this refinement
            ch_stats = {"error": f"{type(e).__name__}: {e}"}
    n_bodies = sum(1 for o in objects if o["meta"].get("kind") == "body")
    n_lines = sum(1 for o in objects if o["meta"].get("kind") == "line")
    n_dots = sum(1 for o in objects if o["meta"].get("kind") == "dot")

    # regions (neckline / border / butti / motif clusters)
    union = ((body_lab != 255) | lines | dot_mask).astype(np.uint8)
    regions, ridx = find_regions(union, mm_px, [o["meta"]["_c"] for o in objects], W, H)
    for o, rid in zip(objects, ridx):
        o["meta"].pop("_c", None)
        if rid:
            o["meta"]["region"] = rid
    for i, o in enumerate(objects):
        o["id"] = f"o{i + 1}"
    used = {o["color"] for o in objects}
    palette = [h for h in hexes if h in used] or hexes
    kinds = Counter(o["category"] for o in objects)
    if sam_ctx is not None:
        stages.add("5b. Element separation (SAM)", "MobileSAM (Segment Anything, ONNX on CPU, offline): prompts spread over each large fill region; "
                   "the elements it sees seed the split of fused same-colour regions", "ai", t_sam,
                   f"{sam_split} region(s) split into {sam_parts} elements; {sam_ctx.calls} prompts, encoder {sam_ctx.t_encode:.1f} s",
                   "A general-purpose segmentation model, not trained on embroidery: it can split a region where a digitizer would keep "
                   "one object, or miss a boundary that is only a change of stitch direction.")
    elif sam_note:
        stages.add("5b. Element separation (SAM)", "not run", "rule-based", t_sam, sam_note, "Fused same-colour elements are split by shape (necks) only.")
    if ch_stats and ch_stats.get("error"):
        stages.add("5c. Chains (repeated units)", "not run", "rule-based", t_ch, ch_stats["error"], "Rows of repeated units are digitized as found.")
    elif ch_stats and ch_stats.get("chains"):
        stages.add("5c. Chains (repeated units)", "centre line of each long narrow element, photo straightened along it, repeat length from "
                   "the autocorrelation, repeats aligned one by one, unit = median of the aligned repeats, split into its leaves",
                   "rule-based", t_ch, f"{ch_stats['chains']} chain(s) rebuilt as {ch_stats['units']} unit objects ("
                   + "; ".join(ch_stats["detail"][:6]) + f"); {ch_stats['removed']} fused object(s) replaced, {ch_stats['trimmed']} trimmed",
                   "Only rows with a clear repeat and units at least 0.9 mm wide are changed; each repeat keeps its own outline "
                   "from the photo. Rows the colour segmentation missed (thread close to the cloth colour) are not found.")
    stages.add("6. Object identification", "shape/colour rules + repeat (Hu-moment) matching + region clustering (6 mm closing)", "rule-based", t0,
               ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + (f"; {gid} repeated-motif group(s)" if gid else "") +
               (f"; regions: " + ", ".join(f"{r['label']} ({r['objectCount']})" for r in regions[:8]) if regions else ""),
               "Category and region names are guesses (confidence per object). Garment labels/tags, buttons or loose threads can be picked up: delete them.")
    stages.add("7. Colour extraction", "segmentation cluster centres (shading-normalised) -> hex thread colours", "rule-based", t0, ", ".join(palette),
               "Photo colours with the fabric's illumination divided out, not a thread-brand chart.")
    stages.add("8. Vectorisation", f"contours (Douglas-Peucker {eps_px * mm_px:.2f} mm + Chaikin) for fills, skeleton tracing with gap-bridging and per-line width for lines",
               "rule-based", t0, f"{n_bodies} fill objects, {n_lines} line paths, {n_dots} dots")
    stages.add("9. Stitch-type selection", "engine/autoparams.py digitizing rules: width/elongation/category/fabric -> satin, fishbone, tatami, run, triple run; spacing, underlay, pull comp per object",
               "rule-based", t0, ", ".join(f"{k}: {v}" for k, v in Counter(o['stitchType'] for o in objects).items()))

    # machine-safe automatic corrections (spacing limits, satin width/direction, underlay, crumbs of line)
    fix_notes = auto_fix(objects)

    # ---------------------------------------------------------------- stitches, sequence, quality
    # (stitches are generated once, after sequencing: auto start/end changes each object's direction/start point)
    t0 = time.time()
    set_layers(objects)
    for o in objects:
        o["meta"].pop("_bridges", None)
    for o in objects:
        geo = build_geometry(o) if o["closed"] else None
        o["sequence"] = o["meta"]["layer"] * 100000 + int(-(geo.area if geo is not None else 0))
    objects.sort(key=lambda o: o["sequence"])
    for i, o in enumerate(objects):
        o["sequence"] = i
    big = len(objects) > FAST_ORDER_OBJECTS
    # neighbouring fills only touch through their 0.15 mm growth margin: that contact does not fix their order
    order = _fast_order(objects) if big else optimize_order(objects, min_frac=0.15)
    pos = {oid: i for i, oid in enumerate(order)}
    for o in objects:
        o["sequence"] = pos.get(o["id"], len(order))
    # auto start / end: each object is sewn in the direction that starts near the previous object's end and ends towards
    # the next one (same as 'Optimise sequence + auto start/end' in the editor) - shorter connections, fewer trims
    try:
        ee = auto_entry_exit(objects, order)
        for o in objects:
            rec = ee.get(o["id"])
            if rec:
                o.update({k: v for k, v in rec.items() if v})
    except Exception:  # never fail an upload on the start/end refinement
        pass
    t_seq = time.time() - t0
    t0 = time.time()
    total = sum(get_stitches(o)["count"] for o in objects)
    n_empty = drop_empty(objects, get_stitches)
    if n_empty:
        fix_notes.append(f"{n_empty} x deleted objects too small to produce stitches")
        for i, o in enumerate(sorted(objects, key=lambda o: o["sequence"])):
            o["sequence"] = i
    stages.add("10. Stitch generation", "built-in generators (satin columns / band satin, radial satin, fishbone, tatami, running, triple)",
               "rule-based", t0, f"{total:,} stitches", "Algorithmic stitches; pull compensation is a per-object rule, not a fabric simulation.")
    t0 = time.time() - t_seq
    if big:
        stages.add("11. Sequence optimisation", "stems / connecting lines under the fills, fills, details on top, dots last; colour grouping + "
                   f"nearest-neighbour + auto start/end (fast mode: {len(objects)} objects)", "rule-based", t0, "",
                   f"More than {FAST_ORDER_OBJECTS} objects: the overlap-aware optimiser is skipped here to keep the upload fast; run "
                   "'optimise order' in the editor before export.")
    else:
        stages.add("11. Sequence optimisation", "stems / connecting lines under the fills, fills, details on top, dots last; overlap-aware "
                   "colour grouping + nearest end + auto start/end", "rule-based", t0, "")
    t0 = time.time()
    if big:
        seq = sorted(objects, key=lambda o: o["sequence"])
        cc = sum(1 for a, b in zip(seq, seq[1:]) if (a.get("color") or "").lower() != (b.get("color") or "").lower())
        stages.add("12. Quality check", "stitch and colour-change count (fast mode)", "rule-based", t0, f"{total:,} stitches, {cc} colour changes",
                   "Full engine checks (jumps, trims, density) are skipped for very large object counts; they run on export.")
    else:
        stats = design_stats({"objects": objects, "machine": machine or {}})
        stages.add("12. Quality check", "rule-based checks (see warnings)", "rule-based", t0, f"{stats['stitches']:,} stitches, {stats['colorChanges']} colour changes")

    # ---------------------------------------------------------------- self-check against the photo
    thumb = lambda im: cv2.resize(im, None, fx=min(1.0, 700 / max(H, W)), fy=min(1.0, 700 / max(H, W)), interpolation=cv2.INTER_AREA)
    t0 = time.time()
    lab_all = np.where(body_lab != 255, body_lab, np.where(lines, lines_lab, np.where(dot_mask, L, 255))).astype(np.int32)

    def colour_of(m):
        v = lab_all[m]
        v = v[(v != 255) & (v < len(hexes))]
        return hexes[int(np.bincount(v).argmax())] if len(v) else None

    # reference = the fabric/embroidery detector's mask (independent of segmentation and object building), plus everything
    # segmented; when the whole photo is embroidery (no fabric found) only the segmentation is available
    emb_ref = (union > 0) | ((fg > 0) if float(np.mean(fg > 0)) < 0.85 else False)
    sc = self_check(objects, emb_ref, mm_px, colour_of, min_area_mm2=max(2.0, 2 * min_object_mm2))
    missed_m, extra_m, thick_m = sc.pop("_masks")
    sc["fixes"] = fix_notes
    sc["lineJoins"] = line_joins
    chk = (bgr * 0.45 + 140).astype(np.uint8)
    chk[emb_ref] = (bgr[emb_ref] * 0.8).astype(np.uint8)
    chk[missed_m > 0] = (40, 40, 230)
    chk[extra_m > 0] = (230, 120, 30)
    chk[thick_m > 0] = (0, 210, 240)
    for b in sc["breaks"]:
        cx, cy = (b["bboxMm"][0] + b["bboxMm"][2]) / 2 / mm_px + W / 2, (b["bboxMm"][1] + b["bboxMm"][3]) / 2 / mm_px + H / 2
        cv2.circle(chk, (int(cx), int(cy)), max(6, int(2.5 / mm_px)), (200, 0, 200), max(1, int(0.4 / mm_px)))
    stages.add("13. Self-check + auto-fix", "objects rasterised and compared with the photo's embroidery mask; machine-safe corrections applied",
               "rule-based", t0,
               f"score {sc['score']}/100: covers {sc['coveragePct']}% of the embroidery, {sc['extraPct']}% of stitches on bare fabric, "
               f"{sc['thickMm2']} mm2 with 3+ fill layers, {sc['breakCount']} possible line break(s); {line_joins} broken line piece(s) re-joined"
               + ("; fixes: " + "; ".join(fix_notes) if fix_notes else ""),
               "An automatic proxy, not a human judgement: red = embroidery not digitized, blue = stitches on bare fabric, "
               "yellow = 3+ fill layers, purple circle = possible line break.")
    sc["preview"] = _data_url(thumb(chk) if max(H, W) > 700 else chk)

    seg_vis = np.full((H, W, 3), 245, np.uint8)
    for k, hx in enumerate(hexes):
        seg_vis[(body_lab == k) | (lines_lab == k) | (dot_mask & (L == k))] = (int(hx[5:7], 16), int(hx[3:5], 16), int(hx[1:3], 16))
    seg_vis[lines] = (seg_vis[lines] * 0.5 + 127).astype(np.uint8)
    ref = bgr
    return {
        "source": src,
        "objects": objects,
        "reference": {"dataUrl": _data_url(thumb(ref) if max(H, W) > 1600 else ref, q=85), "widthPx": W, "heightPx": H,
                      "widthMm": round(target_width_mm, 2), "heightMm": round(target_width_mm * H / W, 2)},
        "analysis": {
            "stages": list(stages),
            "palette": palette,
            "regionCount": len(objects),
            "regions": regions,
            "detection": {"fullCoverage": bool(det["full"]), "notes": det["notes"],
                          "fabricColours": [lab_to_hex(c) for c in det["model"].get("centres", [])]},
            "segmentationPreview": _data_url(thumb(seg_vis)),
            "foregroundMask": _data_url(thumb((fg * 255).astype(np.uint8)), ".png"),
            "summary": f"{'Demo image (synthetic) analysed with the real pipeline. ' if demo else ''}Rule-based computer vision (no trained AI model). "
                       f"{n_bodies} fill regions, {n_lines} line paths, {n_dots} dots, {len(palette)} thread colours"
                       + (f", {len(regions)} embroidery region(s)" if regions else "") + ".",
            "stageSources": {"ai": sum(1 for st_ in stages if st_.get("source") == "ai"),
                             "ruleBased": sum(1 for st_ in stages if st_.get("source") != "ai"), "demo": 1 if demo else 0},
            "selfCheck": sc,
        },
    }
