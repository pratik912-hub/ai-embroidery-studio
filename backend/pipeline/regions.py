"""Group detected embroidery into garment regions (neckline, sleeve border, buttis, motif clusters...).

Rule-based: the union of all detected objects is closed with a large (~6 mm) kernel so that the stitches of one
embroidered area join up; each connected component is a region. The label is a shape guess, not a recognition:
  * all-over  - the region covers most of the photo (phulkari, full-coverage work)
  * border    - a long, narrow band (sleeve/hem border, saree border, lace)
  * neckline  - a large U/V-shaped band (low solidity, open towards the top)
  * butti     - one of >=3 small, similar, isolated regions (scattered motifs)
  * motif     - any other compact cluster
"""
from __future__ import annotations

import math
from typing import Dict, List

import cv2
import numpy as np


def find_regions(mask: np.ndarray, mm_px: float, obj_px: List[tuple], W: int, H: int) -> tuple:
    """mask: uint8 union of all objects (work resolution). obj_px: list of (x, y) object centres in px.
    Returns (regions list, region index per object or None)."""
    if mask.sum() == 0:
        return [], [None] * len(obj_px)
    f = max(1, int(round(max(H, W) / 700)))
    sm = cv2.resize(mask, (max(W // f, 4), max(H // f, 4)), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(round(6.0 / (mm_px * f))) | 1)
    closed = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, cc, st, cen = cv2.connectedComponentsWithStats(closed, 8)
    sh, sw = sm.shape
    emb_area = np.bincount(cc[sm > 0].ravel(), minlength=n)  # real embroidery pixels per region
    min_area_px = max(4.0, 4.0 / ((mm_px * f) ** 2))  # regions smaller than ~4 mm2 are just specks
    ids = [i for i in range(1, n) if emb_area[i] >= min_area_px]
    if not ids:
        return [], [None] * len(obj_px)
    # shape descriptors
    desc = {}
    for i in ids:
        x, y, w, h, a = st[i]
        comp = (cc[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        ha = max(cv2.contourArea(hull), 1.0)
        solidity = float(comp.sum()) / ha
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        # where is the hull deficit (empty part of the convex hull)? above the mass centre -> open at the top (U shape)
        hm = np.zeros_like(comp)
        cv2.drawContours(hm, [hull], -1, 1, -1)
        deficit = (hm > 0) & (comp == 0)
        dy = (np.nonzero(deficit)[0].mean() - np.nonzero(comp)[0].mean()) / max(h, 1) if deficit.sum() > 10 else 0.0
        desc[i] = {"solidity": solidity, "aspect": aspect, "bboxFrac": (w * h) / float(sw * sh), "openTop": dy < -0.05, "area": float(a)}
    small = [i for i in ids if desc[i]["bboxFrac"] < 0.02]
    regions = []
    for i in sorted(ids, key=lambda i: -emb_area[i]):
        d = desc[i]
        x, y, w, h, a = st[i]
        if d["bboxFrac"] > 0.55 and d["solidity"] > 0.6:
            label, why = "all-over", "covers most of the photo"
        elif d["aspect"] >= 4.0:
            label, why = "border", f"long narrow band ({d['aspect']:.1f}:1)"
        elif d["solidity"] < 0.5 and d["bboxFrac"] > 0.08 and d["openTop"]:
            label, why = "neckline", f"large U/V-shaped band (solidity {d['solidity']:.2f}, open at the top)"
        elif i in small and sum(1 for j in small if 0.4 < desc[j]["area"] / max(d["area"], 1) < 2.5) >= 3:
            label, why = "butti", "one of several small, similar, scattered motifs"
        else:
            label, why = "motif", f"compact cluster (solidity {d['solidity']:.2f})"
        x0, y0 = (x * f - W / 2) * mm_px, (y * f - H / 2) * mm_px
        x1, y1 = ((x + w) * f - W / 2) * mm_px, ((y + h) * f - H / 2) * mm_px
        regions.append({"id": f"r{len(regions) + 1}", "_cc": i, "bboxMm": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                        "areaMm2": round(float(emb_area[i]) * (mm_px * f) ** 2, 1), "objectCount": 0, "label": label, "labelReason": why})
    by_cc = {r["_cc"]: r for r in regions}
    out_idx = []
    for (px, py) in obj_px:
        xi, yi = int(np.clip(px / f, 0, sw - 1)), int(np.clip(py / f, 0, sh - 1))
        r = by_cc.get(int(cc[yi, xi]))
        if r is None:  # object centre fell into a gap: nearest region by bbox centre
            best = None
            for rr in regions:
                bx = ((rr["bboxMm"][0] + rr["bboxMm"][2]) / 2) / mm_px + W / 2
                by = ((rr["bboxMm"][1] + rr["bboxMm"][3]) / 2) / mm_px + H / 2
                dd = math.hypot(bx - px, by - py)
                if best is None or dd < best[0]:
                    best = (dd, rr)
            r = best[1] if best else None
        if r is not None:
            r["objectCount"] += 1
        out_idx.append(r["id"] if r is not None else None)
    regions = [r for r in regions if r["objectCount"] > 0]
    for r in regions:
        r.pop("_cc", None)
    return regions, out_idx
