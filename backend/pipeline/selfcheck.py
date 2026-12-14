"""Self-check after auto-digitizing: the pipeline grades its own result against the photo and the machine's limits.

General rules only (nothing tuned to a particular design):
  * coverage   - every embroidered pixel of the photo should be covered by an object; uncovered blobs are listed
  * extra      - object footprint lying on bare fabric (stitches where the photo shows none)
  * thickness  - places where 3+ fill layers stack up (hard, bullet-proof embroidery, needle breaks)
  * breaks     - same-colour line ends that face each other across a short gap (a line that should be continuous)
Every finding carries a location (bbox in mm) so the editor can zoom to it.
"""
from __future__ import annotations

import math
from typing import Dict, List

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString

from engine.stitches import build_geometry


def object_footprint(o: dict):
    """Shapely geometry (mm) covered by an object's stitches (fills: outline minus holes; lines: buffered centre line)."""
    pts = o.get("points") or []
    if len(pts) < 2:
        return None
    if o.get("closed", True):
        return build_geometry(o)
    if o.get("stitchType") in ("satin", "zigzag"):
        w = float(o.get("strokeWidth", 1.0))
    else:
        w = float((o.get("meta") or {}).get("widthMm") or 0.5)
    try:
        return LineString(pts).buffer(max(w / 2, 0.25), cap_style=1, join_style=1)
    except Exception:
        return None


def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def rasterise(objects: List[dict], W: int, H: int, mm_px: float, fills_only: bool = False):
    """(coverage mask uint8, fill-layer count int16) at the working resolution. Coordinates: mm, origin at the image centre."""
    cov = np.zeros((H, W), np.uint8)
    layers = np.zeros((H, W), np.int16)
    T = [1 / mm_px, 0, 0, 1 / mm_px, W / 2, H / 2]
    for o in objects:
        if fills_only and not o.get("closed", True):
            continue
        g = object_footprint(o)
        if g is None or g.is_empty:
            continue
        g = affinity.affine_transform(g, T)
        x0, y0, x1, y1 = g.bounds
        x0, y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
        x1, y1 = min(int(math.ceil(x1)) + 1, W), min(int(math.ceil(y1)) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        loc = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for p in _polys(g):
            ext = np.round(np.asarray(p.exterior.coords) - (x0, y0)).astype(np.int32)
            cv2.fillPoly(loc, [ext], 1)
            for hole in p.interiors:
                cv2.fillPoly(loc, [np.round(np.asarray(hole.coords) - (x0, y0)).astype(np.int32)], 0)
        cov[y0:y1, x0:x1] |= loc
        if o.get("closed", True) and o.get("stitchType") in ("satin", "tatami", "fishbone", "radial"):
            layers[y0:y1, x0:x1] += loc
    return cov, layers


def _blobs(mask: np.ndarray, mm_px: float, min_mm2: float, W: int, H: int, colour_of=None, limit: int = 12) -> List[dict]:
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] * mm_px * mm_px
        if a < min_mm2:
            continue
        x, y, w, h = st[i, :4]
        rec = {"areaMm2": round(float(a), 1),
               "bboxMm": [round((x - W / 2) * mm_px, 1), round((y - H / 2) * mm_px, 1), round((x + w - W / 2) * mm_px, 1), round((y + h - H / 2) * mm_px, 1)]}
        if colour_of is not None:
            rec["color"] = colour_of(cc == i)
        out.append(rec)
    out.sort(key=lambda r: -r["areaMm2"])
    return out[:limit]


def _end_tan(P: np.ndarray, at_end: bool, arc: float = 1.5) -> np.ndarray:
    pts = P[::-1] if at_end else P
    acc, q = 0.0, pts[1]
    for a, b in zip(pts, pts[1:]):
        acc += float(np.linalg.norm(b - a))
        q = b
        if acc >= arc:
            break
    v = pts[0] - q
    return v / (np.linalg.norm(v) + 1e-9)


def line_breaks(objects: List[dict], max_gap_mm: float = 4.0) -> List[dict]:
    """Same-colour line ends that face each other (<= 30 deg) across a gap <= max_gap: probably one line cut in two."""
    ends = []
    for i, o in enumerate(objects):
        if o.get("closed", True) or len(o.get("points") or []) < 2:
            continue
        P = np.asarray(o["points"], float)
        ends.append((i, (o.get("color") or "").lower(), P[0], _end_tan(P, False)))
        ends.append((i, (o.get("color") or "").lower(), P[-1], _end_tan(P, True)))
    c30 = math.cos(math.radians(30))
    out = []
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            ia, ca, pa, da = ends[a]
            ib, cb, pb, db = ends[b]
            if ia == ib or ca != cb:
                continue
            g = pb - pa
            gl = float(np.linalg.norm(g))
            if gl > max_gap_mm or gl < 1e-6:
                continue
            u = g / gl
            if da @ u > c30 and -(db @ u) > c30:
                m = (pa + pb) / 2
                out.append({"gapMm": round(gl, 1), "color": ca, "objectIds": [objects[ia].get("id"), objects[ib].get("id")],
                            "bboxMm": [round(m[0] - 3, 1), round(m[1] - 3, 1), round(m[0] + 3, 1), round(m[1] + 3, 1)]})
    return out


def self_check(objects: List[dict], emb: np.ndarray, mm_px: float, colour_of=None, min_area_mm2: float = 2.0) -> Dict:
    """Grade the digitized objects against the photo's embroidery mask `emb` (bool, working resolution)."""
    H, W = emb.shape
    cov, layers = rasterise(objects, W, H, mm_px)
    r_tol = max(1, int(round(0.3 / mm_px)))
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tol + 1, 2 * r_tol + 1))
    emb8 = emb.astype(np.uint8)
    cov_d = cv2.dilate(cov, k_tol)
    emb_d = cv2.dilate(emb8, k_tol)
    r_open = max(1, int(round(0.4 / mm_px)))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    missed = cv2.morphologyEx(((emb8 > 0) & (cov_d == 0)).astype(np.uint8), cv2.MORPH_OPEN, k_open)
    extra = cv2.morphologyEx(((cov > 0) & (emb_d == 0)).astype(np.uint8), cv2.MORPH_OPEN, k_open)
    thick = cv2.morphologyEx((layers >= 3).astype(np.uint8), cv2.MORPH_OPEN, k_open)
    n_emb = max(int(emb8.sum()), 1)
    n_cov = max(int(cov.sum()), 1)
    coverage = 100.0 * float(((emb8 > 0) & (cov_d > 0)).sum()) / n_emb
    extra_pct = 100.0 * float(extra.sum()) / n_cov
    thick_mm2 = float(thick.sum()) * mm_px * mm_px
    breaks = line_breaks(objects)
    missed_list = _blobs(missed, mm_px, min_area_mm2, W, H, colour_of)
    extra_list = _blobs(extra, mm_px, 2 * min_area_mm2, W, H)
    thick_list = _blobs(thick, mm_px, min_area_mm2, W, H)
    # one 0-100 score: coverage dominates; extras, thick stacks and line breaks cost points
    score = coverage - 0.5 * extra_pct - min(10.0, 0.5 * thick_mm2 / max(n_emb * mm_px * mm_px / 100, 1)) - min(10.0, 1.0 * len(breaks))
    return {"score": round(max(0.0, min(100.0, score)), 1), "coveragePct": round(coverage, 1), "extraPct": round(extra_pct, 1),
            "thickMm2": round(thick_mm2, 1), "missed": missed_list, "extra": extra_list, "thick": thick_list, "breaks": breaks[:12],
            "breakCount": len(breaks), "_masks": (missed, extra, thick)}
