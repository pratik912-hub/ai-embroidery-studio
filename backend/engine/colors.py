"""Small colour utilities (sRGB hex <-> CIELAB, delta-E 76) and palette reduction."""
from __future__ import annotations

from typing import Dict, List
import math


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(c)))) for c in rgb)


def rgb_to_lab(rgb):
    def f(c):
        c /= 255.0
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
    r, g, b = (f(c) for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    def t(v):
        return v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116
    fx, fy, fz = t(x), t(y), t(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def delta_e(h1: str, h2: str) -> float:
    a, b = rgb_to_lab(hex_to_rgb(h1)), rgb_to_lab(hex_to_rgb(h2))
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def reduce_palette(weights: Dict[str, float], n: int) -> Dict[str, str]:
    """Greedy agglomerative merge of colours (weighted by e.g. stitch count) down to n colours.
    Returns mapping old_hex -> new_hex."""
    clusters = [{"members": [c], "w": max(w, 1e-6), "rep": c} for c, w in weights.items()]
    while len(clusters) > max(n, 1):
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = delta_e(clusters[i]["rep"], clusters[j]["rep"]) * min(clusters[i]["w"], clusters[j]["w"]) ** 0.25
                if best is None or d < best[0]:
                    best = (d, i, j)
        _, i, j = best
        a, b = clusters[i], clusters[j]
        rep = a["rep"] if a["w"] >= b["w"] else b["rep"]  # keep the dominant (real) colour
        clusters[i] = {"members": a["members"] + b["members"], "w": a["w"] + b["w"], "rep": rep}
        clusters.pop(j)
    out = {}
    for c in clusters:
        for m in c["members"]:
            out[m] = c["rep"]
    return out
