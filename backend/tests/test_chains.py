"""Chains of repeated units: found from the photo, rebuilt as the unit at every repeat."""
import math
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.autoparams import fabric_profile  # noqa: E402
from engine.stitches import build_geometry  # noqa: E402
from pipeline import chains  # noqa: E402
from pipeline.preprocess import lab_float  # noqa: E402

PX = 8.0  # px per mm
CLOTH, THREAD = (40, 30, 150), (40, 170, 230)  # BGR: red cloth, orange thread


def _photo(kind: str, period_mm: float = 5.0, n: int = 14, leaf_w_mm: float = 2.2):
    """A gently curved row on cloth: 'leaves' = a leaf pair (left / right, slanted) every period; 'band' = an even
    satin band; returns (bgr, thread mask)."""
    H, W = int(40 * PX), int((n * period_mm + 20) * PX)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = CLOTH
    rng = np.random.default_rng(1)
    y_of = lambda x: H / 2 + 4 * PX * math.sin(x / W * math.pi)
    xs = np.arange(int(10 * PX), int(W - 10 * PX))
    pts = np.stack([xs, [y_of(x) for x in xs]], 1).astype(np.int32)
    if kind == "band":
        cv2.polylines(img, [pts], False, THREAD, int(3 * PX))
    else:
        cv2.polylines(img, [pts], False, THREAD, max(2, int(0.5 * PX)))  # the stem the leaves grow from
        for i in range(n):
            x = (10 + (i + 0.5) * period_mm) * PX
            y = y_of(x)
            for side in (-1, 1):
                c = (int(x - 0.6 * PX), int(y + side * 1.6 * PX))
                cv2.ellipse(img, c, (int(2.7 * PX), int(leaf_w_mm / 2 * PX)), -side * 40, 0, 360, THREAD, -1)
                cv2.ellipse(img, c, (int(2.7 * PX), int(leaf_w_mm / 2 * PX)), -side * 40, 0, 360, (20, 110, 170), 1)
    noise = rng.normal(0, 4, img.shape)
    img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    lab = lab_float(img)
    t = lab_float(np.uint8([[THREAD]]))[0, 0]
    f = lab_float(np.uint8([[CLOTH]]))[0, 0]
    mask = np.linalg.norm(lab - t, axis=2) < np.linalg.norm(lab - f, axis=2)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0  # units fuse
    return img, mask, lab, [tuple(t)], [tuple(f)]


def _find(kind, **kw):
    img, mask, lab, threads, fabric = _photo(kind, **kw)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = mask.shape
    to_mm = lambda p: [[(float(x) - W / 2) / PX, (float(y) - H / 2) / PX] for x, y in p]
    chs = chains.find_chains({0: mask}, gray, lab, threads, fabric, PX)
    return chs, gray, to_mm, mask


class FindChains(unittest.TestCase):
    def test_leaf_chain_period_and_units(self):
        chs, gray, to_mm, mask = _find("leaves")
        self.assertEqual(len(chs), 1)
        self.assertAlmostEqual(chs[0]["P"] / PX, 5.0, delta=0.25)
        units = chains.chain_units(chs[0], gray, PX, to_mm, "#e6aa28", fabric_profile(None), "test", "c1")
        # one object per repeat at least (a leaf pair, or each leaf), not one fused row
        self.assertGreaterEqual(len(units), 10)
        areas = []
        for u in units:
            g = build_geometry(u)
            self.assertIsNotNone(g)
            areas.append(g.area)
            self.assertEqual(u["meta"]["chain"], "c1")
        self.assertLess(max(areas), 25.0)  # a repeat is ~17 mm2; the whole row ~250 mm2
        # together they cover the thread of the matched repeats (not the cloth between them)
        thread_mm2 = float(mask.sum()) / PX / PX * len(chs[0]["starts"]) / 14
        self.assertGreater(sum(areas), 0.7 * thread_mm2)
        self.assertLess(sum(areas), 1.3 * thread_mm2)

    def test_plain_band_is_not_a_chain(self):
        chs, gray, to_mm, _ = _find("band")
        units = [chains.chain_units(c, gray, PX, to_mm, "#e6aa28", fabric_profile(None), "test", "c") for c in chs]
        self.assertTrue(all(not u for u in units))

    def test_units_too_thin_for_satin_are_left_alone(self):
        chs, gray, to_mm, _ = _find("leaves", leaf_w_mm=0.6)
        units = [chains.chain_units(c, gray, PX, to_mm, "#e6aa28", fabric_profile(None), "test", "c") for c in chs]
        self.assertTrue(all(not u for u in units))


class Rebuild(unittest.TestCase):
    def test_fused_blob_replaced_other_threads_kept(self):
        chs, gray, to_mm, mask = _find("leaves")
        H, W = mask.shape
        cnt = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        blob = {"id": "b", "closed": True, "points": to_mm(cnt.reshape(-1, 2)), "holes": [], "color": "#e6aa28",
                "stitchType": "tatami", "meta": {"kind": "body"}}
        other = dict(blob, id="o", color="#ffffff")
        objs = [blob, other]
        st = chains.rebuild(objs, chs, gray, PX, to_mm, ["#e6aa28"], fabric_profile(None), "test", 1.0)
        self.assertEqual(st["chains"], 1)
        ids = [o["id"] for o in objs]
        self.assertNotIn("b", ids)   # the fused row is replaced by its units
        self.assertIn("o", ids)      # another thread in the same place is not touched
        self.assertEqual(sum(1 for o in objs if o["meta"].get("chain")), st["units"])


if __name__ == "__main__":
    unittest.main()
