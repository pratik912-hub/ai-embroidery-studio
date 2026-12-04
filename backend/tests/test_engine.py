"""Run:  .venv/bin/python -m unittest discover -s backend/tests -v"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from collections import Counter

from engine.compile import STITCH, compile_stream, design_stats, get_stitches
from engine.export import decode_dst, export_machine, export_svg
from engine.optimize import optimize_order
from engine.stitches import generate_object_stitches
from pipeline.analyze import run_pipeline
from pipeline.sample import make_sample_flower


def obj(**k):
    base = dict(id="a", points=[[0, 0], [20, 0], [20, 10], [0, 10]], closed=True, holes=[], stitchType="tatami", angle=0, density=0.4,
                underlay="none", stitchLength=3.5, strokeWidth=2, pullComp=0.2, color="#ff0000", sequence=0, visible=True)
    base.update(k)
    return base


class StitchTests(unittest.TestCase):
    def test_tatami_rows_follow_density(self):
        r = generate_object_stitches(obj())
        ys = sorted({round(p[1], 1) for p in r["top"]})
        self.assertAlmostEqual(len(ys), 25, delta=2)  # 10 mm / 0.4 mm
        self.assertTrue(all(0 <= p[0] <= 20 and 0 <= p[1] <= 10 for p in r["top"]))

    def test_satin_spans_width(self):
        r = generate_object_stitches(obj(stitchType="satin", angle=90, followShape=False))  # fixed angle: stitches across the 10 mm height
        longest = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(r["top"], r["top"][1:]) if b[2] == 0 and abs(b[0] - a[0]) < 1e-6)
        self.assertGreater(longest, 9.5)

    def test_turning_satin_is_split_and_follows_curve(self):
        import math as m
        # 30 mm long, 10 mm wide rectangle: turning satin crosses the 10 mm width, split into pieces <= 7 mm
        r = generate_object_stitches(obj(stitchType="satin", points=[[0, 0], [30, 0], [30, 10], [0, 10]], satinSplit=7))
        segs = [m.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(r["top"], r["top"][1:]) if b[2] == 0]
        self.assertLessEqual(max(segs), 7.01)
        # stitches run across (mostly vertical), not along the long axis
        dy = [abs(b[1] - a[1]) for a, b in zip(r["top"], r["top"][1:]) if b[2] == 0]
        dx = [abs(b[0] - a[0]) for a, b in zip(r["top"], r["top"][1:]) if b[2] == 0]
        self.assertGreater(sum(dy), 3 * sum(dx))

    def test_hole_is_respected(self):
        r = generate_object_stitches(obj(holes=[[[5, 3], [15, 3], [15, 7], [5, 7]]]))
        self.assertFalse(any(6 < p[0] < 14 and 3.5 < p[1] < 6.5 for p in r["top"]))

    def test_running_and_zigzag(self):
        self.assertGreater(generate_object_stitches(obj(stitchType="running", closed=False, points=[[0, 0], [30, 0]]))["count"], 8)
        z = generate_object_stitches(obj(stitchType="zigzag", closed=False, points=[[0, 0], [30, 0]], strokeWidth=3))
        self.assertTrue(all(abs(abs(p[1]) - 1.5) < 0.02 for p in z["top"]))

    def test_fishbone_two_slanted_halves(self):
        leaf = obj(stitchType="fishbone", angle=0, points=[[0, 0], [10, -4], [20, 0], [10, 4]])
        r = generate_object_stitches(leaf)
        self.assertGreater(r["count"], 20)
        # stitches on the upper half and the lower half slant in opposite directions
        segs = [(a, b) for a, b in zip(r["top"], r["top"][1:]) if b[2] == 0 and abs(b[1] - a[1]) > 1]
        up = [(b[0] - a[0], b[1] - a[1]) for a, b in segs if (a[1] + b[1]) / 2 < -0.5]
        lo = [(b[0] - a[0], b[1] - a[1]) for a, b in segs if (a[1] + b[1]) / 2 > 0.5]
        self.assertTrue(up and lo)
        su = np.sign(np.median([dx * dy for dx, dy in up]))
        sl = np.sign(np.median([dx * dy for dx, dy in lo]))
        self.assertNotEqual(su, sl)

    def test_underlay_added(self):
        self.assertGreater(len(generate_object_stitches(obj(underlay="edge"))["underlay"]), 5)


class ExportTests(unittest.TestCase):
    def design(self):
        return {"name": "t", "objects": [obj(), obj(id="b", color="#00ff00", sequence=1, points=[[0, 15], [20, 15], [20, 25], [0, 25]])]}

    def test_dst_roundtrip_and_orientation(self):
        d = self.design()
        s = design_stats(d)
        v = decode_dst(export_machine(d, "dst"))
        self.assertTrue(v["ended"])
        self.assertEqual(v["stitches"], s["stitches"])
        self.assertEqual(v["colorChanges"], 1)
        self.assertAlmostEqual(v["widthMm"], 20, delta=0.6)
        self.assertAlmostEqual(v["heightMm"], 25, delta=0.6)

    def test_long_stitches_are_split_not_dropped(self):
        d = {"objects": [obj(stitchType="running", closed=False, points=[[0, 0], [30, 0]], stitchLength=25)]}
        s = design_stats(d)
        self.assertLessEqual(s["maxStitchMm"], 12.1)
        self.assertEqual(decode_dst(export_machine(d, "dst"))["stitches"], s["stitches"])

    def test_other_formats_and_svg(self):
        for f in ("pes", "exp", "jef", "vp3"):
            self.assertGreater(len(export_machine(self.design(), f)), 100)
        self.assertIn("<svg", export_svg(self.design()))

    def test_sequence_optimiser_keeps_overlap_order(self):
        a = obj(id="big", sequence=0, color="#111111")
        b = obj(id="small", sequence=1, color="#222222", points=[[5, 3], [10, 3], [10, 7], [5, 7]])
        c = obj(id="far", sequence=2, color="#111111", points=[[50, 0], [60, 0], [60, 10], [50, 10]])
        order = optimize_order([a, b, c])
        self.assertLess(order.index("big"), order.index("small"))


class PipelineTests(unittest.TestCase):
    def test_sample_flower_pipeline(self):
        img = make_sample_flower()
        r = run_pipeline(cv2.imencode(".png", img)[1].tobytes(), 100, 6, 3, demo=True)
        cats = {o["category"] for o in r["objects"]}
        self.assertGreaterEqual(len(r["objects"]), 8)
        self.assertTrue({"leaf", "petal"} <= cats)
        self.assertEqual(len(r["analysis"]["stages"]), 12)
        self.assertTrue(all(o["meta"]["source"] == "demo" for o in r["objects"]))


class DetailPipelineTests(unittest.TestCase):
    def test_garment_photo_style_image(self):
        """Synthetic 'garment photo': olive fabric with a smooth fold, a petal with a white running-stitch outline, a stem line and sequins."""
        from pipeline.digitize import run_pipeline as run2
        rng = np.random.RandomState(0)
        img = np.full((700, 600, 3), (30, 130, 120), np.uint8)  # olive fabric (BGR)
        img = np.clip(img.astype(int) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        cv2.ellipse(img, (120, 120), (90, 30), 30, 0, 360, (20, 95, 90), -1)  # smooth darker fold (not embroidery)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        petal = cv2.ellipse2Poly((300, 300), (40, 110), 0, 0, 360, 4)
        cv2.fillPoly(img, [petal], (120, 70, 190))
        for y in range(200, 420, 6):  # thread texture
            cv2.line(img, (262, y), (338, y + 10), (100, 55, 165), 1)
        for i in range(0, len(petal) - 1, 2):  # dashed white kantha outline
            cv2.line(img, tuple(int(v) for v in petal[i]), tuple(int(v) for v in petal[i + 1]), (235, 235, 235), 4)
        for y in range(415, 650, 14):  # dashed white stem
            cv2.line(img, (300, y), (300, y + 9), (235, 235, 235), 4)
        for (x, y) in [(80, 450), (500, 150), (480, 520)]:
            cv2.circle(img, (x, y), 5, (150, 200, 215), -1)  # sequins
        r = run2(cv2.imencode(".png", img)[1].tobytes(), 150, 8, 1.0)
        kinds = Counter(o["meta"]["kind"] for o in r["objects"])
        types = Counter(o["stitchType"] for o in r["objects"])
        self.assertGreaterEqual(kinds["body"], 1)
        self.assertGreaterEqual(kinds["line"], 1)
        self.assertGreaterEqual(kinds["dot"], 3)
        self.assertGreaterEqual(types["fishbone"], 1)
        # the smooth fabric fold must not become an object
        fold_x = (120 - 300) * 150 / 600
        self.assertFalse(any(o["closed"] and abs(np.mean([p[0] for p in o["points"]]) - fold_x) < 15 and o["meta"]["kind"] == "body" for o in r["objects"]))


if __name__ == "__main__":
    unittest.main()
