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
        pull = 0.5 * obj()["pullComp"]  # tatami rows overshoot the outline by half the pull compensation
        self.assertTrue(all(-pull - 0.01 <= p[0] <= 20 + pull + 0.01 and 0 <= p[1] <= 10 for p in r["top"]))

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




def _textured_fill(img, mask, base_bgr, rng, period=5, angle_deg=30, amp=45):
    """Paint `mask` with a thread-like texture: parallel ridges (satin/darning floss) in `base_bgr`."""
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.deg2rad(angle_deg)
    ridge = np.cos(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / period)
    shade = (ridge * amp / 2 + rng.normal(0, 6, (H, W)))[..., None]
    col = np.clip(np.array(base_bgr, float)[None, None] + shade, 0, 255).astype(np.uint8)
    img[mask > 0] = col[mask > 0]
    return img


class DetectionTests(unittest.TestCase):
    """Detection on synthetic 'photos' with properties of real garment photos (texture, shading, print, coverage)."""

    def run2(self, img, **kw):
        from pipeline.digitize import run_pipeline as run2
        return run2(cv2.imencode(".png", img)[1].tobytes(), kw.pop("w", 150), kw.pop("colors", 8), kw.pop("mm2", 1.0), **kw)

    def test_line_width_measured_per_line(self):
        """Two lines of different thickness: each gets its own measured width -> running vs a bolder stitch."""
        rng = np.random.RandomState(1)
        img = np.clip(np.full((700, 700, 3), (225, 228, 232), float) + rng.normal(0, 3, (700, 700, 3)), 0, 255).astype(np.uint8)
        thin = np.zeros((700, 700), np.uint8)
        cv2.line(thin, (100, 150), (600, 200), 1, 3)      # ~0.65 mm at 150 mm / 700 px
        wide = np.zeros((700, 700), np.uint8)
        cv2.line(wide, (100, 450), (600, 520), 1, 6)      # ~1.3 mm
        _textured_fill(img, thin, (60, 40, 170), rng, period=3)
        _textured_fill(img, wide, (150, 60, 30), rng, period=4)
        r = self.run2(img)
        lines = [o for o in r["objects"] if o["meta"]["kind"] == "line"]
        self.assertGreaterEqual(len(lines), 2, [(o["meta"]["kind"], o["category"]) for o in r["objects"]])
        top = min(lines, key=lambda o: np.mean([p[1] for p in o["points"]]))
        bottom = max(lines, key=lambda o: np.mean([p[1] for p in o["points"]]))
        self.assertLess(top["meta"]["widthMm"], 1.0)
        # measured widths carry ~0.2 mm blur bias on thin lines; the order and the stitch choice are what matter
        self.assertGreater(bottom["meta"]["widthMm"], top["meta"]["widthMm"] + 0.15)
        self.assertIn(top["stitchType"], ("running", "triple"))
        self.assertIn(bottom["stitchType"], ("triple", "satin"))
        if bottom["stitchType"] == "satin":
            self.assertAlmostEqual(bottom["strokeWidth"], bottom["meta"]["widthMm"], delta=0.3)

    def test_sheen_and_specks_do_not_fragment_a_motif(self):
        """A textured petal with sheen highlights + scattered noise specks stays a handful of objects."""
        rng = np.random.RandomState(2)
        img = np.clip(np.full((700, 700, 3), (40, 40, 45), float) + rng.normal(0, 3, (700, 700, 3)), 0, 255).astype(np.uint8)
        m = np.zeros((700, 700), np.uint8)
        cv2.ellipse(m, (350, 350), (200, 90), 20, 0, 360, 1, -1)
        _textured_fill(img, m, (90, 70, 200), rng, period=4, amp=70)  # strong sheen bands
        for _ in range(60):  # 1-2 px noise specks on the fabric
            x, y = rng.randint(0, 700, 2)
            if m[y, x] == 0:
                cv2.circle(img, (int(x), int(y)), 1, (200, 200, 200), -1)
        r = self.run2(img)
        bodies = [o for o in r["objects"] if o["meta"]["kind"] == "body"]
        self.assertGreaterEqual(len(bodies), 1)
        self.assertLessEqual(len(r["objects"]), 6)

    def test_full_coverage_work_is_not_removed_as_fabric(self):
        """Phulkari-like photo: the whole frame is textured floss in 3 colours -> nothing is treated as fabric."""
        rng = np.random.RandomState(3)
        img = np.zeros((600, 600, 3), np.uint8)
        cols = [(40, 170, 220), (180, 120, 30), (60, 40, 170)]
        for i in range(6):
            for j in range(6):
                m = np.zeros((600, 600), np.uint8)
                m[i * 100:(i + 1) * 100, j * 100:(j + 1) * 100] = 1
                _textured_fill(img, m, cols[(i + j) % 3], rng, period=4, angle_deg=45 if (i + j) % 2 else -45, amp=60)
        r = self.run2(img)
        self.assertTrue(r["analysis"]["detection"]["fullCoverage"])
        from engine.stitches import build_geometry
        area = sum(build_geometry(o).area for o in r["objects"] if o["closed"] and build_geometry(o) is not None)
        self.assertGreater(area, 0.6 * 150 * 150)

    def test_flat_print_is_not_digitized_but_embroidery_is(self):
        """Large smooth printed blobs (distinct colour, no thread texture) next to a textured embroidered motif."""
        rng = np.random.RandomState(4)
        img = np.clip(np.full((800, 800, 3), (200, 200, 205), float) + rng.normal(0, 2, (800, 800, 3)), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        for c in [(150, 150), (650, 150), (150, 650)]:  # printed motifs: flat ochre, soft edges
            cv2.circle(img, c, 70, (40, 150, 200), -1)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        m = np.zeros((800, 800), np.uint8)
        cv2.ellipse(m, (560, 560), (120, 60), -30, 0, 360, 1, -1)
        _textured_fill(img, m, (50, 40, 180), rng, period=4, amp=80)
        r = self.run2(img, w=160)
        mm = 160 / 800

        def near(o, cx, cy, rad):
            p = np.array(o["points"])
            return np.hypot(p[:, 0].mean() - (cx - 400) * mm, p[:, 1].mean() - (cy - 400) * mm) < rad

        self.assertTrue(any(near(o, 560, 560, 15) for o in r["objects"]))
        printed = [o for o in r["objects"] if any(near(o, cx, cy, 12) for cx, cy in [(150, 150), (650, 150), (150, 650)])]
        self.assertTrue(all(o["meta"]["confidence"] < 0.45 for o in printed), [o["meta"]["confidence"] for o in printed])
        self.assertLessEqual(len(printed), 1)

    def test_regions_reported_for_separate_embroidery_areas(self):
        rng = np.random.RandomState(5)
        img = np.clip(np.full((700, 900, 3), (60, 110, 40), float) + rng.normal(0, 3, (700, 900, 3)), 0, 255).astype(np.uint8)
        band = np.zeros((700, 900), np.uint8)
        band[600:660, 40:860] = 1          # border band at the bottom
        _textured_fill(img, band, (40, 200, 230), rng, period=4)
        for (x, y) in [(200, 200), (450, 200), (700, 200)]:  # three scattered butti
            m = np.zeros((700, 900), np.uint8)
            cv2.circle(m, (x, y), 30, 1, -1)
            _textured_fill(img, m, (200, 80, 160), rng, period=3)
        r = self.run2(img, w=180)
        regs = r["analysis"]["regions"]
        self.assertGreaterEqual(len(regs), 4)
        for g in regs:
            self.assertEqual(len(g["bboxMm"]), 4)
            self.assertGreater(g["objectCount"], 0)
        labels = Counter(g["label"] for g in regs)
        self.assertGreaterEqual(labels["border"], 1)
        self.assertGreaterEqual(labels["butti"], 3)

    def test_garment_isolated_from_hanger_and_wall(self):
        """Whole-garment photo: cloth on a wall with a hanger and a clip touching the frame -> only the work on the
        cloth is digitized and the props do not use up thread colours."""
        rng = np.random.RandomState(6)
        H, W = 900, 700
        img = np.clip(np.full((H, W, 3), (222, 224, 226), float) + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)
        cloth = np.zeros((H, W), np.uint8)
        cv2.fillPoly(cloth, [np.array([[90, 170], [610, 170], [640, 899], [60, 899]], np.int32)], 1)
        _textured_fill(img, cloth, (40, 170, 180), rng, period=3, angle_deg=90, amp=14)   # ribbed yellow-green cloth
        cv2.rectangle(img, (260, 0), (440, 230), (245, 246, 248), -1)                     # hanger (touches the top)
        cv2.rectangle(img, (275, 15), (425, 215), (200, 202, 206), 3)
        cv2.rectangle(img, (560, 140), (600, 200), (25, 25, 30), -1)                       # black clip
        for cx, cy in [(220, 450), (480, 450), (350, 700)]:
            m = np.zeros((H, W), np.uint8)
            cv2.circle(m, (cx, cy), 60, 1, -1)
            _textured_fill(img, m, (60, 40, 170), rng, period=4, amp=70)
        r = self.run2(img, w=200)
        mm = 200 / W
        cys = [np.mean([p[1] for p in o["points"]]) / mm + H / 2 for o in r["objects"]]
        cxs = [np.mean([p[0] for p in o["points"]]) / mm + W / 2 for o in r["objects"]]
        self.assertGreaterEqual(len(r["objects"]), 3)
        on_props = [(x, y) for x, y in zip(cxs, cys) if y < 160 or (250 < x < 450 and y < 240)]
        self.assertEqual(on_props, [])
        self.assertTrue(any("garment isolated" in n for n in r["analysis"]["detection"]["notes"]))

    def test_dark_border_pink_fill_and_light_ribs_stay_distinct(self):
        """Kurti flower: dark-red scalloped border, pink petals with light-pink ribs, orange centre - mostly a
        lightness difference, but they are different threads and must not be merged into one blob."""
        rng = np.random.RandomState(7)
        H, W = 800, 800
        img = np.clip(np.full((H, W, 3), (40, 170, 180), float) + rng.normal(0, 3, (H, W, 3)), 0, 255).astype(np.uint8)
        ring = np.zeros((H, W), np.uint8)
        cv2.circle(ring, (400, 400), 230, 1, -1)
        inner = np.zeros((H, W), np.uint8)
        cv2.circle(inner, (400, 400), 200, 1, -1)
        ring[inner > 0] = 0
        _textured_fill(img, ring, (55, 35, 150), rng, period=4, amp=40)            # dark red border (~4.5 mm)
        _textured_fill(img, inner, (125, 105, 225), rng, period=4, amp=40)          # pink
        ribs = np.zeros((H, W), np.uint8)
        for a in range(0, 360, 30):
            t = np.deg2rad(a)
            cv2.line(ribs, (int(400 + 70 * np.cos(t)), int(400 + 70 * np.sin(t))), (int(400 + 180 * np.cos(t)), int(400 + 180 * np.sin(t))), 1, 9)
        _textured_fill(img, ribs, (185, 175, 240), rng, period=4, amp=30)           # light pink ribs (~2 mm)
        core = np.zeros((H, W), np.uint8)
        cv2.circle(core, (400, 400), 45, 1, -1)
        _textured_fill(img, core, (40, 110, 230), rng, period=4, amp=40)           # orange centre
        r = self.run2(img, w=100)
        cols = Counter(o["color"] for o in r["objects"])
        self.assertGreaterEqual(len(cols), 4, cols)

        def lab(hexc):
            b = np.uint8([[[int(hexc[5:7], 16), int(hexc[3:5], 16), int(hexc[1:3], 16)]]])
            return cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
        Ls = sorted(lab(c)[0] for c in cols)
        self.assertGreater(Ls[-1] - Ls[0], 60)   # darkest (border) and lightest (ribs) both survive


if __name__ == "__main__":
    unittest.main()
