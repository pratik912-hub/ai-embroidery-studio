"""Click tool (SAM): mask -> object conversion, colour, coordinates, and the endpoint end-to-end when the model is installed."""
import base64
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import clickseg, sam  # noqa: E402


def _scene():
    """Cloth with a red ellipse (40 x 24 mm) and a green circle, 10 px/mm, 100 x 60 mm."""
    img = np.full((600, 1000, 3), (200, 215, 225), np.uint8)
    rng = np.random.default_rng(1)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    ell = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(ell, (300, 300), (200, 120), 0, 0, 360, 1, -1)
    img[ell > 0] = (40, 30, 190)
    ridges = np.zeros_like(ell)
    ridges[::6] = 1  # satin ridges: dark lines between stitches, inside the element only
    img[(ell > 0) & (ridges > 0)] = (25, 18, 120)
    cv2.circle(img, (760, 300), 100, (60, 150, 40), -1)
    return img


class MaskToObject(unittest.TestCase):
    def test_component_at_click_holes_and_mm(self):
        m = np.zeros((300, 400), np.uint8)
        cv2.circle(m, (100, 150), 60, 1, -1)
        cv2.circle(m, (100, 150), 20, 0, -1)       # real hole (ring): kept
        m[140:142, 60:62] = 0                       # pinhole (texture): filled
        cv2.circle(m, (300, 150), 40, 1, -1)       # another element: not picked
        one = clickseg.clean_mask(m, (60, 150), px_mm=10.0)
        self.assertEqual(int(one[150, 300]), 0)
        self.assertEqual(int(one[141, 61]), 1)
        outer, holes = clickseg.mask_to_rings(one, 10.0, (0, 0), 40.0, 30.0)
        self.assertEqual(len(holes), 1)
        xs, ys = [p[0] for p in outer], [p[1] for p in outer]
        # circle centre (100, 150) px -> (10 - 20, 15 - 15) = (-10, 0) mm, radius 6 mm
        self.assertAlmostEqual((max(xs) + min(xs)) / 2, -10.0, delta=0.3)
        self.assertAlmostEqual((max(ys) + min(ys)) / 2, 0.0, delta=0.3)
        self.assertAlmostEqual((max(xs) - min(xs)) / 2, 6.0, delta=0.3)

    def test_thread_colour_lit_tone_and_palette_snap(self):
        img = _scene()
        m = np.zeros(img.shape[:2], bool)
        cv2.ellipse(m.view(np.uint8), (300, 300), (200, 120), 0, 0, 360, 1, -1)
        hexc, matched = clickseg.thread_colour(img, m, 10.0, [])
        self.assertIsNone(matched)
        r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
        self.assertTrue(abs(r - 190) < 15 and abs(g - 30) < 15 and abs(b - 40) < 15, hexc)  # the thread, not the dark ridges
        hexc2, matched2 = clickseg.thread_colour(img, m, 10.0, ["#2e7d32", "#c0221e"])
        self.assertEqual(matched2, "#c0221e")
        _, far = clickseg.thread_colour(img, m, 10.0, ["#2e7d32"])
        self.assertIsNone(far)

    def test_crop_matches_pipeline(self):
        img = np.zeros((100, 200, 3), np.uint8)
        self.assertEqual(clickseg.apply_crop(img, [0.25, 0.1, 0.75, 0.9]).shape[:2], (80, 100))
        self.assertEqual(clickseg.apply_crop(img, None).shape[:2], (100, 200))


def _sq(oid, x0, y0, x1, y1, color="#c0221e", seq=0, st="tatami"):
    return {"id": oid, "name": oid, "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "holes": [], "closed": True,
            "stitchType": st, "color": color, "sequence": seq, "angle": 45, "density": 0.4, "meta": {}}


class Placement(unittest.TestCase):
    def area(self, o):
        from engine.stitches import build_geometry
        return build_geometry(o).area

    def test_fill_gaps_only_keeps_small_overlap(self):
        from engine.stitches import build_geometry
        old = _sq("a", 0, 0, 10, 10)
        r = clickseg.place(_sq("", 5, 5, 15, 15), [old], "cut-new")
        self.assertEqual(r["update"], [])
        self.assertEqual(len(r["add"]), 1)
        g = build_geometry(r["add"][0])
        self.assertTrue(70 < g.area < 80, g.area)                       # 100 minus the stitched 4.8 x 4.8
        self.assertLess(g.intersection(build_geometry(old)).area, 2.5)  # only the 0.2 mm overlap strips

    def test_already_stitched_is_refused(self):
        with self.assertRaises(ValueError):
            clickseg.place(_sq("", 2, 2, 8, 8), [_sq("a", 0, 0, 10, 10)], "cut-new")

    def test_replace_under_it_trims_and_splits_existing(self):
        old = _sq("a", 0, 0, 30, 10)
        r = clickseg.place(_sq("", 12, -2, 18, 12), [old], "cut-existing")
        self.assertEqual(len(r["update"]), 1)
        self.assertLess(self.area(dict(old, **r["update"][0])), 160)
        parts = [o for o in r["add"] if o.get("_after") == "a"]
        self.assertEqual(len(parts), 1)                                  # the far side of the cut stays its own object
        self.assertAlmostEqual(self.area(r["add"][0]), 6 * 14, delta=0.5)  # the new element itself, uncut

    def test_lines_and_outlines_are_not_cut(self):
        run = dict(_sq("r", 0, 0, 10, 10), stitchType="running")
        r = clickseg.place(_sq("", 2, 2, 8, 8), [run], "cut-new")
        self.assertAlmostEqual(self.area(r["add"][0]), 36, delta=0.5)

    def test_sewing_order(self):
        objs = [_sq("far_red", 80, 80, 90, 90, "#c0221e", 0), _sq("green", 20, 0, 30, 10, "#2e7d32", 1),
                _sq("near_red", 40, 0, 50, 10, "#c0221e", 2), _sq("green2", 60, 0, 70, 10, "#2e7d32", 3)]
        self.assertEqual(clickseg.place(_sq("", 32, 0, 38, 10, "#C0221E"), objs, "cut-new")["afterId"], "near_red")
        r = clickseg.place(_sq("", 20, 20, 26, 26, "#1e40af"), objs, "cut-new")  # new thread: after the nearby block
        self.assertEqual(r["afterId"], "green")


@unittest.skipUnless(sam.available(), "SAM model not installed")
class ClickEndToEnd(unittest.TestCase):
    def test_click_returns_the_element(self):
        img = _scene()
        key = clickseg.put_image(img)
        r = clickseg.click(img, key, 100.0, [[-20.0, 0.0, 1]], None, ["#be1e28"], None)
        self.assertTrue(r["candidates"])
        areas = [c["areaMm2"] for c in r["candidates"]]
        self.assertEqual(areas, sorted(areas))
        ell = np.pi * 20 * 12  # 754 mm^2
        best = min(r["candidates"], key=lambda c: abs(c["areaMm2"] - ell))
        self.assertLess(abs(best["areaMm2"] - ell) / ell, 0.12, areas)
        o = best["object"]
        xs = [p[0] for p in o["points"]]
        self.assertAlmostEqual(min(xs), -40.0, delta=1.5)
        self.assertAlmostEqual(max(xs), 0.0, delta=1.5)
        self.assertIn(o["stitchType"], ("tatami", "satin", "radial", "fishbone"))
        self.assertTrue(o["color"].startswith("#"))
        # the green circle is never part of the red element's answer
        self.assertTrue(all(max(p[0] for p in c["object"]["points"]) < 15 for c in r["candidates"] if c["areaMm2"] < 1500))

    def test_endpoint_resends_image_when_unknown(self):
        from fastapi import HTTPException
        import main

        def status(body):
            try:
                main.sam_click(body)
                return 200
            except HTTPException as e:
                return e.status_code
        img = _scene()
        url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
        body = {"key": "nope", "widthMm": 100.0, "heightMm": 60.0, "points": [[30.0, 0.0, 1]]}
        self.assertEqual(status(body), 409)
        d = main.sam_click(dict(body, dataUrl=url))
        self.assertTrue(d["candidates"])
        self.assertEqual(status(dict(body, key=d["key"], view=[10, -20, 50, 20])), 200)  # cached image, zoomed view
        self.assertEqual(status(dict(body, key=d["key"], points=[[90.0, 0.0, 1]])), 422)  # outside the photo


if __name__ == "__main__":
    unittest.main()
