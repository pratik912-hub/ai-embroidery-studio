"""Construction tests: band networks (borders/rings/spokes), radial satin, and true zig-zag satin."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from engine.autoparams import auto_params  # noqa: E402
from engine.stitches import generate_object_stitches  # noqa: E402


def as_obj(g, **kw):
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda q: q.area)
    return {"id": "t", "points": [list(c) for c in g.exterior.coords[:-1]], "holes": [[list(c) for c in r.coords[:-1]] for r in g.interiors],
            "closed": True, "color": "#aa2233", "meta": {}, **kw}


def scallop(R, amp, n, m=360):
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    r = R + amp * np.abs(np.sin(n * t / 2))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def wheel():
    outer = Polygon(scallop(26, 4, 6))
    ring = outer.difference(outer.buffer(-3))
    spokes = unary_union([LineString([(0, 0), (28 * math.cos(a), 28 * math.sin(a))]).buffer(1.2)
                          for a in np.radians(np.arange(0, 360, 60) + 30)]).intersection(outer)
    hub = Point(0, 0).buffer(7).difference(Point(0, 0).buffer(4.5))
    return unary_union([ring, spokes, hub]).difference(Point(0, 0).buffer(4.5))


def segs(pts):
    return [(a, b) for a, b in zip(pts, pts[1:]) if b[2] == 0]


class ConstructionTests(unittest.TestCase):
    def test_border_network_is_satin_branches_without_jumps(self):
        g = wheel()
        o = auto_params(as_obj(g))
        self.assertEqual(o["stitchType"], "satin")
        self.assertEqual(o["meta"].get("construction"), "band")
        r = generate_object_stitches(o)
        top = r["top"]
        self.assertGreater(r["count"], 500)
        self.assertEqual(sum(1 for p in top if p[2] == 1), 0, "branching sequence should need no jumps")
        # every spoke is covered: stitches near the middle of each spoke
        P = np.array([p[:2] for p in top])
        for a in np.radians(np.arange(0, 360, 60) + 30):
            mid = np.array([16 * math.cos(a), 16 * math.sin(a)])
            self.assertLess(np.min(np.hypot(*(P - mid).T)), 1.0)
        # stitches stay on the shape (pull comp allowance)
        big = g.buffer(0.6)
        inside = np.mean([big.contains(Point(x, y)) for x, y in P])
        self.assertGreater(inside, 0.97)
        # satin across the band: stitches mostly ~band width, never longer than the split length
        L = [math.dist(a[:2], b[:2]) for a, b in segs(top)]
        self.assertLessEqual(max(L), 7.05)
        self.assertGreater(np.median(L), 2.0)

    def test_u_band_is_covered_to_both_tips(self):
        path = [(-40, 40), (-40, 75), (-25, 88), (25, 88), (40, 75), (40, 40)]
        g = LineString(path).buffer(2.0, cap_style=2, join_style=1)
        o = as_obj(g, stitchType="satin", followShape=True, density=0.4, underlay="center", pullComp=0.2)
        P = np.array([p[:2] for p in generate_object_stitches(o)["top"]])
        for tip in ((-40, 41), (40, 41)):
            self.assertLess(np.min(np.hypot(*(P - np.array(tip)).T)), 1.5, f"tip {tip} not stitched")

    def test_ring_is_closed_satin(self):
        g = Point(0, 0).buffer(12).difference(Point(0, 0).buffer(9))
        o = auto_params(as_obj(g))
        self.assertEqual(o["stitchType"], "satin")
        top = generate_object_stitches(o)["top"]
        P = np.array([p[:2] for p in top])
        ang = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        hist, _ = np.histogram(ang, bins=36, range=(-180, 180))
        self.assertTrue((hist > 0).all(), "ring has an unstitched sector")

    def test_round_flower_gets_radial_satin_pointing_at_centre(self):
        g = Polygon(scallop(9, 2.0, 8)).difference(Point(0, 0).buffer(3))
        o = auto_params(as_obj(g, category="flower"))
        self.assertEqual(o["stitchType"], "radial")
        top = generate_object_stitches(o)["top"]
        good = tot = 0
        for a, b in segs(top):
            v = np.array(b[:2]) - np.array(a[:2])
            if np.linalg.norm(v) < 1.5:
                continue
            m = (np.array(a[:2]) + np.array(b[:2])) / 2
            cosang = abs(v @ m) / (np.linalg.norm(v) * np.linalg.norm(m) + 1e-9)
            tot += 1
            good += cosang > math.cos(math.radians(25))
        self.assertGreater(tot, 50)
        self.assertGreater(good / tot, 0.85)

    def test_satin_is_true_zigzag_without_edge_micro_stitches(self):
        for follow in (True, False):
            o = {"id": "s", "points": [[0, 0], [30, 0], [30, 4], [0, 4]], "closed": True, "stitchType": "satin", "angle": 90,
                 "density": 0.4, "underlay": "none", "pullComp": 0.2, "followShape": follow}
            top = generate_object_stitches(o)["top"]
            L = [math.dist(a[:2], b[:2]) for a, b in segs(top)]
            self.assertEqual(sum(1 for x in L if x < 1.0), 0, f"followShape={follow}: tiny edge stitches present")
            self.assertGreater(len(L), 60)


if __name__ == "__main__":
    unittest.main()
