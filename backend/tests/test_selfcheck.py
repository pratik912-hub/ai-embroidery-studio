"""Line re-joining, small-stitch filter, automatic fixes and the self-check (general behaviour, no photo needed)."""
import math
import unittest

import numpy as np

from engine.autofix import auto_fix
from engine.compile import DEFAULT_MACHINE, STITCH, compile_stream
from pipeline.digitize import join_line_paths
from pipeline.selfcheck import line_breaks, self_check

PX_MM = 10.0  # 10 px per mm


def _line(x0, x1, y=100.0, n=20):
    return np.stack([np.linspace(x0, x1, n), np.full(n, y)], axis=1)


class JoinLines(unittest.TestCase):
    def setUp(self):
        self.other = np.zeros((200, 400), bool)

    def test_gap_under_other_embroidery_is_joined(self):
        self.other[80:120, 150:190] = True  # a leaf covering 4 mm of the stem
        paths, widths, joins, bridges = join_line_paths([_line(20, 150), _line(190, 350)], [8.0, 8.0], self.other, PX_MM)
        self.assertEqual(joins, 1)
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(bridges[0]), 1)
        P = paths[0]
        self.assertAlmostEqual(abs(P[-1][0] - P[0][0]), 330, delta=1)

    def test_long_gap_over_bare_fabric_is_kept(self):
        _, _, joins, _ = join_line_paths([_line(20, 150), _line(190, 350)], [8.0, 8.0], self.other, PX_MM)
        self.assertEqual(joins, 0)  # 4 mm of bare fabric: a real gap in the design

    def test_short_gap_is_joined_and_direction_matters(self):
        _, _, joins, _ = join_line_paths([_line(20, 150), _line(160, 300)], [8.0, 8.0], self.other, PX_MM)
        self.assertEqual(joins, 1)  # 1 mm hole (shine / loose stitch)
        side = np.stack([np.full(20, 160.0), np.linspace(105, 190, 20)], axis=1)  # piece leaving at 90 degrees
        _, _, joins, _ = join_line_paths([_line(20, 150), side], [8.0, 8.0], self.other, PX_MM)
        self.assertEqual(joins, 0)

    def test_different_widths_not_joined(self):
        _, _, joins, _ = join_line_paths([_line(20, 150), _line(160, 300)], [4.0, 20.0], self.other, PX_MM)
        self.assertEqual(joins, 0)


def _obj(points, closed=False, **kw):
    o = {"id": kw.pop("id", "x"), "points": points, "closed": closed, "holes": [], "color": kw.pop("color", "#336699"), "visible": True,
         "stitchType": kw.pop("stitchType", "running"), "angle": 0.0, "density": 0.4, "underlay": "none", "stitchLength": 2.5,
         "strokeWidth": 1.0, "pullComp": 0.2, "sequence": 0, "meta": {}}
    o.update(kw)
    return o


class MachineSafety(unittest.TestCase):
    def test_no_stitch_shorter_than_minimum(self):
        pts = [[x * 0.12, math.sin(x) * 0.05] for x in range(200)]  # 0.12 mm running stitches
        o = _obj(pts, stitchType="manual")  # needle drops exactly as given
        stream = compile_stream([o], dict(DEFAULT_MACHINE))
        st = [s for s in stream if s[2] == STITCH]
        short = [1 for a, b in zip(st, st[1:]) if 0 < math.hypot(b[0] - a[0], b[1] - a[1]) < 0.3 - 1e-6]
        self.assertEqual(short, [])
        off = [s for s in compile_stream([o], dict(DEFAULT_MACHINE, smallStitchFilter=False)) if s[2] == STITCH]
        self.assertGreater(len(off), 2 * len(st))  # the filter is what removed them

    def test_autofix_removes_crumbs_and_clamps_spacing(self):
        objs = [_obj([[0, 0], [0.8, 0]], id="crumb"), _obj([[0, 0], [20, 0]], id="line"),
                _obj([[0, 0], [20, 0], [20, 20], [0, 20]], closed=True, id="fill", stitchType="tatami", density=0.15)]
        notes = auto_fix(objs)
        self.assertEqual([o["id"] for o in objs], ["line", "fill"])
        self.assertEqual(objs[1]["density"], 0.3)
        self.assertEqual(objs[1]["underlay"], "edge")
        self.assertTrue(notes)


class SelfCheck(unittest.TestCase):
    def test_missed_area_and_breaks_are_reported(self):
        mm_px = 0.1
        emb = np.zeros((300, 300), bool)
        emb[50:100, 50:100] = True    # digitized square (5x5 mm)
        emb[200:250, 200:250] = True  # embroidery nobody digitized
        sq = [[-10, -10], [-5, -10], [-5, -5], [-10, -5]]
        objs = [_obj(sq, closed=True, id="sq", stitchType="tatami"),
                _obj([[0, 0], [5, 0]], id="a"), _obj([[7, 0], [12, 0]], id="b")]
        res = self_check(objs, emb, mm_px)
        self.assertLess(res["coveragePct"], 60)
        self.assertEqual(len(res["missed"]), 1)
        self.assertAlmostEqual(res["missed"][0]["areaMm2"], 25, delta=4)
        self.assertEqual(res["breakCount"], 1)
        self.assertEqual(line_breaks([objs[1], _obj([[7, 3], [7, 9]], id="c")]), [])  # perpendicular: not a break


class PesExport(unittest.TestCase):
    def test_pes_keeps_exact_colours_and_only_real_trims(self):
        import collections, os, tempfile
        import pyembroidery as pe
        from engine.export import export_machine
        sq = lambda x0, y0: [[x0, y0], [x0 + 6, y0], [x0 + 6, y0 + 6], [x0, y0 + 6]]
        objs = [_obj(sq(0, 0), closed=True, id="a", color="#b6ac7c", stitchType="tatami", sequence=0),
                _obj(sq(9, 0), closed=True, id="b", color="#b6ac7c", stitchType="tatami", sequence=1),   # 3 mm away: no trim
                _obj(sq(40, 0), closed=True, id="c", color="#b6ac7c", stitchType="tatami", sequence=2),  # far: trim
                _obj(sq(0, 30), closed=True, id="d", color="#86b3bb", stitchType="tatami", sequence=3)]  # colour change
        counts = {}
        for fmt in ("dst", "pes"):
            data = export_machine({"objects": objs, "machine": {}}, fmt)
            with tempfile.TemporaryDirectory() as t:
                path = os.path.join(t, "x." + fmt)
                open(path, "wb").write(data)
                pat = pe.read(path)
            counts[fmt] = collections.Counter(s[2] & pe.COMMAND_MASK for s in pat.stitches)
            if fmt == "pes":
                self.assertEqual(["#%06x" % (th.color & 0xFFFFFF) for th in pat.threadlist], ["#b6ac7c", "#86b3bb"])
        self.assertEqual(counts["pes"][pe.TRIM], counts["dst"][pe.TRIM])
        self.assertEqual(counts["pes"][pe.STITCH], counts["dst"][pe.STITCH])


if __name__ == "__main__":
    unittest.main()
