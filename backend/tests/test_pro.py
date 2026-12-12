"""Tests for the professional digitizing features: stitch constructions, underlays, entry/exit, lock stitches,
applique stops, needle plans, industrial formats, per-object auto parameters and evaluation."""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyembroidery as pe  # noqa: E402

from engine import export as exp  # noqa: E402
from engine.autoparams import auto_params  # noqa: E402
from engine.compile import STOP, compile_stream, design_stats, machine_of  # noqa: E402
from engine.quality import check_design, recommend_stitch  # noqa: E402
from engine.stitches import generate_object_stitches  # noqa: E402


def sq(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def obj(**kw):
    base = {"id": "o1", "points": sq(0, 0, 20, 10), "closed": True, "stitchType": "tatami", "color": "#cc2244", "angle": 0, "density": 0.4,
            "underlay": "none", "stitchLength": 3.0, "strokeWidth": 2.0, "pullComp": 0.2, "sequence": 0, "visible": True}
    base.update(kw)
    return base


class ConstructionTests(unittest.TestCase):
    def test_triple_run_triples_each_stitch(self):
        run = generate_object_stitches(obj(stitchType="running", closed=False, points=[[0, 0], [10, 0]], stitchLength=2.5))
        tri = generate_object_stitches(obj(stitchType="triple", closed=False, points=[[0, 0], [10, 0]], stitchLength=2.5))
        self.assertEqual(tri["count"], 1 + 3 * (run["count"] - 1))

    def test_motif_run_stays_near_path(self):
        r = generate_object_stitches(obj(stitchType="motif", closed=False, points=[[0, 0], [30, 0]], motif="diamond", motifSize=4))
        self.assertGreater(r["count"], 20)
        self.assertTrue(all(abs(p[1]) <= 4 * 0.45 + 0.05 for p in r["top"]))

    def test_manual_points_are_the_stitches(self):
        pts = [[0, 0], [2, 1], [4, 0], [6, 1]]
        r = generate_object_stitches(obj(stitchType="manual", closed=False, points=pts))
        self.assertEqual([p[:2] for p in r["top"]], pts)

    def test_applique_has_two_stops_and_three_phases(self):
        r = generate_object_stitches(obj(stitchType="applique", strokeWidth=3))
        self.assertEqual(len(r["stops"]), 2)
        stream = compile_stream([obj(stitchType="applique", strokeWidth=3)], machine_of({}))
        self.assertEqual(sum(1 for s in stream if s[2] == STOP), 2)

    def test_combined_underlays_generate_more_than_single(self):
        one = generate_object_stitches(obj(underlay="edge"))
        two = generate_object_stitches(obj(underlay="edge+tatami"))
        self.assertGreater(len(two["underlay"]), len(one["underlay"]))

    def test_tatami_edge_travel_reduces_jumps_in_concave_shape(self):
        u_shape = [[0, 0], [30, 0], [30, 20], [20, 20], [20, 6], [10, 6], [10, 20], [0, 20]]
        r = generate_object_stitches(obj(points=u_shape, angle=0))
        jumps = sum(p[2] for p in r["top"])
        self.assertLessEqual(jumps, 1)

    def test_entry_exit_choose_direction(self):
        a = generate_object_stitches(obj(entry=[0, 0]))
        b = generate_object_stitches(obj(entry=[20, 10], exit=[0, 0]))
        d = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1])
        self.assertLess(d(a["top"][0], [0, 0]), 3)
        self.assertLess(d(b["top"][0], [20, 10]), 3)


class MachineTests(unittest.TestCase):
    def design(self):
        return {"name": "t", "machine": {"needles": 4, "needleMap": {"#00aa00": 4}}, "objects": [
            obj(id="a", color="#cc2244"), obj(id="b", color="#00aa00", points=sq(30, 0, 10, 10), sequence=1),
            obj(id="c", color="#cc2244", points=sq(0, 30, 10, 10), sequence=2)]}

    def test_lock_stitches_add_tiny_stitches(self):
        d = self.design()
        on = design_stats(d)["stitches"]
        d["machine"].update({"tieIn": False, "tieOff": False})
        off = design_stats(d)["stitches"]
        self.assertGreater(on, off)

    def test_needle_plan_respects_map(self):
        plan = design_stats(self.design())["needlePlan"]
        self.assertEqual([b["needle"] for b in plan], [1, 4, 1])

    def test_tbf_u01_carry_needles_and_dst_roundtrips(self):
        d = self.design()
        st = design_stats(d)
        for fmt in ("tbf", "u01"):
            data = exp.export_machine(d, fmt)
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "x." + fmt)
                with open(p, "wb") as fh:
                    fh.write(data)
                pat = pe.read(p)
            needles = [pe.decode_embroidery_command(s[2])[2] for s in pat.stitches if (s[2] & pe.COMMAND_MASK) == pe.NEEDLE_SET]
            self.assertEqual(needles, [1, 4, 1], fmt)
            self.assertEqual(sum(1 for s in pat.stitches if (s[2] & pe.COMMAND_MASK) == pe.STITCH), st["stitches"], fmt)
        v = exp.decode_dst(exp.export_machine(d, "dst"))
        self.assertEqual(v["stitches"], st["stitches"])
        self.assertEqual(v["colorChanges"], st["colorChanges"])


class AutoParamTests(unittest.TestCase):
    def test_parameters_differ_by_geometry(self):
        narrow = auto_params(obj(points=sq(0, 0, 30, 2.5), meta={"kind": "body"}))
        wide = auto_params(obj(points=sq(0, 0, 40, 30), meta={"kind": "body"}))
        leaf = auto_params(obj(points=[[0, 0], [8, -4], [20, 0], [8, 4]], category="leaf", meta={"kind": "body"}))
        self.assertEqual(narrow["stitchType"], "satin")
        self.assertEqual(wide["stitchType"], "tatami")
        self.assertEqual(leaf["stitchType"], "fishbone")
        self.assertNotEqual(narrow["density"], wide["density"])
        self.assertNotEqual(narrow["underlay"], wide["underlay"])

    def test_line_width_selects_run_triple_or_satin(self):
        line = lambda w: auto_params(obj(closed=False, points=[[0, 0], [20, 0]], meta={"kind": "line", "widthMm": w}))["stitchType"]
        self.assertEqual(line(0.5), "running")
        self.assertEqual(line(1.0), "triple")
        self.assertEqual(line(2.0), "satin")

    def test_stretch_fabric_raises_pull_comp(self):
        o = obj(points=sq(0, 0, 30, 3), meta={"kind": "body"})
        self.assertGreater(auto_params(dict(o), "Knit / lycra (stretch)")["pullComp"], auto_params(dict(o), "Cotton (medium)")["pullComp"])

    def test_checker_agrees_with_autoparams(self):
        o = auto_params(obj(points=sq(0, 0, 30, 2.5), meta={"kind": "body"}))
        self.assertEqual(recommend_stitch(o)["stitchType"], o["stitchType"])
        codes = {i["code"] for i in check_design({"objects": [o]})["issues"]}
        self.assertNotIn("stitchtype", codes)


class EvaluationTests(unittest.TestCase):
    def test_three_separate_scores(self):
        import base64
        import cv2
        import numpy as np
        from pipeline.evaluate import evaluate
        img = np.full((200, 200, 3), 240, np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), (40, 40, 200), -1)
        url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
        design = {"objects": [obj(points=sq(-10, -10, 20, 20), color="#c82828", density=0.3)], "reference": {"dataUrl": url, "widthMm": 40, "heightMm": 40}}
        ev = evaluate(design)
        self.assertGreater(ev["visual"]["coverageF1"], 80)
        self.assertGreater(ev["visual"]["score"], 60)
        self.assertIn("score", ev["stitchQuality"])
        self.assertTrue(ev["machine"]["ready"])


if __name__ == "__main__":
    unittest.main()
