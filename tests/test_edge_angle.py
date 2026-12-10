"""Per-leg edge-angle indicator and body lean in the pose analysis and the panel.

Specification: docs/spec/edge-angle.md §2, §3, §4 and §6.

Contracts: EDGE-01, EDGE-02, EDGE-03
"""
import math
import unittest
from unittest.mock import patch

import numpy as np

from src.skialyze import main as main_module
from src.skialyze import pose_analyzer as pa
from src.skialyze.pose_topology import COCO_17, MHR_BODY

NAN = float("nan")
SIZE = 1000  # ROI pixels; landmarks are normalized


class _Lm:
    def __init__(self, x, y, visibility=1.0, x3d=None, y3d=None, z3d=None):
        self.x, self.y, self.visibility = x, y, visibility
        if x3d is not None:
            self.x3d, self.y3d, self.z3d = x3d, y3d, z3d


def _tilted_knee(ankle, degrees, length=0.2):
    """Knee ``length`` above ``ankle``, tilted ``degrees`` to the right of up."""
    a = math.radians(degrees)
    return (ankle[0] + length * math.sin(a), ankle[1] - length * math.cos(a))


def _skier(left_deg=0.0, right_deg=0.0, hips=(0.40, 0.60), overrides=None, hidden=()):
    """A front-view COCO-17 skier whose shins tilt by the given angles."""
    left_ankle, right_ankle = (0.40, 0.90), (0.60, 0.90)
    points = {
        "left_shoulder": (0.40, 0.20), "right_shoulder": (0.60, 0.20),
        "left_hip": (hips[0], 0.50), "right_hip": (hips[1], 0.50),
        "left_ankle": left_ankle, "right_ankle": right_ankle,
        "left_knee": _tilted_knee(left_ankle, left_deg),
        "right_knee": _tilted_knee(right_ankle, right_deg),
    }
    points.update(overrides or {})
    landmarks = [_Lm(0.05 * i, 0.03 * i) for i in range(COCO_17.num_landmarks)]
    for name, (x, y) in points.items():
        landmarks[COCO_17.indices[name]] = _Lm(x, y, 0.0 if name in hidden else 1.0)
    return landmarks


def _edge(**kwargs):
    result = pa.analyze_ski_pose(_skier(**kwargs), SIZE, SIZE, 0.5, 0.3, topology=COCO_17)
    return result["edge"]


class MeasurementTest(unittest.TestCase):

    def test_vertical_and_tilted_shins(self):
        edge = _edge(left_deg=0.0, right_deg=30.0)
        self.assertAlmostEqual(edge["left"], 0.0, places=6)
        self.assertAlmostEqual(edge["right"], 30.0, places=6)
        edge = _edge(left_deg=-30.0, right_deg=-12.5)
        self.assertAlmostEqual(edge["left"], -30.0, places=6)  # signed: leaning left on screen
        self.assertAlmostEqual(edge["right"], -12.5, places=6)

    def test_each_side_is_missing_on_its_own(self):
        edge = _edge(left_deg=20.0, right_deg=40.0, hidden=("left_knee",))
        self.assertIsNone(edge["left"])
        self.assertAlmostEqual(edge["right"], 40.0, places=6)
        edge = _edge(left_deg=20.0, right_deg=40.0, hidden=("right_ankle",))
        self.assertAlmostEqual(edge["left"], 20.0, places=6)
        self.assertIsNone(edge["right"])

    def test_knee_below_ankle_zero_length_and_non_finite(self):
        below = {"left_knee": (0.40, 0.95)}
        self.assertIsNone(_edge(overrides=below)["left"])
        same = {"right_knee": (0.60, 0.90)}
        self.assertIsNone(_edge(overrides=same)["right"])
        nan = {"left_knee": (NAN, 0.70)}
        edge = _edge(right_deg=10.0, overrides=nan)
        self.assertIsNone(edge["left"])
        self.assertAlmostEqual(edge["right"], 10.0, places=6)

    def test_profile_view_hides_both_legs(self):
        # leg length = 0.4 of the ROI, so the 0.175 ratio is a 0.07 hip width.
        narrow = _edge(left_deg=30.0, right_deg=30.0, hips=(0.47, 0.535))
        self.assertEqual(narrow, {"left": None, "right": None})
        wide = _edge(left_deg=30.0, right_deg=30.0, hips=(0.46, 0.54))
        self.assertAlmostEqual(wide["left"], 30.0, places=6)

    def test_gate_is_skipped_when_a_hip_is_missing(self):
        edge = _edge(left_deg=25.0, right_deg=25.0, hips=(0.50, 0.50), hidden=("left_hip",))
        self.assertAlmostEqual(edge["left"], 25.0, places=6)
        self.assertAlmostEqual(edge["right"], 25.0, places=6)

    def test_3d_topology_uses_the_2d_points(self):
        landmarks = [_Lm(0.5, 0.5, 1.0, 0.0, 0.0, 1.0) for _ in range(MHR_BODY.num_landmarks)]
        idx = MHR_BODY.indices
        knee = _tilted_knee((0.40, 0.90), 20.0)
        for name, (x, y) in {
            "left_hip": (0.40, 0.50), "right_hip": (0.60, 0.50),
            "left_ankle": (0.40, 0.90), "right_ankle": (0.60, 0.90),
            "left_knee": knee, "right_knee": (0.60, 0.70),
        }.items():
            # 3D coordinates deliberately disagree with the 2D tilt.
            landmarks[idx[name]] = _Lm(x, y, 1.0, 0.0, -y, 5.0 + x)
        result = pa.analyze_ski_pose(landmarks, SIZE, SIZE, 0.5, 0.3, topology=MHR_BODY)
        self.assertAlmostEqual(result["edge"]["left"], 20.0, places=6)
        self.assertAlmostEqual(result["edge"]["right"], 0.0, places=6)

    def test_scoring_is_unchanged(self):
        result = pa.analyze_ski_pose(_skier(left_deg=15.0, right_deg=35.0),
                                     SIZE, SIZE, 0.5, 0.3, topology=COCO_17)
        with patch.object(pa, "edge_angles", return_value={"left": None, "right": None}),                 patch.object(pa, "body_lean",
                             return_value={"inclination": None, "angulation": None}):
            without = pa.analyze_ski_pose(_skier(left_deg=15.0, right_deg=35.0),
                                          SIZE, SIZE, 0.5, 0.3, topology=COCO_17)
        for key in ("angles", "evaluations", "score", "score_version"):
            self.assertEqual(result[key], without[key], key)
        for key in ("edge", "lean", "inclination", "angulation"):
            self.assertNotIn(key, result["evaluations"])
        self.assertNotIn("left_edge", result["angles"])
        self.assertNotIn("inclination", result["angles"])
        self.assertEqual(result["score_version"], 3)


def _toward(origin, degrees, length):
    """The point ``length`` from ``origin``, tilted ``degrees`` right of up."""
    a = math.radians(degrees)
    return (origin[0] + length * math.sin(a), origin[1] - length * math.cos(a))


def _pair(mid, half=0.1):
    return (mid[0] - half, mid[1]), (mid[0] + half, mid[1])


def _lean(leg_deg=0.0, torso_deg=0.0, hidden=(), hips_half=0.1):
    """A skier whose ankle->hip midline tilts ``leg_deg`` and hip->shoulder ``torso_deg``."""
    ankle_mid = (0.5, 0.9)
    hip_mid = _toward(ankle_mid, leg_deg, 0.4)
    shoulder_mid = _toward(hip_mid, torso_deg, 0.3)
    overrides = {}
    for joint, mid, half in (("hip", hip_mid, hips_half), ("shoulder", shoulder_mid, 0.1)):
        overrides[f"left_{joint}"], overrides[f"right_{joint}"] = _pair(mid, half)
    landmarks = _skier(overrides=overrides, hidden=hidden)
    return pa.analyze_ski_pose(landmarks, SIZE, SIZE, 0.5, 0.3, topology=COCO_17)["lean"]


class BodyLeanTest(unittest.TestCase):

    def test_inclination_is_signed_by_the_screen_direction(self):
        for degrees in (20.0, -20.0):
            with self.subTest(degrees=degrees):
                lean = _lean(leg_deg=degrees, torso_deg=degrees)
                self.assertAlmostEqual(lean["inclination"], degrees, places=6)
                self.assertAlmostEqual(lean["angulation"], 0.0, places=6)

    def test_angulation_is_positive_when_the_torso_is_more_upright(self):
        self.assertAlmostEqual(_lean(leg_deg=30.0, torso_deg=0.0)["angulation"], 30.0, places=6)
        self.assertAlmostEqual(_lean(leg_deg=-30.0, torso_deg=0.0)["angulation"], 30.0, places=6)
        # The torso leans further into the turn than the legs: negative.
        self.assertAlmostEqual(_lean(leg_deg=-30.0, torso_deg=-40.0)["angulation"], -10.0, places=6)

    def test_missing_midpoints(self):
        lean = _lean(leg_deg=20.0, hidden=("left_shoulder",))
        self.assertEqual(lean, {"inclination": None, "angulation": None})
        lean = _lean(leg_deg=20.0, hidden=("right_hip",))
        self.assertIsNotNone(lean["inclination"])
        self.assertIsNone(lean["angulation"])
        lean = _lean(leg_deg=20.0, hidden=("left_ankle",))
        self.assertEqual(lean, {"inclination": None, "angulation": None})

    def test_profile_view_clears_both(self):
        lean = _lean(leg_deg=20.0, hips_half=0.03)
        self.assertEqual(lean, {"inclination": None, "angulation": None})


def _analysis(edge):
    result = pa.analyze_ski_pose(_skier(), SIZE, SIZE, 0.5, 0.3, topology=COCO_17)
    if edge is None:
        del result["edge"]
    else:
        result["edge"] = edge
    return result


class PanelTest(unittest.TestCase):

    def drawn_text(self, draw, frame_shape, analysis):
        texts = []
        real = main_module.cv2.putText

        def capture(img, text, *args, **kwargs):
            texts.append(text)
            return real(img, text, *args, **kwargs)

        frame = np.zeros(frame_shape, np.uint8)
        with patch.object(main_module.cv2, "putText", side_effect=capture):
            draw(frame, analysis)
        return texts

    def test_source_panel_row(self):
        texts = self.drawn_text(main_module.draw_info_panel, (720, 1280, 3),
                                _analysis({"left": 51.6, "right": None}))
        self.assertIn("L Edge: 52", texts)
        self.assertIn("R Edge: N/A", texts)
        self.assertLess(texts.index("R Edge: N/A"), next(i for i, t in enumerate(texts)
                                                          if t.startswith("Score")))
        texts = self.drawn_text(main_module.draw_info_panel, (720, 1280, 3),
                                _analysis({"left": -30.4, "right": 12.0}))
        self.assertIn("L Edge: 30", texts)  # the magnitude, never "-30"
        self.assertIn("R Edge: 12", texts)

    def test_missing_key_still_draws(self):
        # The portrait column is covered by tests/test_portrait_panel.py (PNL-01).
        texts = self.drawn_text(main_module.draw_info_panel, (720, 1280, 3), _analysis(None))
        self.assertTrue(any("Edge" in t and "N/A" in t for t in texts), texts)
        self.assertTrue(any(t.startswith("Score") for t in texts))


if __name__ == "__main__":
    unittest.main()
