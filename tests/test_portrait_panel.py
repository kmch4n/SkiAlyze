"""The two information columns of portrait video.

Specification: docs/spec/zoom-and-rendering.md §11, docs/spec/edge-angle.md §3.

Contracts: PNL-01, EDGE-02
"""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageDraw

from src.skisense import main as main_module
from src.skisense import portrait_panel as panel
from src.skisense import video_render

NAMES = (
    "left_knee", "right_knee", "left_hip", "right_hip",
    "left_ankle", "right_ankle", "shoulder_tilt",
)
LABELS = ("Knee bend", "Hip bend", "Ankle flex", "Shoulder tilt", "Edge angle")


def analysis(edge=(48.2, 61.5), ankles=False, score=70, **overrides):
    """An analysis with every joint good, except the overridden (value, status) pairs."""
    angles = {name: 120.0 for name in NAMES}
    evaluations = {name: {"status": "good", "label": "Good"} for name in NAMES}
    if not ankles:
        for name in ("left_ankle", "right_ankle"):
            angles[name] = 0.0
            evaluations[name] = {"status": "info", "label": "N/A"}
    for name, (value, status) in overrides.items():
        angles[name] = value
        evaluations[name] = {"status": status, "label": "N/A" if status == "info" else "Fix"}
    result = {"angles": angles, "evaluations": evaluations, "score": score, "score_version": 3}
    if edge is not None:
        result["edge"] = {"left": edge[0], "right": edge[1]}
    return result


def drawn_text(result):
    """Draw the column on a grey portrait frame and return (texts, frame)."""
    texts = []
    real = ImageDraw.ImageDraw.text

    def capture(self, xy, text, *args, **kwargs):
        texts.append(text)
        return real(self, xy, text, *args, **kwargs)

    frame = np.full((1280, 720, 3), 100, np.uint8)
    with patch.object(ImageDraw.ImageDraw, "text", capture):
        main_module.draw_info_panel(frame, result, portrait=True)
    return texts, frame


class RowsTest(unittest.TestCase):

    def test_left_joints_then_right_shoulder_and_edge(self):
        texts, _ = drawn_text(analysis())
        self.assertEqual([t for t in texts if t in LABELS],
                         ["Knee bend", "Hip bend", "Shoulder tilt", "Edge angle"])

    def test_ankle_row_appears_when_one_ankle_is_measured(self):
        texts, _ = drawn_text(analysis(left_ankle=(95.0, "warning")))
        self.assertEqual([t for t in texts if t in LABELS], list(LABELS))
        self.assertIn("95°", texts)

    def test_no_score_is_drawn(self):
        texts, _ = drawn_text(analysis(score=70))
        for text in ("Form score", "70", "/100", "Score"):
            self.assertNotIn(text, texts)

    def test_values_and_unavailable_metrics(self):
        result = analysis(edge=(48.2, None), left_knee=(107.4, "warning"),
                          right_hip=(0.0, "info"), shoulder_tilt=(-7.3, "bad"))
        texts, _ = drawn_text(result)
        for text in ("107°", "7°", "48°"):
            self.assertIn(text, texts)
        # right hip and right edge are unavailable: two dashes, never the 0.0 sentinel.
        self.assertEqual(texts.count("–"), 2)
        self.assertNotIn("0°", texts)
        self.assertNotIn("N/A", texts)

    def test_missing_edge_key_still_draws(self):
        texts, _ = drawn_text(analysis(edge=None))
        self.assertIn("Edge angle", texts)
        self.assertEqual(texts.count("–"), 2)


class PixelsTest(unittest.TestCase):

    def changed(self, frame):
        ys, xs = np.nonzero(np.any(frame != 100, axis=2))
        return xs, ys

    def test_only_the_two_columns_change(self):
        left, right = panel.LEFT_COLUMN, panel.RIGHT_COLUMN
        for ankles in (False, True):
            with self.subTest(ankles=ankles):
                _, frame = drawn_text(analysis(ankles=ankles))
                xs, ys = self.changed(frame)
                in_left = (xs >= left[0]) & (xs < left[1])
                in_right = (xs >= right[0]) & (xs < right[1])
                self.assertTrue(np.all(in_left | in_right))
                self.assertGreater(in_left.sum(), 1000)
                self.assertGreater(in_right.sum(), 1000)
                self.assertGreaterEqual(ys.min(), panel.PANEL_TOP)
                self.assertLess(ys.max(), panel.PANEL_BOTTOM_LIMIT)
                self.assertTrue(np.all(frame[:, left[1]:right[0]] == 100))

    def test_ankle_row_makes_the_left_column_taller(self):
        def left_bottom(frame):
            xs, ys = self.changed(frame)
            return ys[xs < panel.LEFT_COLUMN[1]].max()

        _, without = drawn_text(analysis())
        _, with_ankles = drawn_text(analysis(ankles=True))
        self.assertGreater(left_bottom(with_ankles), left_bottom(without))

    def test_frames_smaller_than_the_portrait_canvas_are_clipped(self):
        for height, width in ((300, 720), (1280, 600)):
            with self.subTest(height=height, width=width):
                frame = np.full((height, width, 3), 100, np.uint8)
                main_module.draw_info_panel(frame, analysis(ankles=True), portrait=True)
                self.assertEqual(frame.shape, (height, width, 3))
                xs, _ = self.changed(frame)
                self.assertGreater((xs < panel.LEFT_COLUMN[1]).sum(), 1000)
                self.assertTrue(np.all(frame[:, panel.LEFT_COLUMN[1]:panel.RIGHT_COLUMN[0]] == 100))

    def test_no_analysis_changes_nothing(self):
        frame = np.full((1280, 720, 3), 100, np.uint8)
        main_module.draw_info_panel(frame, None, portrait=True)
        self.assertTrue(np.all(frame == 100))

    def test_builtin_font_when_no_system_font_exists(self):
        panel._fonts.cache_clear()
        self.addCleanup(panel._fonts.cache_clear)
        with patch.object(panel, "FONT_CANDIDATES", ("skisense-missing-font.ttf",)):
            texts, frame = drawn_text(analysis())
            self.assertIn("Edge angle", texts)
            self.assertGreater(len(self.changed(frame)[0]), 1000)

    def test_value_font_fits_its_half_of_a_column(self):
        fonts = panel._fonts()
        self.assertLessEqual(fonts["value"].getlength("188°"), panel.VALUE_WIDTH)


class FramingReservationTest(unittest.TestCase):

    def test_safe_range_is_the_columns_inner_edges_plus_a_gap(self):
        self.assertEqual(video_render.PORTRAIT_SAFE_LEFT, panel.LEFT_COLUMN[1] + 12)
        self.assertEqual(video_render.PORTRAIT_SAFE_RIGHT, panel.RIGHT_COLUMN[0] - 12)
        self.assertEqual(panel.RIGHT_COLUMN, (720 - panel.LEFT_COLUMN[1], 720 - panel.LEFT_COLUMN[0]))


if __name__ == "__main__":
    unittest.main()
