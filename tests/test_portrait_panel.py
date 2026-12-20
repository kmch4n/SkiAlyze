"""The two information columns of portrait video.

Specification: docs/spec/zoom-and-rendering.md §11, docs/spec/edge-angle.md §3 to §5.

Contracts: PNL-01, EDGE-02, EDGE-03, EDGE-04, SNS-02
"""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageDraw

from src.skialyze import main as main_module
from src.skialyze import portrait_panel as panel
from src.skialyze import video_render
from src.skialyze.lean_history import LeanHistory

NAMES = (
    "left_knee", "right_knee", "left_hip", "right_hip",
    "left_ankle", "right_ankle", "shoulder_tilt",
)
LEFT_LABELS = ("Knee bend", "Hip bend", "Ankle flex", "Shoulder tilt", "Angulation")
RIGHT_LABELS = ("Turn", "Edge, last 3 s", "Edge angle", "Inclination")
LABELS = LEFT_LABELS + RIGHT_LABELS


def analysis(edge=(48.2, 61.5), ankles=False, score=70, lean=(21.4, 9.2), **overrides):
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
    if lean is not None:
        result["lean"] = {"inclination": lean[0], "angulation": lean[1]}
    return result


def turning_history(turns=3):
    """A history that has counted ``turns`` alternating turns, the last one left."""
    history = LeanHistory(10.0)
    for turn in range(turns):
        value = 20.0 if (turns - turn) % 2 == 0 else -20.0
        for _ in range(8):
            history.update({"edge": {"left": value, "right": value}})
    return history


def drawn_text(result, history=None, lines=None):
    """Draw the columns on a grey portrait frame and return (texts, frame).

    ``lines`` collects every ``ImageDraw.line`` call as ``(xy, fill, width)``.
    """
    texts = []
    real_text, real_line = ImageDraw.ImageDraw.text, ImageDraw.ImageDraw.line

    def capture(self, xy, text, *args, **kwargs):
        texts.append(text)
        return real_text(self, xy, text, *args, **kwargs)

    def capture_line(self, xy, fill=None, width=0, *args, **kwargs):
        if lines is not None:
            lines.append((tuple(xy), fill, width))
        return real_line(self, xy, fill, width, *args, **kwargs)

    frame = np.full((1280, 720, 3), 100, np.uint8)
    with patch.object(ImageDraw.ImageDraw, "text", capture), \
            patch.object(ImageDraw.ImageDraw, "line", capture_line):
        main_module.draw_info_panel(frame, result, portrait=True, history=history)
    return texts, frame


class RowsTest(unittest.TestCase):

    def test_left_posture_then_right_lean(self):
        texts, _ = drawn_text(analysis())
        self.assertEqual([t for t in texts if t in LABELS],
                         ["Knee bend", "Hip bend", "Shoulder tilt", "Angulation", *RIGHT_LABELS])

    def test_ankle_row_appears_when_one_ankle_is_measured(self):
        texts, _ = drawn_text(analysis(left_ankle=(95.0, "warning")))
        self.assertEqual([t for t in texts if t in LABELS], list(LABELS))
        self.assertIn("95°", texts)

    def test_no_score_is_drawn(self):
        result = analysis(score=70)
        result.pop("score")
        result.pop("score_version")
        texts, _ = drawn_text(result)
        for text in ("Form score", "70", "/100", "Score"):
            self.assertNotIn(text, texts)

    def test_values_and_unavailable_metrics(self):
        result = analysis(edge=(-48.2, None), left_knee=(107.4, "warning"),
                          right_hip=(0.0, "info"), shoulder_tilt=(-7.3, "bad"))
        texts, _ = drawn_text(result, turning_history())
        for text in ("107°", "7°", "48°", "21°", "9°"):
            self.assertIn(text, texts)
        # right hip and right edge are unavailable: two dashes, never the 0.0 sentinel.
        self.assertEqual(texts.count("–"), 2)
        self.assertNotIn("0°", texts)
        self.assertNotIn("-48°", texts)  # edge values are magnitudes
        self.assertNotIn("N/A", texts)

    def test_negative_angulation_uses_a_minus_sign(self):
        texts, _ = drawn_text(analysis(lean=(-30.2, -12.4)))
        self.assertIn("-12°", texts)
        self.assertIn("30°", texts)  # the inclination is a magnitude

    def test_missing_edge_and_lean_keys_still_draw(self):
        texts, _ = drawn_text(analysis(edge=None, lean=None), turning_history())
        self.assertIn("Edge angle", texts)
        self.assertIn("Inclination", texts)
        self.assertEqual(texts.count("–"), 4)


class LeanDisplayTest(unittest.TestCase):

    def test_trace_position_is_stable_when_edge_and_inclination_are_missing(self):
        def trace_top(result):
            lines = []
            drawn_text(result, turning_history(), lines=lines)
            references = [xy for xy, fill, width in lines
                          if fill == panel.MIST + (130,) and width == 1
                          and xy[0] == xy[2] == panel.TRACE_CENTER]
            self.assertEqual(len(references), 1)
            return references[0][1]

        present = trace_top(analysis(edge=(25.0, -25.0), lean=(20.0, 8.0)))
        missing = trace_top(analysis(edge=None, lean=None))
        self.assertEqual(present, missing)


    def glyphs(self, result, width):
        """Every ice-blue glyph stroke of the given width as (base x, tip x)."""
        lines = []
        drawn_text(result, lines=lines)
        return [(xy[0], xy[2]) for xy, fill, w in lines if fill == panel.ICE and w == width]

    def test_shin_glyphs_lean_the_way_the_shins_lean_on_screen(self):
        strokes = self.glyphs(analysis(edge=(-30.0, 25.0)), panel.SHIN_WIDTH)
        self.assertEqual(len(strokes), 2)
        (left_base, left_tip), (right_base, right_tip) = strokes
        self.assertLess(left_tip, left_base - 10)
        self.assertGreater(right_tip, right_base + 10)

    def test_inclination_glyph_leans_the_same_way(self):
        for value in (-25.0, 25.0):
            with self.subTest(value=value):
                strokes = self.glyphs(analysis(edge=None, lean=(value, 5.0)),
                                      panel.SMALL_GLYPH_WIDTH)
                self.assertEqual(len(strokes), 1)
                base, tip = strokes[0]
                self.assertEqual(tip < base, value < 0)

    def test_turn_count_and_side(self):
        # The drawn frame also updates the history: keep it leaning the same way.
        texts, _ = drawn_text(analysis(edge=(-20.0, -20.0)), turning_history(3))
        self.assertIn("3", texts)
        self.assertIn("left", texts)
        history = LeanHistory(10.0)
        for _ in range(8):
            history.update({"edge": {"left": 20.0, "right": 20.0}})
        texts, _ = drawn_text(analysis(edge=(20.0, 20.0)), history)
        self.assertIn("1", texts)
        self.assertIn("right", texts)

    def test_no_turn_yet_draws_a_dash(self):
        for history in (None, LeanHistory(30.0)):
            with self.subTest(history=history):
                texts, _ = drawn_text(analysis(edge=None), history)
                turn = texts.index("Turn")
                self.assertEqual(texts[turn + 1], "–")
                self.assertNotIn("left", texts)
                self.assertNotIn("right", texts)

    def test_the_trace_is_drawn_from_the_history(self):
        history = LeanHistory(10.0)
        for value in (-40.0, -10.0, None, 15.0, 70.0):
            history.update(None if value is None else {"edge": {"left": value, "right": value}})
        lines = []
        drawn_text(analysis(edge=None, lean=None), history, lines=lines)
        trace = [xy for xy, fill, w in lines if fill == panel.ICE and w == panel.TRACE_WIDTH]
        # The gaps split the trace into two two-point segments (the drawn
        # frame adds a trailing gap).
        self.assertEqual(len(trace), 2)
        for xy in trace:
            xs = xy[0::2]
            self.assertTrue(all(0 <= x <= panel.COLUMN_WIDTH for x in xs))
        # 70 degrees is clipped to the +60 degree edge.
        self.assertAlmostEqual(max(max(xy[0::2]) for xy in trace), panel.TRACE_RIGHT)

    def test_the_history_is_updated_once_per_drawn_frame(self):
        history = LeanHistory(10.0)
        frame = np.full((1280, 720, 3), 100, np.uint8)
        main_module.draw_info_panel(frame, analysis(edge=(20.0, 20.0)), portrait=True,
                                    history=history)
        main_module.draw_info_panel(frame, None, portrait=True, history=history)
        self.assertEqual(list(history.trace), [20.0, None])


class PixelsTest(unittest.TestCase):

    def changed(self, frame):
        ys, xs = np.nonzero(np.any(frame != 100, axis=2))
        return xs, ys

    def test_only_the_two_columns_change(self):
        left, right = panel.LEFT_COLUMN, panel.RIGHT_COLUMN
        for ankles in (False, True):
            with self.subTest(ankles=ankles):
                _, frame = drawn_text(analysis(ankles=ankles), turning_history())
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
        main_module.draw_info_panel(frame, None, portrait=True, history=turning_history())
        self.assertTrue(np.all(frame == 100))

    def test_columns_keep_the_reels_side_margins(self):
        self.assertGreaterEqual(panel.LEFT_COLUMN[0], round(0.06 * 720))
        self.assertLessEqual(panel.RIGHT_COLUMN[1], 720 - round(0.06 * 720))
        self.assertEqual(panel.PANEL_TOP, 100)
        self.assertEqual(panel.COLUMN_WIDTH, 140)

    def test_builtin_font_when_no_system_font_exists(self):
        panel._fonts.cache_clear()
        self.addCleanup(panel._fonts.cache_clear)
        with patch.object(panel, "FONT_CANDIDATES", ("skialyze-missing-font.ttf",)):
            texts, frame = drawn_text(analysis(), turning_history())
            self.assertIn("Edge angle", texts)
            self.assertGreater(len(self.changed(frame)[0]), 1000)

    def test_the_minus_sign_has_a_glyph_in_every_font(self):
        # U+2212 renders as a missing-glyph box in Bahnschrift and Pillow's font.
        self.assertTrue(panel.MINUS.isascii())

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
