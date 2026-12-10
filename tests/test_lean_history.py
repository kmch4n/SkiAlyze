"""Turn count, turn side and edge trace of portrait video.

Specification: docs/spec/edge-angle.md §5 and §6.

Contracts: EDGE-04
"""
import unittest

from src.skialyze.lean_history import LeanHistory

FPS = 10.0  # alpha = 1 - exp(-1) ~ 0.632; a 0.5 s gap is 5 frames


def frame(left=None, right=None):
    return {"edge": {"left": left, "right": right}}


def feed(history, values):
    for value in values:
        history.update(None if value is None else frame(value, value))


class TurnTest(unittest.TestCase):

    def test_no_turn_before_the_first_threshold_crossing(self):
        history = LeanHistory(FPS)
        feed(history, [5.0, -8.0, 9.0])
        self.assertEqual(history.turn_count, 0)
        self.assertIsNone(history.side)

    def test_alternating_turns_are_counted_with_their_screen_side(self):
        history = LeanHistory(FPS)
        feed(history, [20.0] * 8)
        self.assertEqual((history.turn_count, history.side), (1, "right"))
        feed(history, [-20.0] * 8)
        self.assertEqual((history.turn_count, history.side), (2, "left"))
        feed(history, [25.0] * 8)
        self.assertEqual((history.turn_count, history.side), (3, "right"))

    def test_excursions_between_the_thresholds_change_nothing(self):
        history = LeanHistory(FPS)
        feed(history, [20.0] * 8)
        feed(history, [5.0, -5.0, 8.0, -9.0, 0.0] * 4)
        self.assertEqual((history.turn_count, history.side), (1, "right"))

    def test_returning_to_the_same_side_is_not_a_new_turn(self):
        history = LeanHistory(FPS)
        feed(history, [20.0] * 8 + [0.0] * 8 + [20.0] * 8)
        self.assertEqual(history.turn_count, 1)

    def test_the_lean_signal_is_the_mean_of_the_available_legs(self):
        history = LeanHistory(FPS)
        history.update(frame(30.0, None))
        self.assertEqual(history.trace[-1], 30.0)
        history.update(frame(-10.0, -30.0))
        self.assertEqual(history.trace[-1], -20.0)
        history.update(frame(None, None))
        self.assertIsNone(history.trace[-1])
        history.update({"angles": {}})  # no edge key
        self.assertIsNone(history.trace[-1])


class GapTest(unittest.TestCase):

    def test_a_short_gap_keeps_the_average(self):
        history = LeanHistory(FPS)
        feed(history, [20.0] * 8 + [None] * 5)  # 0.5 s: not longer than the limit
        history.update(frame(-20.0, -20.0))
        # The kept average (~20) blends with -20 to about -5, above -10.
        self.assertEqual((history.turn_count, history.side), (1, "right"))

    def test_a_long_gap_clears_the_average(self):
        history = LeanHistory(FPS)
        feed(history, [20.0] * 8 + [None] * 6)  # 0.6 s
        self.assertEqual((history.turn_count, history.side), (1, "right"))
        history.update(frame(-20.0, -20.0))
        self.assertEqual((history.turn_count, history.side), (2, "left"))


class TraceTest(unittest.TestCase):

    def test_the_trace_keeps_the_last_three_seconds(self):
        history = LeanHistory(FPS)
        feed(history, [float(i) for i in range(40)])
        self.assertEqual(len(history.trace), 30)
        self.assertEqual(history.trace[0], 10.0)
        self.assertEqual(history.trace[-1], 39.0)

    def test_frames_without_an_analysis_are_gaps_in_the_trace(self):
        history = LeanHistory(FPS)
        feed(history, [10.0, None, 12.0])
        self.assertEqual(list(history.trace), [10.0, None, 12.0])

    def test_the_trace_has_at_least_two_slots(self):
        history = LeanHistory(0.1)
        feed(history, [1.0, 2.0, 3.0])
        self.assertEqual(list(history.trace), [2.0, 3.0])

    def test_invalid_frame_rates_are_rejected(self):
        for fps in (0.0, -1.0, float("nan")):
            with self.subTest(fps=fps):
                with self.assertRaises(ValueError):
                    LeanHistory(fps)


if __name__ == "__main__":
    unittest.main()
