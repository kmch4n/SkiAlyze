"""Usable tracks and coasting grace for target selection (Issue #37).

Specification: docs/spec/video-processing.md §3.2.

Contracts: VID-02, VID-05
"""
import unittest
from unittest.mock import MagicMock

from src.skialyze.target_selection import StickyLargestTargetSelector, usable_box
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module

W, H = 640, 360
BIG = (100, 60, 120, 240)
SMALL = (420, 120, 60, 120)


class _Track:
    def __init__(self, track_id, bbox, coasting=0, confirmed=True):
        self.track_id = track_id
        self._bbox = bbox
        self.time_since_update = coasting
        self._confirmed = confirmed

    def is_confirmed(self):
        return self._confirmed

    def to_ltrb(self, orig=False, orig_strict=False):
        x, y, w, h = self._bbox
        return (x, y, x + w, y + h)


def _selector(coast_frames=5):
    return StickyLargestTargetSelector(frame_width=W, frame_height=H,
                                       coast_frames=coast_frames)


class UsableBoxTest(unittest.TestCase):

    def test_matched_box_is_clipped_to_the_frame(self):
        track = _Track(1, (600, 300, 100, 100))
        self.assertEqual(usable_box(track, W, H, 5), (600, 300, 40, 60))

    def test_coasting_within_grace_with_centre_inside_is_usable(self):
        self.assertEqual(usable_box(_Track(1, BIG, coasting=5), W, H, 5), BIG)

    def test_coasting_beyond_grace_is_not_usable(self):
        self.assertIsNone(usable_box(_Track(1, BIG, coasting=6), W, H, 5))

    def test_predicted_centre_outside_the_frame_is_not_usable(self):
        self.assertIsNone(usable_box(_Track(1, (600, 60, 120, 240), coasting=1), W, H, 5))
        self.assertIsNone(usable_box(_Track(1, (900, 60, 120, 240), coasting=1), W, H, 5))

    def test_zero_grace_accepts_matched_frames_only(self):
        self.assertIsNone(usable_box(_Track(1, BIG, coasting=1), W, H, 0))
        self.assertEqual(usable_box(_Track(1, BIG), W, H, 0), BIG)

    def test_unconfirmed_or_empty_box_is_not_usable(self):
        self.assertIsNone(usable_box(_Track(1, BIG, confirmed=False), W, H, 5))
        self.assertIsNone(usable_box(_Track(1, (700, 60, 50, 50)), W, H, 5))


class StickySelectorCoastingTest(unittest.TestCase):

    def test_keeps_the_sticky_track_during_the_grace_period(self):
        selector = _selector()
        selector.select([_Track(1, BIG), _Track(2, SMALL)])
        for coasting in range(1, 6):
            with self.subTest(coasting=coasting):
                bbox = selector.select([_Track(1, BIG, coasting=coasting), _Track(2, SMALL)])
                self.assertEqual(bbox, BIG)
                self.assertEqual(selector.track_id, 1)

    def test_switches_to_a_matched_track_after_the_grace_period(self):
        selector = _selector()
        selector.select([_Track(1, BIG), _Track(2, SMALL)])
        bbox = selector.select([_Track(1, BIG, coasting=6), _Track(2, SMALL)])
        self.assertEqual(bbox, SMALL)
        self.assertEqual(selector.track_id, 2)

    def test_switches_when_the_prediction_leaves_the_frame(self):
        selector = _selector()
        selector.select([_Track(1, BIG), _Track(2, SMALL)])
        bbox = selector.select([_Track(1, (900, 60, 120, 240), coasting=1), _Track(2, SMALL)])
        self.assertEqual(bbox, SMALL)

    def test_a_coasting_track_is_never_a_new_target(self):
        selector = _selector()
        bbox = selector.select([_Track(1, BIG, coasting=1), _Track(2, SMALL)])
        self.assertEqual(bbox, SMALL)
        self.assertEqual(selector.track_id, 2)

    def test_no_matched_track_after_grace_gives_no_target(self):
        selector = _selector()
        selector.select([_Track(1, BIG)])
        self.assertIsNone(selector.select([_Track(1, BIG, coasting=6)]))

    def test_new_selection_compares_clipped_areas(self):
        mostly_outside = (580, 0, 400, 360)   # 400x360 unclipped, 60x360 visible
        self.assertEqual(_selector().select([_Track(1, mostly_outside), _Track(2, BIG)]), BIG)

    def test_default_selector_without_frame_size_keeps_matched_behaviour(self):
        selector = StickyLargestTargetSelector()
        self.assertEqual(selector.select([_Track(1, SMALL), _Track(2, BIG)]), BIG)


class _ScriptedTracker:
    def __init__(self, frames):
        self._frames = list(frames)

    def update_tracks(self, detections, frame=None):
        return self._frames.pop(0) if self._frames else []


class CoastingInPipelineTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def test_longest_plan_drops_predicted_frames_beyond_the_grace(self):
        frames = [[_Track(22, BIG)] for _ in range(3)]
        frames += [[_Track(22, BIG, coasting=n)] for n in range(1, 8)]
        frames += [[_Track(22, (900, 60, 120, 240), coasting=1)]]
        tracker = _ScriptedTracker(frames)
        with self.harness.video(FakeBackend(), frame_count=len(frames), width=W, height=H,
                                create_deepsort_tracker=lambda _d: tracker,
                                LONGEST_MIN_HEIGHT_RATIO=0.0, TARGET_COAST_FRAMES=5):
            plan = video_module.build_longest_track_plan(
                "clip.mp4", W, H, len(frames), object(), "cpu", False, "cpu")
        self.assertEqual(sorted(plan.frame_bboxes), list(range(1, 9)))
        self.assertEqual(plan.stats.frames_matched, 3)

    def test_normal_largest_switches_to_the_visible_person_after_the_grace(self):
        frames = [[_Track(1, BIG), _Track(2, SMALL)]]
        frames += [[_Track(1, BIG, coasting=n), _Track(2, SMALL)] for n in range(1, 8)]
        tracker = _ScriptedTracker(frames)
        labels = []

        def estimate(frame, bbox):
            name = "big" if tuple(bbox) == BIG else "small"
            return coco_pose(bbox, {"label": name, "score": 50})

        self.harness.write_stub_video("clip.mp4")
        with self.harness.video(
            FakeBackend(estimate=estimate), frame_count=len(frames), width=W, height=H,
            run_yolo_detection=MagicMock(side_effect=[[BIG, SMALL]] + [[SMALL]] * 7),
            create_deepsort_tracker=lambda _d: tracker, TARGET_COAST_FRAMES=5,
            draw_info_panel=lambda _f, a, **_kwargs: labels.append(a["label"] if a else None),
        ):
            video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                       video_format="source")
        # Frame 1: big matched. Frames 2-6: big coasting within grace, no pose.
        # Frames 7-8: grace exceeded, switch to the visible small person.
        self.assertEqual(labels, ["big"] + [None] * 5 + ["small", "small"])


if __name__ == "__main__":
    unittest.main()
