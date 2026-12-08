"""`longest` pre-scan eligibility and ranking (Issue #36).

Specification: docs/spec/video-processing.md §3.0 "Eligibility and ranking".

Contracts: VID-02
"""
import unittest
from unittest.mock import patch

from tests.fakes import FakeBackend, PipelineHarness, video_module

FRAME_W, FRAME_H = 1280, 720
TINY = (800, 370, 15, 23)      # ~3% of the frame height, like the IMG_4460 bystander
TALL = (300, 300, 80, 115)     # ~16% of the frame height


def _stats(track_id, bbox, matched, predicted=0):
    """Build TrackStats with ``matched`` matched and ``predicted`` coasting frames."""
    stats = video_module.TrackStats(track_id=track_id)
    frame = 0
    for _ in range(matched):
        frame += 1
        stats.update(frame, bbox, FRAME_W, FRAME_H, matched=True)
    for _ in range(predicted):
        frame += 1
        stats.update(frame, bbox, FRAME_W, FRAME_H, matched=False)
    return stats


def _choose(stats, ratio=0.05):
    return video_module.choose_longest_track(
        {s.track_id: s for s in stats}, FRAME_H, ratio,
    )


class ChooseLongestTrackTest(unittest.TestCase):

    def test_tiny_long_lived_track_is_not_eligible(self):
        chosen = _choose([_stats(6, TINY, matched=300), _stats(22, TALL, matched=200)])
        self.assertEqual(chosen.track_id, 22)

    def test_zero_ratio_disables_the_size_filter(self):
        chosen = _choose([_stats(6, TINY, matched=300), _stats(22, TALL, matched=200)],
                         ratio=0.0)
        self.assertEqual(chosen.track_id, 6)

    def test_ranking_counts_matched_frames_not_predicted_ones(self):
        coasting = _stats(1, TALL, matched=100, predicted=200)
        steady = _stats(2, TALL, matched=190)
        self.assertGreater(coasting.frames_seen, steady.frames_seen)
        self.assertEqual(_choose([coasting, steady]).track_id, 2)

    def test_equal_matched_frames_prefer_the_larger_track(self):
        bigger = (300, 300, 120, 160)
        chosen = _choose([_stats(1, TALL, matched=100), _stats(2, bigger, matched=100)])
        self.assertEqual(chosen.track_id, 2)

    def test_no_eligible_track_returns_none(self):
        self.assertIsNone(_choose([_stats(6, TINY, matched=300)]))
        self.assertIsNone(_choose([]))

    def test_median_height_ignores_predicted_frames(self):
        stats = _stats(1, TALL, matched=3)
        stats.update(10, (300, 300, 80, 10), FRAME_W, FRAME_H, matched=False)
        self.assertEqual(stats.median_matched_height, 115)


class _Track:
    def __init__(self, track_id, bbox, matched=True):
        self.track_id = track_id
        self._bbox = bbox
        self.time_since_update = 0 if matched else 1

    def is_confirmed(self):
        return True

    def to_ltrb(self, orig=False, orig_strict=False):
        x, y, w, h = self._bbox
        return (x, y, x + w, y + h)


class _ScriptedTracker:
    """Returns the scripted track list for each frame in turn."""

    def __init__(self, frames):
        self._frames = list(frames)

    def update_tracks(self, detections, frame=None):
        return self._frames.pop(0) if self._frames else []


class BuildLongestTrackPlanTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def _plan(self, frames, ratio=0.05, metadata_frames=None):
        tracker = _ScriptedTracker(frames)
        if metadata_frames is None:
            metadata_frames = len(frames)
        with self.harness.video(FakeBackend(), frame_count=len(frames),
                                width=FRAME_W, height=FRAME_H,
                                create_deepsort_tracker=lambda _device: tracker,
                                LONGEST_MIN_HEIGHT_RATIO=ratio):
            return video_module.build_longest_track_plan(
                "clip.mp4", FRAME_W, FRAME_H, metadata_frames, object(), "cpu", False, "cpu",
            )

    def test_coverage_log_uses_decoded_frames_not_metadata(self):
        # Issue #68: approximate or zero CAP_PROP_FRAME_COUNT must not skew it.
        for metadata_frames in (0, 3, 100):
            with self.subTest(metadata_frames=metadata_frames):
                self.harness.logs.clear()
                frames = [[_Track(22, TALL)] for _ in range(6)]
                frames[0] = frames[1] = []
                self._plan(frames, metadata_frames=metadata_frames)
                [line] = [log for log in self.harness.logs if "Target track selected" in log]
                self.assertIn("matched=4/6 decoded frames (66.7%)", line)

    def test_plan_follows_the_tall_track_over_a_longer_tiny_one(self):
        frames = [[_Track(6, TINY)] for _ in range(6)]
        for i in range(2, 6):
            frames[i].append(_Track(22, TALL))
        plan = self._plan(frames)
        self.assertEqual(plan.track_id, 22)
        self.assertEqual(sorted(plan.frame_bboxes), [3, 4, 5, 6])
        self.assertIn("22", "\n".join(self.harness.logs))

    def test_no_eligible_track_warns_and_returns_none(self):
        frames = [[_Track(6, TINY)] for _ in range(4)]
        self.assertIsNone(self._plan(frames))
        warning = "\n".join(line for line in self.harness.logs if "Warning" in line)
        self.assertIn("5%", warning)
        self.assertIn("largest", warning)

    def test_predicted_frames_stay_in_the_plan(self):
        frames = [[_Track(22, TALL)], [_Track(22, TALL, matched=False)], [_Track(22, TALL)]]
        plan = self._plan(frames)
        self.assertEqual(sorted(plan.frame_bboxes), [1, 2, 3])
        self.assertEqual(plan.stats.frames_matched, 2)


if __name__ == "__main__":
    unittest.main()
