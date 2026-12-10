"""Truthful target-to-pose association and interrupt precedence (#71).

Specification: docs/spec/video-processing.md §3.4 and
docs/spec/output-and-failure-semantics.md §3.2 rule 5.

Contracts: VID-08, OUT-02
"""
import unittest
from unittest.mock import MagicMock, patch

from src.skialyze import errors as skialyze_errors
from src.skialyze.target_selection import StickyLargestTargetSelector
from tests.fakes import FakeBackend, FakeTrack, PipelineHarness, coco_pose, video_module

W, H = 640, 480
TARGET = (200, 100, 80, 200)
NEIGHBOUR = (250, 110, 80, 200)       # overlaps TARGET (IoU about 0.34)
FULL_FRAME_MIN_IOU = video_module.FULL_FRAME_MIN_IOU
FULL_FRAME_MIN_MARGIN = video_module.FULL_FRAME_MIN_MARGIN


def _pose(bbox, label="target", score=50):
    return coco_pose(bbox, {"label": label, "score": score})


def _label(result):
    return None if result is None else result[1]["label"]


class MatchedDetectionPoseTest(unittest.TestCase):
    """Normal mode: only the pose estimated for the selected detection."""

    def test_exact_detection_is_used(self):
        poses = [_pose(NEIGHBOUR, "neighbour"), _pose(TARGET)]
        self.assertEqual(_label(video_module.pose_for_selected_detection(poses, TARGET, W, H)),
                         "target")

    def test_clipped_detection_matches_the_clipped_selected_box(self):
        raw = (-10, 100, 90, 200)                    # extends past the left edge
        poses = [_pose(raw)]
        self.assertEqual(_label(video_module.pose_for_selected_detection(poses, (0, 100, 80, 200), W, H)),
                         "target")

    def test_no_iou_fallback(self):
        # The target's own detection produced no pose; a heavy overlap is not enough.
        near = (202, 101, 80, 200)
        poses = [_pose(near, "other")]
        self.assertIsNone(video_module.pose_for_selected_detection(poses, TARGET, W, H))

    def test_no_selected_box(self):
        self.assertIsNone(video_module.pose_for_selected_detection([_pose(TARGET)], None, W, H))


class FullFramePoseTest(unittest.TestCase):
    """Fast mode: IoU >= 0.5 with a margin >= 0.3 over the second-best pose."""

    def _match(self, *boxes, target=(0, 0, 100, 100)):
        poses = [_pose(box, f"p{i}") for i, box in enumerate(boxes)]
        return _label(video_module.pose_for_planned_box(poses, target, W, H))

    def test_thresholds(self):
        self.assertEqual(FULL_FRAME_MIN_IOU, 0.5)
        self.assertEqual(FULL_FRAME_MIN_MARGIN, 0.3)

    def test_iou_boundary(self):
        self.assertEqual(self._match((0, 0, 50, 100)), "p0")          # IoU 0.50
        self.assertIsNone(self._match((0, 0, 49, 100)))               # IoU 0.49

    def test_margin_boundary(self):
        # Best IoU 0.9; a second pose with IoU 0.6 leaves exactly 0.3.
        self.assertEqual(self._match((0, 0, 90, 100), (0, 0, 60, 100)), "p0")
        self.assertIsNone(self._match((0, 0, 90, 100), (0, 0, 61, 100)))

    def test_a_distant_or_weakly_overlapping_person_is_not_used(self):
        self.assertIsNone(self._match((80, 80, 100, 100)))
        self.assertIsNone(self._match((300, 300, 50, 50)))

    def test_best_pose_wins_regardless_of_order(self):
        self.assertEqual(self._match((200, 200, 50, 50), (0, 0, 95, 100)), "p1")


class SelectorMatchedFlagTest(unittest.TestCase):

    def test_selector_reports_whether_the_target_was_matched(self):
        selector = StickyLargestTargetSelector(W, H)
        self.assertEqual(selector.select([FakeTrack("a", TARGET)]), TARGET)
        self.assertTrue(selector.matched)
        self.assertEqual(selector.select([FakeTrack("a", None, predicted=TARGET, coasting=1)]),
                         TARGET)
        self.assertFalse(selector.matched)
        self.assertIsNone(selector.select([]))
        self.assertFalse(selector.matched)


class _ScriptedTracker:
    def __init__(self, frames):
        self._frames = list(frames)

    def update_tracks(self, detections, frame=None):
        return self._frames.pop(0) if self._frames else []


class NormalPipelineTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")

    def _run(self, tracks, detections, estimate, target_mode="largest", plan=None):
        labels = []
        overrides = dict(
            run_yolo_detection=MagicMock(side_effect=detections),
            create_deepsort_tracker=lambda _d: _ScriptedTracker(tracks),
            draw_info_panel=lambda _f, a, **_k: labels.append(a["label"] if a else None),
        )
        if plan is not None:
            overrides["build_longest_track_plan"] = lambda *a, **k: plan
        with self.harness.video(FakeBackend(estimate=estimate), frame_count=len(detections),
                                width=W, height=H, **overrides):
            video_module.process_video(video_file="clip.mp4", target_mode=target_mode)
        return labels

    @staticmethod
    def _by_box(_frame, bbox):
        return _pose(bbox, "target" if tuple(bbox) == TARGET else "neighbour")

    def test_coasting_target_is_not_filled_with_a_nearby_person(self):
        tracks = [[FakeTrack("a", TARGET)],
                  [FakeTrack("a", None, predicted=TARGET, coasting=1),
                   FakeTrack("b", NEIGHBOUR, confirmed=False)]]
        labels = self._run(tracks, [[TARGET], [NEIGHBOUR]], self._by_box)
        self.assertEqual(labels, ["target", None])

    def test_matched_target_without_its_own_pose_has_no_analysis(self):
        def estimate(_frame, bbox):
            return (None, None) if tuple(bbox) == TARGET else _pose(bbox, "neighbour")

        tracks = [[FakeTrack("a", TARGET), FakeTrack("b", NEIGHBOUR)]] * 1
        labels = self._run([[FakeTrack("a", TARGET)]] + tracks,
                           [[TARGET], [TARGET, NEIGHBOUR]], estimate)
        self.assertEqual(labels, [None, None])

    def test_longest_predicted_plan_frame_has_no_analysis(self):
        plan = video_module.TargetTrackPlan(
            track_id=1, stats=video_module.TrackStats(track_id=1),
            frame_bboxes={1: TARGET, 2: TARGET}, matched_frames={1})
        labels = self._run([], [[TARGET], [NEIGHBOUR]], self._by_box,
                           target_mode="longest", plan=plan)
        self.assertEqual(labels, ["target", None])


class LongestPlanMatchedFramesTest(unittest.TestCase):

    def test_plan_records_matched_frames(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        tracks = [[FakeTrack(1, TARGET)], [FakeTrack(1, None, predicted=TARGET, coasting=1)],
                  [FakeTrack(1, TARGET)]]
        with harness.video(FakeBackend(), frame_count=3, width=W, height=H,
                           run_yolo_detection=MagicMock(return_value=[TARGET]),
                           create_deepsort_tracker=lambda _d: _ScriptedTracker(tracks)):
            plan = video_module.build_longest_track_plan(
                "clip.mp4", W, H, 3, object(), "cpu", False, "cpu")
        self.assertEqual(sorted(plan.frame_bboxes), [1, 2, 3])
        self.assertEqual(plan.matched_frames, {1, 3})
        self.assertTrue(plan.is_matched(1))
        self.assertFalse(plan.is_matched(2))


class FastPipelineTest(unittest.TestCase):

    def test_fast_longest_uses_only_confident_matches_on_matched_plan_frames(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        plan = video_module.TargetTrackPlan(
            track_id=1, stats=video_module.TrackStats(track_id=1),
            frame_bboxes={1: TARGET, 2: TARGET, 3: TARGET}, matched_frames={1, 3})
        frames = iter([
            [_pose((198, 98, 84, 204), "target")],                         # clear match
            [_pose((198, 98, 84, 204), "target")],                         # plan frame predicted
            [_pose((205, 100, 80, 200), "a"), _pose((215, 100, 80, 200), "b")],  # ambiguous
        ])
        labels = []
        with harness.video(
            FakeBackend(estimate_full_frame=lambda _f: next(frames)), frame_count=3,
            width=W, height=H, build_longest_track_plan=lambda *a, **k: plan,
            draw_info_panel=lambda _f, a, **_k: labels.append(a["label"] if a else None),
        ):
            video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                       target_mode="longest")
        self.assertEqual(labels, ["target", None, None])


class InterruptAndOutputFailureTest(unittest.TestCase):

    def test_output_failure_wins_and_the_interruption_is_logged(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        calls = {"n": 0}

        def estimate_full_frame(_frame):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            return [coco_pose(TARGET, {"angles": {}, "evaluations": {}, "score": 60})]

        real_write = video_module.write_image
        with harness.video(FakeBackend(estimate_full_frame=estimate_full_frame),
                           frame_count=4, draw_info_panel=lambda *_a, **_k: None), \
                patch.object(video_module, "write_image",
                             side_effect=lambda path, *a, **k: False
                             if str(path).endswith("best_shot.jpg") else real_write(path, *a, **k)):
            with self.assertRaises(skialyze_errors.OutputError) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertNotIsInstance(ctx.exception, skialyze_errors.ProcessingInterrupted)
        logs = "\n".join(harness.logs)
        error_at = logs.index("Error: could not write the best shot")
        interrupted_at = logs.index("処理が中断されました")
        self.assertLess(error_at, interrupted_at)
        self.assertNotIn("処理が完了しました", logs)


if __name__ == "__main__":
    unittest.main()
