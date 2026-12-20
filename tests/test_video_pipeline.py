"""End-to-end smoke test of the normal video pipeline through the harness.

Specification: docs/spec/video-processing.md §1 and §4 (observed behaviour).

Contracts: VID-01
"""
import unittest

from tests.fakes import FakeBackend, FakeTracker, PipelineHarness, coco_pose, video_module

TARGET = (20, 8, 16, 32)


class _Track:
    track_id = 1

    def is_confirmed(self):
        return True

    def to_ltrb(self, orig=False, orig_strict=False):
        x, y, w, h = TARGET
        return (x, y, x + w, y + h)


def _pose(frame, bbox):
    return coco_pose(bbox, {"angles": {}, "evaluations": {}, "score": 60})


class NormalVideoSmokeTest(unittest.TestCase):

    def test_tracked_target_is_analyzed_and_the_video_is_written(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = FakeBackend(estimate=_pose)
        tracker = FakeTracker([_Track()])
        panels = []

        with harness.video(
            backend, frame_count=4, detections=[TARGET], zoom=True,
            create_deepsort_tracker=lambda _device: tracker,
            draw_info_panel=lambda _frame, analysis, **_kw: panels.append(analysis),
        ):
            video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                       video_format="source")

        self.assertEqual(backend.estimate_calls, [TARGET] * 4)
        self.assertEqual(tracker.update_calls, 4)
        self.assertEqual(len(panels), 4)
        self.assertTrue(all(a is not None for a in panels))
        self.assertTrue(backend.closed)
        self.assertEqual(len(harness.captures), 1)
        self.assertTrue(harness.captures[0].released)
        runs = harness.run_dirs()
        self.assertEqual(len(runs), 1)
        annotated = runs[0] / "video_pose.mp4"
        self.assertTrue(annotated.is_file())
        self.assertGreater(annotated.stat().st_size, 0)
        self.assertFalse((runs[0] / "best_shot.jpg").exists())


if __name__ == "__main__":
    unittest.main()
