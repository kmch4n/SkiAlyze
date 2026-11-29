"""End-to-end smoke test of the normal video pipeline through the harness.

Specification: docs/spec/video-processing.md §1 and §4 (observed behaviour).

Contracts: VID-01
"""
import unittest
from unittest.mock import MagicMock

from src.skisense.pose_topology import COCO_17
from tests.fakes import FakeBackend, PipelineHarness, video_module

TARGET = (20, 8, 16, 32)


class _Landmark:
    def __init__(self, x, y, visibility=1.0):
        self.x, self.y, self.visibility = x, y, visibility


class _Track:
    track_id = 1

    def is_confirmed(self):
        return True

    def to_ltrb(self):
        x, y, w, h = TARGET
        return (x, y, x + w, y + h)


def _pose(frame, bbox):
    landmarks = [_Landmark(0.5, 0.1 + 0.05 * i) for i in range(COCO_17.num_landmarks)]
    entry = {"landmarks": landmarks, "bbox": tuple(bbox),
             "detection_bbox": tuple(bbox), "topology": COCO_17}
    analysis = {"angles": {}, "evaluations": {}, "score": 60}
    return entry, analysis


class NormalVideoSmokeTest(unittest.TestCase):

    def test_tracked_target_is_scored_and_the_video_is_written(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        (harness.input_dir / "clip.mp4").write_bytes(b"source")
        backend = FakeBackend(estimate=_pose)
        tracker = MagicMock()
        tracker.update_tracks.return_value = [_Track()]
        panels = []

        with harness.video(
            backend, frame_count=4, detections=[TARGET], zoom=True,
            create_deepsort_tracker=MagicMock(return_value=tracker),
            draw_info_panel=lambda _frame, analysis: panels.append(analysis),
        ):
            video_module.process_video(video_file="clip.mp4", target_mode="largest")

        self.assertEqual(backend.estimate_calls, [TARGET] * 4)
        self.assertEqual([a["score"] for a in panels], [60] * 4)
        self.assertTrue(backend.closed)
        runs = harness.run_dirs()
        self.assertEqual(len(runs), 1)
        annotated = runs[0] / "video_pose.mp4"
        self.assertTrue(annotated.is_file())
        self.assertGreater(annotated.stat().st_size, 0)
        self.assertTrue((runs[0] / "best_shot.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
