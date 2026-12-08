"""Deep SORT confirms a new track on matched frame max(2, n_init) (#69).

Specification: docs/spec/video-processing.md §2 (track confirmation timing).

Contracts: VID-06
"""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module

W, H = 640, 480
PERSON = (200, 100, 80, 240)


class EmbeddingFreeTracker:
    """The installed Deep SORT with fixed appearance embeddings, so no
    embedder weights are loaded; confirmation logic is the library's own."""

    def __init__(self, n_init: int):
        self._tracker = DeepSort(max_age=30, n_init=n_init, embedder=None)

    def update_tracks(self, detections, frame=None):
        embeds = [np.ones(8, np.float32) for _ in detections]
        return self._tracker.update_tracks(detections, embeds=embeds)


def _first_confirmed_frame(n_init: int, frames: int = 5):
    tracker = EmbeddingFreeTracker(n_init)
    for frame_number in range(1, frames + 1):
        tracks = tracker.update_tracks([(list(PERSON), 1.0, "person")])
        if any(track.is_confirmed() for track in tracks):
            return frame_number
    return None


class ConfirmationTimingTest(unittest.TestCase):

    def test_confirmed_on_matched_frame_max_2_n_init(self):
        for n_init, expected in ((1, 2), (2, 2), (3, 3)):
            with self.subTest(n_init=n_init):
                self.assertEqual(_first_confirmed_frame(n_init), expected)

    def test_tracker_uses_the_configured_n_init(self):
        with patch.object(video_module, "DeepSort") as deep_sort, \
                patch.object(video_module, "DEEPSORT_N_INIT", 3):
            video_module.create_deepsort_tracker("cpu")
        self.assertEqual(deep_sort.call_args.kwargs["n_init"], 3)


class NormalModeFirstFrameTest(unittest.TestCase):
    """With the default n_init=1, normal mode never analyzes the first frame."""

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")

    def _run(self, frame_count: int, target_mode: str):
        labels = []
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(
            bbox, {"label": "person", "score": 50}))
        with self.harness.video(
            backend, frame_count=frame_count, width=W, height=H,
            run_yolo_detection=MagicMock(return_value=[PERSON]),
            create_deepsort_tracker=lambda _d: EmbeddingFreeTracker(1),
            draw_info_panel=lambda _f, a: labels.append(a["label"] if a else None),
        ):
            video_module.process_video(video_file="clip.mp4", target_mode=target_mode)
        return labels

    def test_first_frame_has_no_analysis(self):
        for mode in ("largest", "longest"):
            with self.subTest(target_mode=mode):
                self.assertEqual(self._run(3, mode), [None, "person", "person"])

    def test_one_frame_video_has_no_confirmed_target(self):
        for mode in ("largest", "longest"):
            with self.subTest(target_mode=mode):
                self.assertEqual(self._run(1, mode), [None])
                run = self.harness.run_dirs()[-1]
                self.assertFalse((run / "best_shot.jpg").exists())


if __name__ == "__main__":
    unittest.main()
