"""Annotated video writer contract (Issue #17).

Contract: docs/spec/output-and-failure-semantics.md §3.1. The capture and
pose backend are mocked, so these tests run on CPU without model weights.

Contracts: OUT-01
"""
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import src.skialyze as skialyze_pkg
from tests.fakes import FakeBackend, PipelineHarness, video_module as skialyze_main

COMPLETION_MESSAGE = "処理が完了しました"
REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeWriter:
    """``cv2.VideoWriter`` replacement that never touches the disk."""

    def __init__(self, opened: bool):
        self._opened = opened
        self.frames_written = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def write(self, _frame) -> None:
        self.frames_written += 1

    def release(self) -> None:
        self.released = True


class ProcessVideoWriterContractTest(unittest.TestCase):
    """Writer open/completion checks across the fast video path."""

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")
        self.backend = FakeBackend()
        self.logs = self.harness.logs

    def _run(self, frame_count: int, writer_factory=None, fast_mode=True,
             target_mode="largest", zoom=False, extra_patches=None):
        # ``extra_patches`` override the harness's detector/tracker stubs.
        with self.harness.video(self.backend, frame_count=frame_count, zoom=zoom,
                                **(extra_patches or {})) as stack:
            if writer_factory is not None:
                stack.enter_context(patch.object(
                    skialyze_main.cv2, "VideoWriter", side_effect=writer_factory,
                ))
            skialyze_main.process_video(
                video_file="clip.mp4", fast_mode=fast_mode, target_mode=target_mode,
                video_format="source",
            )

    def _run_dirs(self):
        return self.harness.run_dirs()

    def _assert_released(self):
        self.assertTrue(self.backend.closed)
        self.assertTrue(all(c.released for c in self.harness.captures))

    def test_writer_open_failure_raises_before_inference(self):
        writer = _FakeWriter(opened=False)
        with self.assertRaises(skialyze_main.VideoOutputError):
            self._run(frame_count=3, writer_factory=lambda *_a: writer)
        self.assertEqual(self.backend.full_frame_calls, 0)
        self.assertTrue(writer.released)
        self._assert_released()
        self.assertEqual(self._run_dirs(), [])
        self.assertNotIn(COMPLETION_MESSAGE, " ".join(self.logs))
        self.assertTrue(any("mp4v" in line for line in self.logs))

    def test_writer_open_failure_precedes_detector_and_prescan(self):
        detector = MagicMock()
        prescan = MagicMock()
        with self.assertRaises(skialyze_main.VideoOutputError):
            self._run(
                frame_count=3,
                writer_factory=lambda *_a: _FakeWriter(opened=False),
                fast_mode=False,
                target_mode="longest",
                zoom=True,
                extra_patches={
                    "load_yolo_model": detector,
                    "build_longest_track_plan": prescan,
                },
            )
        detector.assert_not_called()
        prescan.assert_not_called()
        self._assert_released()

    def test_writer_failure_is_reported_even_if_cleanup_fails(self):
        with patch.object(skialyze_main.os, "rmdir", side_effect=OSError("locked")):
            with self.assertRaises(skialyze_main.VideoOutputError):
                self._run(frame_count=3, writer_factory=lambda *_a: _FakeWriter(opened=False))
        self._assert_released()

    def test_successful_export_writes_a_nonempty_video(self):
        self._run(frame_count=3)
        runs = self._run_dirs()
        self.assertEqual(len(runs), 1)
        annotated = runs[0] / "video_pose_fast.mp4"
        self.assertTrue(annotated.is_file())
        self.assertGreater(annotated.stat().st_size, 0)
        self.assertTrue((runs[0] / "video.mp4").is_file())
        self.assertEqual(self.backend.full_frame_calls, 3)
        self._assert_released()
        self.assertTrue(any(COMPLETION_MESSAGE in line for line in self.logs))

    def test_zero_decoded_frames_is_a_failure(self):
        with self.assertRaises(skialyze_main.VideoOutputError):
            self._run(frame_count=0)
        self._assert_released()
        self.assertNotIn(COMPLETION_MESSAGE, " ".join(self.logs))

    def test_opened_writer_that_leaves_no_file_is_a_failure(self):
        writer = _FakeWriter(opened=True)
        with self.assertRaises(skialyze_main.VideoOutputError):
            self._run(frame_count=2, writer_factory=lambda *_a: writer)
        self.assertEqual(writer.frames_written, 2)
        self.assertTrue(writer.released)
        self._assert_released()
        self.assertNotIn(COMPLETION_MESSAGE, " ".join(self.logs))


class RunPyExitStatusTest(unittest.TestCase):
    """``run.py`` maps ``VideoOutputError`` to exit status 1."""

    def test_video_output_error_exits_with_status_one(self):
        def _fail(**_kwargs):
            raise skialyze_main.VideoOutputError("writer unavailable")

        with patch.object(skialyze_pkg, "process_video", side_effect=_fail), \
                patch.object(sys, "argv", ["run.py", "clip.mp4"]):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(REPO_ROOT / "run.py"), run_name="__main__")
        self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
