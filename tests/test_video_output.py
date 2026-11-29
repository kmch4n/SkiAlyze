"""Annotated video writer contract (Issue #17).

Contract: docs/spec/output-and-failure-semantics.md §3.1. The capture and
pose backend are mocked, so these tests run on CPU without model weights.

Contracts: OUT-01
"""
import importlib
import runpy
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import src.skisense as skisense_pkg

# Load the video pipeline submodule explicitly by its dotted name.
skisense_main = importlib.import_module("src.skisense.main")

WIDTH, HEIGHT, FPS = 64, 48, 10.0
COMPLETION_MESSAGE = "処理が完了しました"
REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeCapture:
    """Minimal ``cv2.VideoCapture`` replacement yielding fixed frames."""

    instances: list = []

    def __init__(self, frame_count: int):
        self._frames = [
            np.full((HEIGHT, WIDTH, 3), i * 20, dtype=np.uint8)
            for i in range(frame_count)
        ]
        self.released = False
        _FakeCapture.instances.append(self)

    def isOpened(self) -> bool:
        return True

    def get(self, prop):
        cv2 = skisense_main.cv2
        return {
            cv2.CAP_PROP_FPS: FPS,
            cv2.CAP_PROP_FRAME_WIDTH: WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT: HEIGHT,
            cv2.CAP_PROP_FRAME_COUNT: len(self._frames),
        }.get(prop, 0)

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def release(self) -> None:
        self.released = True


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


class _FakeBackend:
    """Pose backend stub that returns no poses."""

    display_name = "Fake backend"

    def __init__(self):
        self.full_frame_calls = 0
        self.closed = False

    def estimate_full_frame(self, _frame):
        self.full_frame_calls += 1
        return []

    def close(self) -> None:
        self.closed = True


class ProcessVideoWriterContractTest(unittest.TestCase):
    """Writer open/completion checks across the fast video path."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.input_dir = Path(self._tmp.name) / "input"
        self.output_dir = Path(self._tmp.name) / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()
        (self.input_dir / "clip.mp4").write_bytes(b"source")
        self.backend = _FakeBackend()
        self.logs: list[str] = []
        _FakeCapture.instances = []

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, frame_count: int, writer_factory=None, fast_mode=True,
             target_mode="largest", zoom=False, extra_patches=None):
        with ExitStack() as stack:
            stack.enter_context(patch.object(skisense_main, "INPUT_DIR", str(self.input_dir)))
            stack.enter_context(patch.object(skisense_main, "OUTPUT_DIR", str(self.output_dir)))
            stack.enter_context(patch.object(skisense_main, "ZOOM_ENABLED", zoom))
            for name, value in (extra_patches or {}).items():
                stack.enter_context(patch.object(skisense_main, name, value))
            stack.enter_context(patch.object(skisense_main, "SHOW_GUI", False))
            stack.enter_context(patch.object(
                skisense_main, "resolve_device",
                return_value=(torch.device("cpu"), False, "cpu"),
            ))
            stack.enter_context(patch.object(
                skisense_main, "get_backend", return_value=self.backend,
            ))
            stack.enter_context(patch.object(
                skisense_main, "log_message", side_effect=self.logs.append,
            ))
            stack.enter_context(patch.object(
                skisense_main.cv2, "VideoCapture",
                side_effect=lambda _path: _FakeCapture(frame_count),
            ))
            if writer_factory is not None:
                stack.enter_context(patch.object(
                    skisense_main.cv2, "VideoWriter", side_effect=writer_factory,
                ))
            skisense_main.process_video(
                video_file="clip.mp4", fast_mode=fast_mode, target_mode=target_mode,
            )

    def _run_dirs(self):
        return [p for p in self.output_dir.iterdir() if p.is_dir()]

    def _assert_released(self):
        self.assertTrue(self.backend.closed)
        self.assertTrue(all(c.released for c in _FakeCapture.instances))

    def test_writer_open_failure_raises_before_inference(self):
        writer = _FakeWriter(opened=False)
        with self.assertRaises(skisense_main.VideoOutputError):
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
        with self.assertRaises(skisense_main.VideoOutputError):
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
        with patch.object(skisense_main.os, "rmdir", side_effect=OSError("locked")):
            with self.assertRaises(skisense_main.VideoOutputError):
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
        with self.assertRaises(skisense_main.VideoOutputError):
            self._run(frame_count=0)
        self._assert_released()
        self.assertNotIn(COMPLETION_MESSAGE, " ".join(self.logs))

    def test_opened_writer_that_leaves_no_file_is_a_failure(self):
        writer = _FakeWriter(opened=True)
        with self.assertRaises(skisense_main.VideoOutputError):
            self._run(frame_count=2, writer_factory=lambda *_a: writer)
        self.assertEqual(writer.frames_written, 2)
        self.assertTrue(writer.released)
        self._assert_released()
        self.assertNotIn(COMPLETION_MESSAGE, " ".join(self.logs))


class RunPyExitStatusTest(unittest.TestCase):
    """``run.py`` maps ``VideoOutputError`` to exit status 1."""

    def test_video_output_error_exits_with_status_one(self):
        def _fail(**_kwargs):
            raise skisense_main.VideoOutputError("writer unavailable")

        with patch.object(skisense_pkg, "process_video", side_effect=_fail), \
                patch.object(sys, "argv", ["run.py", "clip.mp4"]):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(REPO_ROOT / "run.py"), run_name="__main__")
        self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
