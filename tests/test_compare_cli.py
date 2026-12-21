"""compare.py outcomes and exit codes follow the run.py convention (#73).

Specification: docs/spec/cli-and-configuration.md §2.1 and
docs/spec/model-comparison.md §2-§3. Detector, backends and captures are
fakes; files are written only to temporary directories.

Contracts: CMP-01, CMP-04
"""
import contextlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.skialyze import pose_comparison
from src.skialyze.errors import (
    ComparisonInputError,
    MissingComparisonInputError,
    OutputError,
    SkiAlyzeError,
)
from src.skialyze.pose_topology import COCO_17

ROOT = Path(__file__).resolve().parents[1]
BBOX = (10, 10, 40, 80)


def _run_cli(*args, compare=None):
    """Run compare.py as ``__main__``; return (exit code, stdout, stderr, mock)."""
    compare = compare or MagicMock(return_value=Path("out"))
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with patch.object(sys, "argv", ["compare.py", *args]), \
            patch.object(pose_comparison, "compare", compare), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            runpy.run_path(str(ROOT / "compare.py"), run_name="__main__")
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue(), compare


class ArgumentValidationTest(unittest.TestCase):

    def test_malformed_arguments_exit_2_before_comparing(self):
        cases = [
            ("--frames", "a"), ("--frames", "1.5"), ("--frames", "-1"),
            ("--frames", "3,x"), ("--models", ""), ("--models", " , "),
            ("--models", "sam3d,sam3d"), ("--models", "sam3d,foo"),
            ("--models", "sam3d,,yolo11"),
        ]
        for option, value in cases:
            with self.subTest(option=option, value=value):
                code, _out, err, compare = _run_cli("clip.mp4", f"{option}={value}")
                self.assertEqual(code, 2)
                self.assertIn("usage:", err)
                self.assertNotIn("Traceback", err)
                compare.assert_not_called()

    def test_valid_arguments_are_parsed(self):
        code, out, _err, compare = _run_cli(
            "clip.mp4", "--frames= 3, 1 ,", "--models= yolo26 ,yolo11")
        self.assertEqual(code, 0)
        compare.assert_called_once_with("clip.mp4", ["yolo26", "yolo11"], indices=[3, 1])
        self.assertIn("Comparison saved to: out", out)

    def test_empty_frames_mean_the_default_frames(self):
        _code, _out, _err, compare = _run_cli("clip.mp4", "--frames=")
        self.assertEqual(compare.call_args.kwargs["indices"], [])
        _code, _out, _err, compare = _run_cli("clip.mp4")
        self.assertEqual(compare.call_args.args[1], ["sam3d", "yolo11", "yolo26", "rtmw3d"])


class OutcomeMappingTest(unittest.TestCase):

    def test_expected_failures_exit_1_without_traceback(self):
        for error in (MissingComparisonInputError("Input file not found: clip.mp4"),
                      ComparisonInputError("Frame 9 is outside 0..4"),
                      OutputError("Could not write results.json")):
            with self.subTest(error=type(error).__name__):
                code, _out, err, _ = _run_cli("clip.mp4", compare=MagicMock(side_effect=error))
                self.assertEqual(code, 1)
                self.assertEqual(err.strip(), f"Error: {error}")

    def test_interrupt_exits_130(self):
        code, _out, err, _ = _run_cli(
            "clip.mp4", compare=MagicMock(side_effect=KeyboardInterrupt))
        self.assertEqual(code, 130)
        self.assertEqual(err.strip(), "Comparison interrupted")

    def test_unexpected_errors_keep_their_traceback(self):
        with self.assertRaises(RuntimeError):
            _run_cli("clip.mp4", compare=MagicMock(side_effect=RuntimeError("boom")))

    def test_error_types_stay_compatible(self):
        self.assertTrue(issubclass(ComparisonInputError, ValueError))
        self.assertTrue(issubclass(ComparisonInputError, SkiAlyzeError))
        self.assertTrue(issubclass(MissingComparisonInputError, FileNotFoundError))
        self.assertTrue(issubclass(MissingComparisonInputError, ComparisonInputError))


class StubCapture:
    """A video of ``count`` frames; frame ``unreadable`` fails to decode."""

    def __init__(self, count, opened=True, unreadable=None, seek_failure=None):
        self.seek_failure = seek_failure
        self.read_positions = []
        self.count, self.opened, self.unreadable = count, opened, unreadable
        self.position = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.count if prop == pose_comparison.cv2.CAP_PROP_FRAME_COUNT else 0

    def set(self, prop, value):
        if value == self.seek_failure:
            return False
        self.position = int(value)
        return True

    def read(self):
        self.read_positions.append(self.position)
        if self.position == self.unreadable:
            return False, None
        return True, np.full((8, 8, 3), self.position, np.uint8)

    def release(self):
        self.released = True


class FakeLandmark:
    x, y, visibility = 0.5, 0.5, 0.9


class FakeBackend:
    def __init__(self, error=None):
        self.error = error
        self.closed = False

    def estimate(self, frame, bbox):
        if self.error:
            raise self.error
        return {"bbox": bbox, "topology": COCO_17,
                "landmarks": [FakeLandmark() for _ in range(17)]}, None

    def close(self):
        self.closed = True


class CompareFailureTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out_root = self.root / "output"
        self.out_root.mkdir()
        self.input = self.root / "clip.mp4"
        self.input.write_bytes(b"x")

    @contextlib.contextmanager
    def _patched(self, capture=None, backend=None, detections=(BBOX,)):
        patches = [
            patch.object(pose_comparison, "OUTPUT_DIR", self.out_root),
            patch.object(pose_comparison.cv2, "VideoCapture",
                         lambda _p: capture or StubCapture(5)),
            patch.object(pose_comparison, "_make_backend",
                         lambda *a: backend or FakeBackend()),
            patch("src.skialyze.main.resolve_device", lambda pref: ("cpu", False, "cpu")),
            patch("src.skialyze.main.load_yolo_model", lambda *a: object()),
            patch("src.skialyze.main.run_yolo_detection", lambda *a: list(detections)),
        ]
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            yield

    def _compare(self, path=None, indices=(1,)):
        return pose_comparison.compare(str(path or self.input), ["yolo26"],
                                       indices=list(indices))

    def test_missing_input(self):
        with self._patched(), self.assertRaises(MissingComparisonInputError) as ctx:
            self._compare(self.root / "missing.mp4")
        self.assertIn("missing.mp4", str(ctx.exception))

    def test_input_failures_raise_comparison_input_error(self):
        image = self.root / "broken.jpg"
        image.write_bytes(b"not an image")
        cases = {
            "unreadable image": dict(path=image),
            "unopenable video": dict(capture=StubCapture(5, opened=False)),
            "frame out of range": dict(indices=(5,)),
            "negative frame": dict(indices=(-1,)),
            "unreadable frame": dict(capture=StubCapture(5, unreadable=2), indices=(2,)),
            "empty video": dict(capture=StubCapture(0), indices=()),
            "no person": dict(detections=()),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                with self._patched(capture=case.get("capture"),
                                   detections=case.get("detections", (BBOX,))):
                    with self.assertRaises(ComparisonInputError):
                        self._compare(case.get("path"), case.get("indices", (1,)))
                self.assertEqual(list(self.out_root.iterdir()), [])

    def test_failed_seek_is_an_input_error_before_read_or_output(self):
        capture = StubCapture(5, seek_failure=3)
        with self._patched(capture=capture):
            code, _, stderr, _ = _run_cli(str(self.input), "--frames", "3",
                                          compare=pose_comparison.compare)
        self.assertEqual(code, 1)
        self.assertIn("Error: Could not seek to frame 3", stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertEqual(capture.read_positions, [])
        self.assertTrue(capture.released)
        self.assertEqual(list(self.out_root.iterdir()), [])

    def test_successful_multiple_seeks_preserve_indices_and_pixels(self):
        capture = StubCapture(5)
        with self._patched(capture=capture):
            samples = pose_comparison._load_samples(self.input, [3, 0, 2])
        self.assertEqual([(index, int(frame[0, 0, 0])) for index, frame in samples],
                         [(3, 3), (0, 0), (2, 2)])
        self.assertEqual(capture.read_positions, [3, 0, 2])
        self.assertTrue(capture.released)

    def test_results_write_failure_is_an_output_error(self):
        original = Path.write_text

        def write_text(path, *args, **kwargs):
            if path.name == "results.json":
                raise PermissionError("denied")
            return original(path, *args, **kwargs)

        with self._patched(), patch.object(Path, "write_text", write_text), \
                self.assertRaises(OutputError) as ctx:
            self._compare()
        self.assertIn("results.json", str(ctx.exception))

    def test_directory_creation_failure_is_an_output_error(self):
        with self._patched(), \
                patch.object(pose_comparison, "create_run_output_dir",
                             side_effect=PermissionError("denied")), \
                self.assertRaises(OutputError):
            self._compare()

    def test_interrupt_closes_the_backend_and_writes_no_results(self):
        backend = FakeBackend(error=KeyboardInterrupt())
        with self._patched(backend=backend), self.assertRaises(KeyboardInterrupt):
            self._compare()
        self.assertTrue(backend.closed)
        run_dirs = list(self.out_root.iterdir())
        self.assertEqual(len(run_dirs), 1)
        self.assertFalse((run_dirs[0] / "results.json").exists())


if __name__ == "__main__":
    unittest.main()
