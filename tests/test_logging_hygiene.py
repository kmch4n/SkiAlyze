"""Log hygiene: exception-safe stderr suppression and SAM3D stdout banner (#67).

Specification: docs/spec/output-and-failure-semantics.md §4 and
docs/spec/pose-backends-and-data-contracts.md §5. No model, GPU or weights.

Contracts: OUT-05
"""
import contextlib
import io
import sys
import unittest
from unittest import mock

import numpy as np

from src.skisense import _logging
from src.skisense.backends import sam3d_backend
from src.skisense.backends.sam3d_backend import Sam3dBackend

BANNER = "####### Please make sure the input image is in RGB format\n"


class SuppressStderrEnterTest(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch.object(_logging, "DEBUG", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_open_failure_restores_stderr_and_closes_dup(self):
        original = sys.stderr
        with mock.patch.object(_logging.os, "dup", return_value=77) as dup, \
                mock.patch.object(_logging.os, "open", side_effect=OSError(9, "bad")), \
                mock.patch.object(_logging.os, "dup2") as dup2, \
                mock.patch.object(_logging.os, "close") as close:
            with self.assertRaises(OSError):
                _logging.SuppressStderr().__enter__()
        self.assertIs(sys.stderr, original)
        dup.assert_called_once_with(2)
        dup2.assert_not_called()
        close.assert_called_once_with(77)

    def test_dup_failure_restores_stderr_without_closing(self):
        original = sys.stderr
        with mock.patch.object(_logging.os, "dup", side_effect=OSError(9, "bad")), \
                mock.patch.object(_logging.os, "close") as close:
            with self.assertRaises(OSError):
                _logging.SuppressStderr().__enter__()
        self.assertIs(sys.stderr, original)
        close.assert_not_called()

    def test_dup2_failure_closes_both_descriptors(self):
        original = sys.stderr
        with mock.patch.object(_logging.os, "dup", return_value=77), \
                mock.patch.object(_logging.os, "open", return_value=78), \
                mock.patch.object(_logging.os, "dup2", side_effect=OSError(9, "bad")), \
                mock.patch.object(_logging.os, "close") as close:
            with self.assertRaises(OSError):
                _logging.SuppressStderr().__enter__()
        self.assertIs(sys.stderr, original)
        self.assertEqual(sorted(c.args[0] for c in close.call_args_list), [77, 78])

    def test_normal_path_replaces_and_restores_stderr(self):
        original = sys.stderr
        with _logging.SuppressStderr():
            self.assertIsNot(sys.stderr, original)
            print("hidden", file=sys.stderr)
        self.assertIs(sys.stderr, original)


class _PrintingEstimator:
    def process_one_image(self, image, **kwargs):
        print(BANNER, end="")
        return []


def _backend() -> Sam3dBackend:
    backend = object.__new__(Sam3dBackend)
    backend._estimator = _PrintingEstimator()
    backend._inference_type = "body"
    return backend


def _run_both(backend: Sam3dBackend) -> str:
    frame = np.zeros((480, 640, 3), np.uint8)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        backend.estimate(frame, (200, 100, 100, 300))
        backend.estimate_full_frame(frame)
    return buffer.getvalue()


class Sam3dStdoutBannerTest(unittest.TestCase):

    def test_stdout_silent_when_debug_off(self):
        with mock.patch.object(sam3d_backend, "DEBUG", False):
            self.assertEqual(_run_both(_backend()), "")

    def test_stdout_passes_through_when_debug_on(self):
        with mock.patch.object(sam3d_backend, "DEBUG", True):
            self.assertEqual(_run_both(_backend()), BANNER * 2)


if __name__ == "__main__":
    unittest.main()
