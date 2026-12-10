"""Ultralytics calls request precision with ``quantize``, never ``half``.

Ultralytics 8.4.215 logs a deprecation warning on every call that passes
``half`` or ``int8``. CUDA must still run in FP16 (``quantize=16``) and
MPS/CPU in FP32 (``quantize=None``).

Specification: docs/spec/cli-and-configuration.md §5.1.

Contracts: DEV-02
"""
import unittest

import numpy as np

from src.skialyze import main
from src.skialyze.backends.yolo11_backend import Yolo11Backend, _resolve_pose_device

FRAME = np.zeros((64, 64, 3), dtype=np.uint8)
DEPRECATED_PRECISION_ARGS = ("half", "int8")


class RecordingModel:
    """Ultralytics stand-in that records keyword arguments and finds nobody."""

    def __init__(self):
        self.calls = []

    def __call__(self, source, **kwargs):
        self.calls.append(kwargs)
        return []


def _backend(model: RecordingModel, device_str: str) -> Yolo11Backend:
    backend = Yolo11Backend.__new__(Yolo11Backend)
    backend._model = model
    backend._yolo_device, backend._yolo_half = _resolve_pose_device(None, device_str != "cpu", device_str)
    return backend


class UltralyticsPrecisionTest(unittest.TestCase):

    def assert_precision(self, kwargs: dict, expected_quantize) -> None:
        for name in DEPRECATED_PRECISION_ARGS:
            self.assertNotIn(name, kwargs)
        self.assertIn("quantize", kwargs)
        self.assertEqual(kwargs["quantize"], expected_quantize)

    def test_detection_uses_quantize(self):
        for yolo_half, expected in ((True, 16), (False, None)):
            with self.subTest(yolo_half=yolo_half):
                model = RecordingModel()
                self.assertEqual(main.run_yolo_detection(model, FRAME, 0, yolo_half), [])
                self.assertEqual(len(model.calls), 1)
                self.assert_precision(model.calls[0], expected)

    def test_pose_uses_quantize_per_device(self):
        for device_str, expected in (("cuda", 16), ("mps", None), ("cpu", None)):
            with self.subTest(device=device_str):
                model = RecordingModel()
                backend = _backend(model, device_str)
                self.assertIsNone(backend._infer_landmarks(FRAME, target_box=(0, 0, 10, 10)))
                self.assertEqual(backend.estimate_full_frame(FRAME), [])
                self.assertEqual(len(model.calls), 2)
                for kwargs in model.calls:
                    self.assert_precision(kwargs, expected)


if __name__ == "__main__":
    unittest.main()
