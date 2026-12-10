"""The regular pipeline must select a usable pose model for each run.

Contracts: CLI-01
"""

import unittest
from unittest.mock import patch

from src.skialyze.backends import AVAILABLE_BACKENDS, get_backend, resolve_backend_name


class BackendSelectionTests(unittest.TestCase):
    def test_configured_backend_is_used_without_an_explicit_choice(self):
        self.assertIn("yolo26", AVAILABLE_BACKENDS)
        # Non-default values, so a resolver that ignored config would fail.
        for configured in ("sam3d", "yolo11", "yolo26"):
            with self.subTest(configured=configured),                     patch("src.skialyze.config.POSE_BACKEND", configured),                     patch("src.skialyze.config.POSE_BACKEND_ERROR", None):
                self.assertEqual(resolve_backend_name(), configured)
                self.assertEqual(resolve_backend_name("  "), configured)

    def test_yolo26_builds_with_its_own_checkpoint(self):
        with patch("src.skialyze.backends.yolo11_backend.Yolo11Backend._build_model"):
            backend = get_backend(backend="yolo26")
        self.assertEqual(backend.model_filename, "yolo26x-pose.pt")
        self.assertIn("YOLO26", backend.display_name)

    def test_explicit_choice_overrides_the_configured_backend(self):
        with patch("src.skialyze.config.POSE_BACKEND", "sam3d"),                 patch("src.skialyze.config.POSE_BACKEND_ERROR", None):
            self.assertEqual(resolve_backend_name(" YOLO11 "), "yolo11")
            with patch("src.skialyze.backends.yolo11_backend.Yolo11Backend._build_model"):
                backend = get_backend(backend="yolo11")
        self.assertEqual(backend.model_filename, "yolo11x-pose.pt")


if __name__ == "__main__":
    unittest.main()
