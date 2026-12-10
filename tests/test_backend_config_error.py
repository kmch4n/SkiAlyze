"""Invalid ``SKIALYZE_POSE_BACKEND`` is an error only when it would be used (#26).

Specification: docs/spec/cli-and-configuration.md §3.1.

Contracts: CFG-01
"""
import importlib
import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.skialyze.backends import get_backend, resolve_backend_name
from src.skialyze.errors import ConfigurationError, SkiAlyzeError
from tests.fakes import FakeBackend, PipelineHarness, image_module, video_module

config = importlib.import_module("src.skialyze.config")

ROOT = Path(__file__).resolve().parents[1]
PROBLEM = "SKIALYZE_POSE_BACKEND='sam3' is not one of yolo26, sam3d, yolo11"
WARNING = f"{PROBLEM}; using default yolo26"
HINT = "fix SKIALYZE_POSE_BACKEND in .env or pass --pose-backend"
ERROR_LINE = f"Error: {PROBLEM}; {HINT}"


class _ConfigIsolated(unittest.TestCase):
    """Pin the config state so a developer's real ``.env`` cannot leak in."""

    def _set_env_error(self, message):
        for name, value in (("POSE_BACKEND_ERROR", message),
                            ("POSE_BACKEND", "yolo26")):
            patcher = patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class ConfigModuleTest(unittest.TestCase):
    def setUp(self):
        snapshot = dict(config.__dict__)

        def restore():
            config.__dict__.clear()
            config.__dict__.update(snapshot)

        self.addCleanup(restore)

    def _load(self, **values):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("SKIALYZE_", "SKISENSE_"))}
        env.update(values)
        with patch.dict(os.environ, env, clear=True), \
                patch("dotenv.load_dotenv", return_value=False):
            importlib.reload(config)
        return config

    def test_invalid_value_records_error_and_keeps_default(self):
        cfg = self._load(SKIALYZE_POSE_BACKEND="sam3")
        self.assertEqual(cfg.POSE_BACKEND, "yolo26")
        self.assertEqual(cfg.POSE_BACKEND_ERROR, PROBLEM)
        self.assertIn(WARNING, cfg.CONFIG_WARNINGS)

    def test_unset_blank_and_valid_values_have_no_error(self):
        for values in ({}, {"SKIALYZE_POSE_BACKEND": "  "},
                       {"SKIALYZE_POSE_BACKEND": "SAM3D"}):
            with self.subTest(values=values):
                self.assertIsNone(self._load(**values).POSE_BACKEND_ERROR)

    def test_other_invalid_settings_do_not_set_the_backend_error(self):
        cfg = self._load(SKIALYZE_DEVICE="gpu")
        self.assertTrue(cfg.CONFIG_WARNINGS)
        self.assertIsNone(cfg.POSE_BACKEND_ERROR)


class ResolutionTest(_ConfigIsolated):
    def test_invalid_env_without_explicit_backend_raises(self):
        self._set_env_error(PROBLEM)
        for explicit in (None, "", "  "):
            with self.subTest(explicit=explicit):
                with self.assertRaises(ConfigurationError) as ctx:
                    resolve_backend_name(explicit)
                self.assertEqual(str(ctx.exception), f"{PROBLEM}; {HINT}")
        with self.assertRaises(ConfigurationError):
            get_backend(backend=None)

    def test_explicit_backend_bypasses_the_invalid_env_value(self):
        self._set_env_error(PROBLEM)
        self.assertEqual(resolve_backend_name(" SAM3D "), "sam3d")
        with self.assertRaises(ValueError):
            resolve_backend_name("sam3")

    def test_valid_or_unset_env_is_unaffected(self):
        self._set_env_error(None)
        self.assertEqual(resolve_backend_name(None), "yolo26")
        self.assertEqual(resolve_backend_name("yolo11"), "yolo11")

    def test_configuration_error_is_a_reported_exit_1_failure(self):
        self.assertTrue(issubclass(ConfigurationError, SkiAlyzeError))
        self.assertEqual(ConfigurationError.exit_code, 1)


class PipelineTest(_ConfigIsolated):
    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")
        self.harness.write_image("skier.png")
        self._set_env_error(PROBLEM)

    def _assert_rejected_early(self, module, run):
        get_backend_mock = MagicMock(return_value=FakeBackend())
        with patch.object(module, "get_backend", get_backend_mock), \
                patch.object(module, "log_message",
                             side_effect=self.harness.logs.append), \
                patch.object(module, "INPUT_DIR", str(self.harness.input_dir)), \
                patch.object(module, "OUTPUT_DIR", str(self.harness.output_dir)), \
                patch.object(module, "CONFIG_WARNINGS", [WARNING]), \
                patch.object(module.cv2, "VideoCapture") as capture, \
                patch.object(module.cv2, "imread") as imread:
            with self.assertRaises(ConfigurationError):
                run()
        get_backend_mock.assert_not_called()
        capture.assert_not_called()
        imread.assert_not_called()
        self.assertEqual(self.harness.run_dirs(), [])
        self.assertEqual(
            self.harness.logs, [f"Warning: {WARNING}", ERROR_LINE],
        )

    def test_video_fails_before_input_validation_or_model_loading(self):
        self._assert_rejected_early(
            video_module, lambda: video_module.process_video(video_file="clip.mp4"))

    def test_video_fails_even_when_the_input_is_missing(self):
        self._assert_rejected_early(
            video_module, lambda: video_module.process_video(video_file="nope.mp4"))

    def test_image_fails_before_input_validation_or_model_loading(self):
        self._assert_rejected_early(
            image_module, lambda: image_module.process_image(image_file="skier.png"))

    def test_explicit_backend_bypasses_the_error_in_both_pipelines(self):
        backend = FakeBackend()
        with self.harness.image(backend):
            image_module.process_image(image_file="skier.png",
                                       pose_backend_name="yolo11")
        self.assertTrue(backend.closed)
        self.assertTrue(self.harness.run_dirs())
        self.assertNotIn(ERROR_LINE, self.harness.logs)

        video_backend = FakeBackend()
        with self.harness.video(video_backend, frame_count=1):
            video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                       pose_backend_name="yolo11")
        self.assertTrue(video_backend.closed)
        self.assertNotIn(ERROR_LINE, self.harness.logs)


class CliExitCodeTest(_ConfigIsolated):
    def _run_cli(self, *argv):
        with patch.object(sys, "argv", ["run.py", *argv]):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        return ctx.exception.code

    def test_run_py_exits_1_for_an_invalid_env_backend(self):
        self._set_env_error(PROBLEM)
        for argv in (("clip.mp4",), ("skier.jpg", "--image")):
            with self.subTest(argv=argv):
                harness = PipelineHarness()
                self.addCleanup(harness.cleanup)
                module = image_module if "--image" in argv else video_module
                guard = MagicMock()
                with patch.object(module, "get_backend", guard), \
                        patch.object(module, "INPUT_DIR", str(harness.input_dir)), \
                        patch.object(module, "OUTPUT_DIR", str(harness.output_dir)), \
                        patch.object(module, "log_message",
                                     side_effect=harness.logs.append):
                    self.assertEqual(self._run_cli(*argv), 1)
                guard.assert_not_called()
                self.assertIn(ERROR_LINE, harness.logs)
                self.assertEqual(harness.run_dirs(), [])
