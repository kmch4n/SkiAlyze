"""Environment value parsing, warnings and run-start diagnostics (#26).

Specification: docs/spec/cli-and-configuration.md §3.1.

Contracts: CFG-01
"""
import contextlib
import importlib
import io
import os
import unittest
from typing import Dict
from unittest.mock import patch

from tests.fakes import FakeBackend, PipelineHarness, image_module, video_module

config = importlib.import_module("src.skialyze.config")
comparison_module = importlib.import_module("src.skialyze.pose_comparison")

KEY = "SKIALYZE_TEST_VALUE"
WARNING = "SKIALYZE_DEVICE='gpu' is not one of auto, mps, cuda, cpu; using default auto"


def _environ(values: Dict[str, str]) -> Dict[str, str]:
    """Return the process environment without any ``SKIALYZE_`` key, plus ``values``."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SKIALYZE_", "SKISENSE_"))}
    env.update(values)
    return env


class ParserTest(unittest.TestCase):
    """Each helper in isolation, with a private warning list."""

    def setUp(self):
        self.warnings = []
        patcher = patch.object(config, "CONFIG_WARNINGS", self.warnings)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _with(self, raw, parse):
        env = _environ({} if raw is None else {KEY: raw})
        with patch.dict(os.environ, env, clear=True):
            return parse()

    def _assert_warned(self, *fragments):
        self.assertEqual(len(self.warnings), 1, self.warnings)
        for fragment in (KEY,) + fragments:
            self.assertIn(fragment, self.warnings[0])

    def test_bool_accepts_documented_spellings_in_any_case(self):
        for raw in ("true", "TRUE", " Yes ", "1", "on"):
            self.assertIs(self._with(raw, lambda: config._get_bool(KEY, False)), True, raw)
        for raw in ("false", "False", " NO ", "0", "off"):
            self.assertIs(self._with(raw, lambda: config._get_bool(KEY, True)), False, raw)
        self.assertEqual(self.warnings, [])

    def test_bool_invalid_value_keeps_the_default_and_warns(self):
        self.assertIs(self._with("ture", lambda: config._get_bool(KEY, True)), True)
        self._assert_warned("'ture'", "default true")
        self.warnings.clear()
        self.assertIs(self._with("2", lambda: config._get_bool(KEY, False)), False)
        self._assert_warned("'2'", "default false")

    def test_unset_and_empty_values_use_the_default_silently(self):
        parsers = (
            lambda: config._get_bool(KEY, True),
            lambda: config._get_int(KEY, 7, min_val=1),
            lambda: config._get_float(KEY, 0.5, min_val=0.0, max_val=1.0),
            lambda: config._get_str(KEY, "auto", valid_options=["auto", "cpu"]),
            lambda: config._get_str(KEY, "model.pt"),
        )
        expected = (True, 7, 0.5, "auto", "model.pt")
        for raw in (None, "", "   "):
            for parse, default in zip(parsers, expected):
                self.assertEqual(self._with(raw, parse), default, repr(raw))
        self.assertEqual(self.warnings, [])

    def test_int_valid_and_boundary_values(self):
        self.assertEqual(self._with(" 12 ", lambda: config._get_int(KEY, 30, min_val=1)), 12)
        self.assertEqual(self._with("1", lambda: config._get_int(KEY, 30, min_val=1)), 1)
        self.assertEqual(self._with("0", lambda: config._get_int(KEY, 5, min_val=0)), 0)
        self.assertEqual(self.warnings, [])

    def test_int_unparsable_or_out_of_range_uses_the_default_and_warns(self):
        for raw in ("abc", "5.5", "0", "-3"):
            self.warnings.clear()
            self.assertEqual(self._with(raw, lambda: config._get_int(KEY, 30, min_val=1)), 30)
            self._assert_warned(repr(raw), ">= 1", "default 30")

    def test_int_upper_bound(self):
        self.assertEqual(self._with("10", lambda: config._get_int(KEY, 3, min_val=0, max_val=10)), 10)
        self.assertEqual(self._with("11", lambda: config._get_int(KEY, 3, min_val=0, max_val=10)), 3)
        self._assert_warned("'11'", "[0, 10]", "default 3")

    def test_float_valid_and_boundary_values(self):
        parse = lambda: config._get_float(KEY, 0.3, min_val=0.0, max_val=1.0)  # noqa: E731
        self.assertEqual(self._with("0.0", parse), 0.0)
        self.assertEqual(self._with("1.0", parse), 1.0)
        self.assertEqual(self._with(" 5e-1 ", parse), 0.5)
        self.assertEqual(self.warnings, [])

    def test_float_unparsable_non_finite_or_out_of_range_uses_the_default_and_warns(self):
        parse = lambda: config._get_float(KEY, 0.3, min_val=0.0, max_val=1.0)  # noqa: E731
        for raw in ("high", "nan", "NaN", "inf", "-inf", "1.01", "-0.1"):
            self.warnings.clear()
            self.assertEqual(self._with(raw, parse), 0.3, raw)
            self._assert_warned(repr(raw), "[0.0, 1.0]", "default 0.3")

    def test_enum_is_trimmed_and_case_insensitive(self):
        options = ["auto", "mps", "cuda", "cpu"]
        for raw, expected in (("CUDA", "cuda"), (" Cpu ", "cpu"), ("auto", "auto")):
            value = self._with(raw, lambda: config._get_str(KEY, "auto", valid_options=options))
            self.assertEqual(value, expected)
        self.assertEqual(self.warnings, [])

    def test_enum_unknown_value_uses_the_default_and_warns(self):
        options = ["yolo26", "sam3d", "yolo11"]
        value = self._with("sam3", lambda: config._get_str(KEY, "yolo26", valid_options=options))
        self.assertEqual(value, "yolo26")
        self._assert_warned("'sam3'", "yolo26, sam3d, yolo11", "default yolo26")

    def test_free_form_string_is_not_validated(self):
        value = self._with("Custom-Pose.pt", lambda: config._get_str(KEY, "yolo26x-pose.pt"))
        self.assertEqual(value, "Custom-Pose.pt")
        self.assertEqual(self.warnings, [])


class ModuleSettingsTest(unittest.TestCase):
    """Reload ``config`` under a controlled environment and a stubbed ``.env``."""

    def setUp(self):
        snapshot = dict(config.__dict__)

        def restore():
            config.__dict__.clear()
            config.__dict__.update(snapshot)

        self.addCleanup(restore)

    def _load(self, **values: str):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, _environ(values), clear=True), \
                patch("dotenv.load_dotenv", return_value=False) as load_dotenv, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            importlib.reload(config)
        # A developer's real .env is never read, and import stays silent.
        load_dotenv.assert_called_once()
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        return config

    def test_unset_environment_yields_documented_defaults_without_warnings(self):
        cfg = self._load()
        self.assertEqual(cfg.CONFIG_WARNINGS, [])
        self.assertEqual(
            (cfg.DEBUG, cfg.SHOW_GUI, cfg.DEVICE_PREFERENCE, cfg.TARGET_SELECTION_MODE,
             cfg.POSE_BACKEND, cfg.ZOOM_ENABLED, cfg.DEEPSORT_MAX_AGE,
             cfg.YOLO_CONFIDENCE, cfg.SAM3D_HF_REPO, cfg.YOLO_POSE_MODEL),
            (False, False, "auto", "longest", "yolo26", True, 30, 0.3,
             "facebook/sam-3d-body-dinov3", "yolo11x-pose.pt"),
        )

    def test_mis_cased_enum_values_are_honored(self):
        cfg = self._load(
            SKIALYZE_DEVICE="CUDA",
            SKIALYZE_TARGET_SELECTION_MODE=" Largest ",
            SKIALYZE_POSE_BACKEND="SAM3D",
            SKIALYZE_SAM3D_HF_REPO="facebook/SAM-3D-Body-vith",
        )
        self.assertEqual(cfg.DEVICE_PREFERENCE, "cuda")
        self.assertEqual(cfg.TARGET_SELECTION_MODE, "largest")
        self.assertEqual(cfg.POSE_BACKEND, "sam3d")
        self.assertEqual(cfg.SAM3D_HF_REPO, "facebook/sam-3d-body-vith")
        self.assertEqual(cfg.CONFIG_WARNINGS, [])

    def test_invalid_values_use_defaults_and_warn_in_parse_order(self):
        cfg = self._load(
            SKIALYZE_ZOOM_ENABLED="ture",
            SKIALYZE_POSE_BACKEND="sam3",
            SKIALYZE_DEVICE="gpu",
            SKIALYZE_DEEPSORT_MAX_AGE="0",
            SKIALYZE_YOLO_CONFIDENCE="nan",
            SKIALYZE_ROI_PADDING="2",
            SKIALYZE_TARGET_COAST_FRAMES="-1",
            SKIALYZE_LONGEST_MIN_HEIGHT_RATIO="inf",
        )
        self.assertIs(cfg.ZOOM_ENABLED, True)
        self.assertEqual(cfg.POSE_BACKEND, "yolo26")
        self.assertEqual(cfg.DEVICE_PREFERENCE, "auto")
        self.assertEqual(cfg.DEEPSORT_MAX_AGE, 30)
        self.assertEqual(cfg.YOLO_CONFIDENCE, 0.3)
        self.assertEqual(cfg.ROI_PADDING_RATIO, 0.3)
        self.assertEqual(cfg.TARGET_COAST_FRAMES, 5)
        self.assertEqual(cfg.LONGEST_MIN_HEIGHT_RATIO, 0.05)
        keys = [warning.split("=", 1)[0] for warning in cfg.CONFIG_WARNINGS]
        self.assertEqual(keys, [
            "SKIALYZE_DEVICE",
            "SKIALYZE_YOLO_CONFIDENCE",
            "SKIALYZE_DEEPSORT_MAX_AGE",
            "SKIALYZE_TARGET_COAST_FRAMES",
            "SKIALYZE_LONGEST_MIN_HEIGHT_RATIO",
            "SKIALYZE_ROI_PADDING",
            "SKIALYZE_POSE_BACKEND",
            "SKIALYZE_ZOOM_ENABLED",
        ])
        # It stays a warning here; using it is an error (tests/test_backend_config_error.py).
        self.assertEqual(cfg.POSE_BACKEND, "yolo26")
        self.assertIsNotNone(cfg.POSE_BACKEND_ERROR)

    def test_empty_values_are_treated_as_unset(self):
        cfg = self._load(SKIALYZE_DEBUG="", SKIALYZE_ZOOM_ENABLED="  ",
                         SKIALYZE_DEVICE="", SKIALYZE_YOLO_POSE_MODEL="")
        self.assertIs(cfg.DEBUG, False)
        self.assertIs(cfg.ZOOM_ENABLED, True)
        self.assertEqual(cfg.DEVICE_PREFERENCE, "auto")
        self.assertEqual(cfg.YOLO_POSE_MODEL, "yolo11x-pose.pt")
        self.assertEqual(cfg.CONFIG_WARNINGS, [])

    def test_explicit_false_spellings_disable_booleans(self):
        cfg = self._load(SKIALYZE_ZOOM_ENABLED="OFF", SKIALYZE_DEBUG="no")
        self.assertIs(cfg.ZOOM_ENABLED, False)
        self.assertIs(cfg.DEBUG, False)
        self.assertEqual(cfg.CONFIG_WARNINGS, [])


class RunStartDiagnosticsTest(unittest.TestCase):
    """Warnings and effective settings are logged once at each run start."""

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def _assert_warning_first(self):
        logs = self.harness.logs
        self.assertEqual(logs.count(f"Warning: {WARNING}"), 1, logs)
        self.assertEqual(logs[0], f"Warning: {WARNING}")

    def test_video_run_logs_warnings_and_effective_settings(self):
        self.harness.write_stub_video("clip.mp4")
        with self.harness.video(FakeBackend(), CONFIG_WARNINGS=[WARNING],
                                DEVICE_PREFERENCE="auto"):
            video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                       target_mode="largest")
        self._assert_warning_first()
        logs = self.harness.logs
        self.assertIn("  - Device preference: auto", logs)
        self.assertIn("  - Zoom: disabled", logs)
        self.assertIn("  - Target selection: largest", logs)

    def test_video_warnings_precede_input_validation(self):
        with self.harness.video(FakeBackend(), CONFIG_WARNINGS=[WARNING]):
            with self.assertRaises(video_module.InputError):
                video_module.process_video(video_file="missing.mp4")
        self._assert_warning_first()

    def test_image_run_logs_warnings_and_device_preference(self):
        self.harness.write_image("skier.png")
        with self.harness.image(FakeBackend(), CONFIG_WARNINGS=[WARNING],
                                DEVICE_PREFERENCE="cpu"):
            image_module.process_image(image_file="skier.png")
        self._assert_warning_first()
        self.assertIn("  - Device preference: cpu", self.harness.logs)

    def test_no_warning_lines_without_config_warnings(self):
        with self.harness.image(FakeBackend(), CONFIG_WARNINGS=[]):
            with self.assertRaises(image_module.InputError):
                image_module.process_image(image_file="missing.png")
        self.assertFalse(any(line.startswith("Warning:") for line in self.harness.logs))

    def test_comparison_prints_warnings_before_validation(self):
        out = io.StringIO()
        with patch.object(comparison_module, "CONFIG_WARNINGS", [WARNING]), \
                contextlib.redirect_stdout(out):
            with self.assertRaises(ValueError):
                comparison_module.compare("clip.mp4", [])
        self.assertEqual(out.getvalue().splitlines(), [f"Warning: {WARNING}"])


if __name__ == "__main__":
    unittest.main()
