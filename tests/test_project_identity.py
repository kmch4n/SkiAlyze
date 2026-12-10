"""Protect the SkiAlyze package and configuration migration.

Contracts: ID-01
"""
import importlib
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class IdentityTest(unittest.TestCase):
    def test_new_package_import_is_lightweight(self):
        code = (
            "import sys, src.skialyze as app\n"
            "print(app.__name__, 'torch' in sys.modules, "
            "'src.skialyze.main' in sys.modules)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True,
            text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "src.skialyze False False")

    def test_new_and_old_setting_precedence(self):
        config = importlib.import_module("src.skialyze.config")
        old_state = dict(config.__dict__)
        self.addCleanup(lambda: (config.__dict__.clear(), config.__dict__.update(old_state)))
        clean = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("SKIALYZE_", "SKISENSE_"))
        }
        cases = (
            ({"SKIALYZE_DEVICE": "cpu"}, "cpu", []),
            ({"SKISENSE_DEVICE": "cpu"}, "cpu", ["SKISENSE_DEVICE"]),
            ({"SKIALYZE_DEVICE": "mps", "SKISENSE_DEVICE": "cpu"}, "mps", []),
            ({"SKIALYZE_DEVICE": " ", "SKISENSE_DEVICE": "cpu"},
             "cpu", ["SKISENSE_DEVICE"]),
            ({"SKIALYZE_DEVICE": "gpu", "SKISENSE_DEVICE": "cpu"},
             "auto", ["SKIALYZE_DEVICE"]),
        )
        for values, expected, warning_keys in cases:
            with self.subTest(values=values), \
                    patch.dict(os.environ, {**clean, **values}, clear=True), \
                    patch("dotenv.load_dotenv", return_value=False):
                importlib.reload(config)
                self.assertEqual(config.DEVICE_PREFERENCE, expected)
                self.assertEqual(
                    [line.split()[0].split("=", 1)[0]
                     for line in config.CONFIG_WARNINGS],
                    warning_keys,
                )

    def test_old_backend_value_and_invalid_new_value(self):
        config = importlib.import_module("src.skialyze.config")
        backends = importlib.import_module("src.skialyze.backends")
        old_state = dict(config.__dict__)
        self.addCleanup(lambda: (config.__dict__.clear(), config.__dict__.update(old_state)))
        clean = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("SKIALYZE_", "SKISENSE_"))
        }
        cases = (
            ({"SKISENSE_POSE_BACKEND": "SAM3D"}, "sam3d", None),
            ({"SKISENSE_POSE_BACKEND": "sam3"}, "yolo26", "SKISENSE_POSE_BACKEND"),
            ({"SKIALYZE_POSE_BACKEND": "sam3", "SKISENSE_POSE_BACKEND": "sam3d"},
             "yolo26", "SKIALYZE_POSE_BACKEND"),
        )
        for values, expected, error_key in cases:
            with self.subTest(values=values), \
                    patch.dict(os.environ, {**clean, **values}, clear=True), \
                    patch("dotenv.load_dotenv", return_value=False):
                importlib.reload(config)
                self.assertEqual(config.POSE_BACKEND, expected)
                if error_key:
                    self.assertTrue(config.POSE_BACKEND_ERROR.startswith(error_key + "="))
                    self.assertIn("fix " + error_key, backends.env_backend_error())
                    self.assertIsNone(backends.env_backend_error("yolo26"))
                else:
                    self.assertIsNone(config.POSE_BACKEND_ERROR)
                    self.assertIsNone(backends.env_backend_error())

    def test_old_numeric_and_boolean_keys_use_existing_parsers(self):
        config = importlib.import_module("src.skialyze.config")
        warnings = []
        with patch.object(config, "CONFIG_WARNINGS", warnings), \
                patch.dict(os.environ, {
                    "SKISENSE_ZOOM_ENABLED": "off",
                    "SKISENSE_ZOOM_MAX_SCALE": "8",
                }, clear=True):
            self.assertFalse(config._get_bool("SKIALYZE_ZOOM_ENABLED", True))
            self.assertEqual(config._get_float("SKIALYZE_ZOOM_MAX_SCALE", 5.0), 8.0)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(all("is deprecated" in warning for warning in warnings))

    def test_dotenv_and_process_values_resolve_after_loading(self):
        config = importlib.import_module("src.skialyze.config")
        old_state = dict(config.__dict__)
        self.addCleanup(lambda: (config.__dict__.clear(), config.__dict__.update(old_state)))
        clean = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("SKIALYZE_", "SKISENSE_"))
        }

        def load_example_env(*args, **kwargs):
            os.environ.setdefault("SKIALYZE_DEVICE", "mps")
            return True

        with patch.dict(os.environ, {**clean, "SKISENSE_DEVICE": "cpu"},
                        clear=True), patch("dotenv.load_dotenv",
                                           side_effect=load_example_env):
            importlib.reload(config)
            self.assertEqual(config.DEVICE_PREFERENCE, "mps")
            self.assertEqual(config.CONFIG_WARNINGS, [])

        with patch.dict(os.environ, {**clean, "SKIALYZE_DEVICE": "cuda"},
                        clear=True), patch("dotenv.load_dotenv",
                                           side_effect=load_example_env):
            importlib.reload(config)
            self.assertEqual(config.DEVICE_PREFERENCE, "cuda")
            self.assertEqual(config.CONFIG_WARNINGS, [])


if __name__ == "__main__":
    unittest.main()
