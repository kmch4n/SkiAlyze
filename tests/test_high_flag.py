"""Deprecated --high / high_precision: accepted, warned, no effect (#4).

Specification: docs/spec/cli-and-configuration.md §1.1.

Contracts: CLI-02
"""
import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import src.skisense as package
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    with patch.object(sys, "argv", ["run.py", *args]):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")


class HighFlagCliTest(unittest.TestCase):

    def test_help_labels_high_as_deprecated_without_effect(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as ctx:
            _run_cli("--help")
        self.assertEqual(ctx.exception.code, 0)
        help_text = " ".join(out.getvalue().split()).lower()
        self.assertIn("deprecated", help_text)
        self.assertIn("no effect", help_text)
        self.assertNotIn("frame interpolation", help_text)

    def test_high_is_still_accepted_and_forwarded(self):
        with patch.object(package, "process_video") as process:
            _run_cli("clip.mp4", "--high")
        self.assertIs(process.call_args.kwargs["high_precision"], True)

    def test_argument_rules_are_unchanged(self):
        for args in (["--high", "--fast"], ["--image", "--high"]):
            with self.subTest(args=args):
                with contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as ctx:
                    _run_cli(*args)
                self.assertEqual(ctx.exception.code, 2)


class HighPrecisionPipelineTest(unittest.TestCase):

    def _run(self, high_precision):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = FakeBackend(estimate_full_frame=lambda _frame: [coco_pose(
            (10, 5, 20, 30), {"angles": {}, "evaluations": {}, "score": 70})])
        panels = []
        with harness.video(
            backend, frame_count=3,
            draw_info_panel=lambda _frame, analysis, **_kw: panels.append(analysis),
        ):
            video_module.process_video(
                video_file="clip.mp4", fast_mode=True, target_mode="largest",
                high_precision=high_precision,
            )
        return harness.logs, panels, harness.run_dirs()

    def test_high_precision_logs_one_deprecation_warning(self):
        logs, _, _ = self._run(True)
        warnings = [line for line in logs if "high_precision" in line]
        self.assertEqual(len(warnings), 1, logs)
        self.assertTrue(warnings[0].startswith("Warning:"))
        self.assertIn("deprecated", warnings[0])
        self.assertIn("no effect", warnings[0])
        self.assertFalse(any("高精度" in line for line in logs))

    def test_default_run_has_no_deprecation_warning(self):
        logs, _, _ = self._run(False)
        self.assertFalse(any("high_precision" in line for line in logs), logs)

    def test_high_precision_does_not_change_the_run(self):
        _, panels_high, dirs_high = self._run(True)
        _, panels_default, dirs_default = self._run(False)
        self.assertEqual(panels_high, panels_default)
        self.assertEqual(len(panels_high), 3)
        names = lambda dirs: sorted(p.name for p in dirs[0].iterdir())
        self.assertEqual(names(dirs_high), names(dirs_default))


if __name__ == "__main__":
    unittest.main()
