"""Per-run zoom amount and overlay visibility options.

Specifications: docs/spec/cli-and-configuration.md §1.2,
docs/spec/zoom-and-rendering.md §10.

Contracts: CLI-03, OVL-01
"""
import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import src.skialyze as package
from tests.fakes import FakeBackend, FakeTrack, FakeTracker, PipelineHarness, coco_pose, video_module

ROOT = Path(__file__).resolve().parents[1]
W, H = 64, 48
BOX = (20, 6, 16, 30)
BLUE, GREEN, RED = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def _run_cli(*args):
    with patch.object(sys, "argv", ["run.py", *args]):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")


def has_colour(image: np.ndarray, bgr) -> bool:
    return bool(np.all(image == np.array(bgr, np.uint8), axis=2).any())


class CliTest(unittest.TestCase):

    def assert_cli_error(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            _run_cli(*args)
        self.assertEqual(ctx.exception.code, 2, err.getvalue())

    def test_zoom_values_are_validated(self):
        for value in ("0.04", "0.96", "nan", "inf", "abc"):
            with self.subTest(ratio=value):
                self.assert_cli_error("clip.mp4", "--zoom-ratio", value)
        for value in ("0.99", "20.5", "nan", "x"):
            with self.subTest(scale=value):
                self.assert_cli_error("clip.mp4", "--zoom-max-scale", value)

    def test_video_only_options_are_rejected_with_image(self):
        for args in (("--zoom-ratio", "0.2"), ("--zoom-max-scale", "3"), ("--no-box",),
                     ("--no-skeleton",), ("--no-info-panel",)):
            with self.subTest(args=args):
                self.assert_cli_error("skier.jpg", "--image", *args)

    def test_options_are_forwarded(self):
        with patch.object(package, "process_video") as process:
            _run_cli("clip.mp4", "--zoom-ratio", "0.2", "--zoom-max-scale", "8",
                     "--no-box", "--no-info-panel")
        kwargs = process.call_args.kwargs
        self.assertEqual(kwargs["zoom_ratio"], 0.2)
        self.assertEqual(kwargs["zoom_max_scale"], 8.0)
        overlay = kwargs["overlay"]
        self.assertFalse(overlay.box)
        self.assertTrue(overlay.skeleton)
        self.assertFalse(overlay.info_panel)

    def test_defaults_keep_env_zoom_and_every_overlay(self):
        with patch.object(package, "process_video") as process:
            _run_cli("clip.mp4")
        kwargs = process.call_args.kwargs
        self.assertIsNone(kwargs["zoom_ratio"])
        self.assertIsNone(kwargs["zoom_max_scale"])
        self.assertEqual(kwargs["overlay"], video_module.DEFAULT_OVERLAY)


class OverlayDrawingTest(unittest.TestCase):

    def draw(self, overlay):
        # Large enough that joints (red) do not cover the bones (green).
        width, height, box = 200, 320, (50, 10, 60, 300)
        frame = np.zeros((height, width, 3), np.uint8)
        entry, _analysis = coco_pose(box, {"score": 10})
        transform = video_module.FrameTransform((0, 0, width, height), width, height)
        video_module.draw_target_overlay_with_transform(
            frame, box, entry, transform, width, height, overlay)
        return frame

    def test_each_option_hides_only_its_overlay(self):
        options = video_module.OverlayOptions
        full = self.draw(options())
        self.assertTrue(has_colour(full, BLUE) and has_colour(full, GREEN))
        no_box = self.draw(options(box=False))
        self.assertFalse(has_colour(no_box, BLUE))
        self.assertTrue(has_colour(no_box, GREEN))
        no_skeleton = self.draw(options(skeleton=False))
        self.assertTrue(has_colour(no_skeleton, BLUE))
        self.assertFalse(has_colour(no_skeleton, GREEN) or has_colour(no_skeleton, RED))


class PipelineTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")

    def _run(self, **kwargs):
        scores = iter([10, 50, 30] * 4)
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(bbox, {"score": next(scores)}))
        panels = MagicMock()
        renderer_options = []
        real_renderer = video_module.VideoRenderer

        def renderer(options, *args):
            renderer_options.append(options)
            return real_renderer(options, *args)

        with self.harness.video(
            backend, frame_count=3, detections=[BOX], zoom=True, width=W, height=H,
            create_deepsort_tracker=lambda _d: FakeTracker([FakeTrack(1, BOX)]),
            draw_info_panel=panels, VideoRenderer=renderer,
        ):
            video_module.process_video(video_file="clip.mp4", target_mode="largest", **kwargs)
        return panels, renderer_options

    def test_zoom_overrides_reach_the_renderer_and_the_log(self):
        _panels, options = self._run(zoom_ratio=0.2, zoom_max_scale=8.0,
                                     video_format="portrait")
        self.assertEqual(options[0].target_area_ratio, 0.2)
        self.assertEqual(options[0].max_scale, 8.0)
        self.assertTrue(any("Zoom target ratio: 0.2, max scale: 8" in line
                            for line in self.harness.logs))

    def test_without_overrides_the_env_values_apply(self):
        _panels, options = self._run()
        self.assertEqual(options[0].target_area_ratio, video_module.ZOOM_TARGET_AREA_RATIO)
        self.assertEqual(options[0].max_scale, video_module.ZOOM_MAX_SCALE)

    def test_hidden_panel_keeps_analysis_and_best_shot(self):
        panels, _ = self._run()
        self.assertEqual(panels.call_count, 3)
        best = [line for line in self.harness.logs if "ベストショット" in line]
        self.harness.logs.clear()
        panels, _ = self._run(overlay=video_module.OverlayOptions(info_panel=False))
        panels.assert_not_called()
        self.assertEqual([line for line in self.harness.logs if "ベストショット" in line], best)


if __name__ == "__main__":
    unittest.main()
