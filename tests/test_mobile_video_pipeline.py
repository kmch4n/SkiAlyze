"""CLI and video orchestration for optional portrait and centered output.

Contracts: MOB-01, MOB-02, MOB-03
"""
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import src.skisense as package

from src.skisense.video_render import VideoRenderOptions, VideoRenderer
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module


ROOT = Path(__file__).resolve().parents[1]


class MobileVideoPipelineTest(unittest.TestCase):
    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")

    def test_portrait_normal_video_has_requested_size_fps_and_frame_count(self):
        backend = FakeBackend()
        with self.harness.video(backend, frame_count=3, fps=10.0):
            video_module.process_video(
                video_file="clip.mp4", target_mode="largest",
                video_format="portrait", center_person=True,
            )

        run_dir, = self.harness.run_dirs()
        result = run_dir / "video_pose_portrait.mp4"
        self.assertTrue(result.is_file())
        cap = cv2.VideoCapture(str(result))
        try:
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 720)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 1280)
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 10.0, places=1)
            count = 0
            while cap.read()[0]:
                count += 1
            self.assertEqual(count, 3)
        finally:
            cap.release()
        self.assertEqual(len(backend.estimate_calls), 0)
        self.assertFalse((run_dir / "video_pose.mp4").exists())

    def test_invalid_programmatic_format_fails_before_backend(self):
        backend = FakeBackend()
        with self.harness.video(backend, frame_count=1):
            with self.assertRaises(ValueError):
                video_module.process_video(
                    video_file="clip.mp4", video_format="square",
                )
        self.assertFalse(backend.closed)

    def test_image_rejects_explicit_video_options(self):
        for args in (["--image", "--video-format", "portrait"],
                     ["--image", "--center-person"]):
            with self.subTest(args=args):
                with patch.object(sys, "argv", ["run.py", *args]):
                    with self.assertRaises(SystemExit) as ctx:
                        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
                self.assertEqual(ctx.exception.code, 2)

    def test_cli_passes_video_options_to_pipeline(self):
        with patch.object(package, "process_video") as process:
            with patch.object(
                sys, "argv",
                ["run.py", "clip.mp4", "--video-format", "portrait", "--center-person"],
            ):
                runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        self.assertEqual(process.call_args.kwargs["video_format"], "portrait")
        self.assertIs(process.call_args.kwargs["center_person"], True)
        self.assertIs(process.call_args.kwargs["fast_mode"], False)

    def test_image_without_video_options_still_calls_image_pipeline(self):
        with patch.object(package, "process_image") as process:
            with patch.object(sys, "argv", ["run.py", "skier.jpg", "--image"]):
                runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        process.assert_called_once_with(
            image_file="skier.jpg", pose_backend_name=None,
        )

    def test_normal_and_fast_frames_use_selected_box_for_strict_center(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        bbox = (0, 30, 20, 40)
        entry, analysis = coco_pose(bbox, {"score": 80})
        options = VideoRenderOptions("portrait", True, False, 0.35, 5.0)
        for fast in (False, True):
            with self.subTest(fast=fast):
                renderer = VideoRenderer(options, 200, 100)
                with patch.object(video_module, "draw_info_panel") as panel:
                    if fast:
                        backend = FakeBackend(estimate_full_frame=lambda _frame: [(entry, analysis)])
                        output, result = video_module.process_fast_frame(
                            frame, backend, None, 200, 100, bbox,
                            video_renderer=renderer,
                        )
                    else:
                        output, result = video_module.process_normal_frame(
                            frame, [(entry, analysis)], None, 200, 100, bbox,
                            video_renderer=renderer,
                        )
                self.assertIs(result, analysis)
                self.assertEqual(output.shape, (1280, 720, 3))
                panel.assert_called_once_with(output, analysis, portrait=True)
                self.assertTrue(np.any(output[640, 360 - 30:360 + 30]))

    def test_selected_box_without_pose_still_frames_but_has_no_analysis(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        renderer = VideoRenderer(
            VideoRenderOptions("portrait", True, False, 0.35, 5.0), 200, 100,
        )
        with patch.object(video_module, "draw_info_panel") as panel:
            output, analysis = video_module.process_normal_frame(
                frame, [], None, 200, 100, (0, 30, 20, 40),
                video_renderer=renderer,
            )
        self.assertIsNone(analysis)
        panel.assert_called_once_with(output, None, portrait=True)
        self.assertTrue(np.any(output), "selected bbox must remain visible")

    def test_off_frame_selected_box_cannot_produce_analysis(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        bbox = (250, 30, 20, 40)
        entry, analysis = coco_pose(bbox, {"score": 80})
        options = VideoRenderOptions("portrait", True, False, 0.35, 5.0)
        for fast in (False, True):
            with self.subTest(fast=fast):
                renderer = VideoRenderer(options, 200, 100)
                with patch.object(video_module, "draw_info_panel"):
                    if fast:
                        backend = FakeBackend(estimate_full_frame=lambda _frame: [(entry, analysis)])
                        output, result = video_module.process_fast_frame(
                            frame, backend, None, 200, 100, bbox,
                            video_renderer=renderer,
                        )
                    else:
                        output, result = video_module.process_normal_frame(
                            frame, [(entry, analysis)], None, 200, 100, bbox,
                            video_renderer=renderer,
                        )
                self.assertIsNone(result)
                self.assertFalse(np.any(output))

    def test_portrait_panel_is_readable_without_covering_frame_center(self):
        frame = np.full((1280, 720, 3), 100, dtype=np.uint8)
        names = (
            "left_knee", "right_knee", "left_hip", "right_hip",
            "left_ankle", "right_ankle", "shoulder_tilt",
        )
        analysis = {
            "angles": {name: 120.0 for name in names},
            "evaluations": {
                name: {"status": "good", "label": "Good"} for name in names
            },
            "score": 80,
        }
        video_module.draw_info_panel(frame, analysis, portrait=True)
        self.assertTrue(np.any(frame[25:205, 24:690] != 100))
        np.testing.assert_array_equal(frame[640, 360], [100, 100, 100])


if __name__ == "__main__":
    unittest.main()
