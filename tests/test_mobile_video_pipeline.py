"""CLI and video orchestration for portrait-default and centered output.

Contracts: MOB-01, MOB-02, MOB-03, PNL-01, EDGE-04, SNS-01
"""
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import src.skialyze as package

from src.skialyze import portrait_panel
from src.skialyze.lean_history import LeanHistory
from src.skialyze.video_render import VideoRenderOptions, VideoRenderer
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

    def test_python_api_omitted_format_writes_portrait_video(self):
        with self.harness.video(FakeBackend(), frame_count=2, fps=10.0):
            video_module.process_video(video_file="clip.mp4", target_mode="largest")
        run_dir, = self.harness.run_dirs()
        result = run_dir / "video_pose_portrait.mp4"
        self.assertTrue(result.is_file())
        cap = cv2.VideoCapture(str(result))
        try:
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 720)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 1280)
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 10.0, places=1)
        finally:
            cap.release()
        self.assertFalse((run_dir / "best_shot.jpg").exists())

    def test_portrait_writer_failure_does_not_fall_back_to_source_size(self):
        writer = MagicMock()
        writer.isOpened.return_value = False
        backend = FakeBackend()
        with self.harness.video(backend, frame_count=2):
            with patch.object(video_module.cv2, "VideoWriter", return_value=writer) as create:
                with self.assertRaises(video_module.VideoOutputError):
                    video_module.process_video(
                        video_file="clip.mp4", target_mode="largest",
                        video_format="portrait", center_person=True,
                    )
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.args[-1], (720, 1280))
        self.assertIn("video_pose_portrait.mp4", create.call_args.args[0])
        self.assertEqual(backend.estimate_calls, [])
        self.assertTrue(backend.closed)
        self.assertEqual(self.harness.run_dirs(), [])

    def test_center_flag_alone_keeps_source_dimensions_and_filename(self):
        with self.harness.video(FakeBackend(), frame_count=2, width=96, height=64):
            video_module.process_video(
                video_file="clip.mp4", target_mode="largest", center_person=True,
                video_format="source",
            )
        run_dir, = self.harness.run_dirs()
        cap = cv2.VideoCapture(str(run_dir / "video_pose.mp4"))
        try:
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 96)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 64)
        finally:
            cap.release()
        self.assertFalse((run_dir / "video_pose_portrait.mp4").exists())

    def test_portrait_fast_path_uses_distinct_filename(self):
        backend = FakeBackend()
        with self.harness.video(backend, frame_count=2):
            video_module.process_video(
                video_file="clip.mp4", target_mode="largest", fast_mode=True,
                video_format="portrait",
            )
        run_dir, = self.harness.run_dirs()
        self.assertTrue((run_dir / "video_pose_fast_portrait.mp4").is_file())
        self.assertEqual(backend.full_frame_calls, 2)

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

    def test_cli_omitted_format_defaults_to_portrait_and_source_is_explicit(self):
        for options, expected in (([], "portrait"), (["--video-format", "source"], "source")):
            with self.subTest(options=options), patch.object(package, "process_video") as process:
                with patch.object(sys, "argv", ["run.py", "clip.mp4", *options]):
                    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
                self.assertEqual(process.call_args.kwargs["video_format"], expected)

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
                renderer.lean_history = LeanHistory(30.0)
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
                panel.assert_called_once_with(output, analysis, portrait=True,
                                              history=renderer.lean_history)
                self.assertTrue(np.any(output[640, 360 - 30:360 + 30]))

    def test_selected_box_without_pose_still_frames_but_has_no_analysis(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        renderer = VideoRenderer(
            VideoRenderOptions("portrait", True, False, 0.35, 5.0), 200, 100,
        )
        renderer.lean_history = LeanHistory(30.0)
        with patch.object(video_module, "draw_info_panel") as panel:
            output, analysis = video_module.process_normal_frame(
                frame, [], None, 200, 100, (0, 30, 20, 40),
                video_renderer=renderer,
            )
        self.assertIsNone(analysis)
        # The history still advances on frames without an analysis (EDGE-04).
        panel.assert_called_once_with(output, None, portrait=True, history=renderer.lean_history)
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
        left, right = portrait_panel.LEFT_COLUMN, portrait_panel.RIGHT_COLUMN
        self.assertTrue(np.any(frame[100:600, left[0]:left[1]] != 100))
        self.assertTrue(np.any(frame[100:600, right[0]:right[1]] != 100))
        self.assertTrue(np.all(frame[:, left[1]:right[0]] == 100))  # two side columns (PNL-01)
        np.testing.assert_array_equal(frame[640, 360], [100, 100, 100])

    def test_landmark_and_bbox_use_the_same_output_transform(self):
        bbox = (0, 30, 20, 40)
        entry, _analysis = coco_pose(bbox, {"score": 80})
        transform = VideoRenderer(
            VideoRenderOptions("portrait", True, False, 0.35, 5.0), 200, 100,
        ).next_transform(bbox, None)
        output = np.zeros((1280, 720, 3), dtype=np.uint8)
        video_module.draw_target_overlay_with_transform(
            output, bbox, entry, transform, 200, 100,
        )
        bx, by = transform.map_point(0, 30)
        self.assertEqual(tuple(output[round(by), round(bx)]), (255, 0, 0))
        sx = bbox[0] + entry["landmarks"][0].x * bbox[2]
        sy = bbox[1] + entry["landmarks"][0].y * bbox[3]
        lx, ly = transform.map_point(sx, sy)
        self.assertEqual(tuple(output[int(ly), int(lx)]), (0, 0, 255))

    def test_nonfinite_landmark_is_skipped_without_breaking_render(self):
        bbox = (20, 30, 40, 50)
        entry, _analysis = coco_pose(bbox, {"score": 80})
        entry["landmarks"][0].x = float("nan")
        transform = VideoRenderer(
            VideoRenderOptions("portrait", True, False, 0.35, 5.0), 200, 100,
        ).next_transform(bbox, None)
        output = np.zeros((1280, 720, 3), dtype=np.uint8)
        video_module.draw_target_overlay_with_transform(
            output, bbox, entry, transform, 200, 100,
        )
        self.assertTrue(np.any(output), "valid target box must still render")


if __name__ == "__main__":
    unittest.main()
