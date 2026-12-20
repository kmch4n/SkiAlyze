"""Optional H.264/AAC SNS export after portrait analysis.

Contracts: SNS-03
"""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import src.skialyze as package
from src.skialyze import sns_export
from src.skialyze import errors
from tests.fakes import FakeBackend, PipelineHarness, video_module


ROOT = Path(__file__).resolve().parents[1]


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-count_frames",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return json.loads(result.stdout)["streams"]


class SnsExportOptionTest(unittest.TestCase):

    def test_cli_passes_flag_and_rejects_image_or_source(self):
        with patch.object(package, "process_video") as process:
            with patch.object(sys, "argv", ["run.py", "clip.mp4", "--sns-export"]):
                import runpy
                runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        self.assertIs(process.call_args.kwargs["sns_export"], True)
        for args in (["--image", "--sns-export"],
                     ["--video-format", "source", "--sns-export"]):
            with self.subTest(args=args), patch.object(sys, "argv", ["run.py", *args]):
                with self.assertRaises(SystemExit) as ctx:
                    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
                self.assertEqual(ctx.exception.code, 2)

    def test_api_rejects_source_before_backend_construction(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = FakeBackend()
        with harness.video(backend) as stack:
            construct = stack.enter_context(patch.object(video_module, "get_backend"))
            with self.assertRaises(ValueError):
                video_module.process_video(video_file="clip.mp4", video_format="source",
                                           sns_export=True)
        construct.assert_not_called()

    def test_missing_tools_fail_before_backend_construction(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        with harness.video(FakeBackend()) as stack:
            construct = stack.enter_context(patch.object(video_module, "get_backend"))
            stack.enter_context(patch("shutil.which", return_value=None))
            with self.assertRaises(errors.ConfigurationError):
                video_module.process_video(video_file="clip.mp4", sns_export=True)
        construct.assert_not_called()
        self.assertEqual(harness.run_dirs(), [])

    def test_unreadable_input_probe_fails_before_backend_construction(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        with harness.video(FakeBackend()) as stack:
            construct = stack.enter_context(patch.object(video_module, "get_backend"))
            with self.assertRaises(errors.InputError):
                video_module.process_video(video_file="clip.mp4", sns_export=True)
        construct.assert_not_called()
        self.assertEqual(harness.run_dirs(), [])


class SnsExportMediaTest(unittest.TestCase):

    def setUp(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.fail("SNS-03 fixture tests require ffmpeg and ffprobe on PATH")
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def _source(self, audio):
        path = self.harness.input_dir / "clip.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "lavfi", "-i", "color=c=gray:s=64x48:r=10:d=1"]
        if audio:
            command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1",
                        "-c:a", "aac"]
        command += ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-shortest", str(path)]
        subprocess.run(command, check=True, capture_output=True, timeout=30)

    def test_silent_and_audio_export_keep_raw_artifact_and_frame_count(self):
        for audio, fast, target in ((False, False, "largest"), (True, True, "longest")):
            with self.subTest(audio=audio, fast=fast):
                self._source(audio)
                with self.harness.video(FakeBackend(), frame_count=3, fps=10.0):
                    video_module.process_video(video_file="clip.mp4", fast_mode=fast,
                                               target_mode=target, sns_export=True)
                run = self.harness.run_dirs()[-1]
                stem = "video_pose_fast" if fast else "video_pose"
                raw = run / f"{stem}_portrait.mp4"
                exported = run / f"{stem}_sns.mp4"
                self.assertTrue(raw.is_file())
                self.assertTrue(exported.is_file())
                self.assertTrue((run / "video.mp4").is_file())
                video = next(s for s in _probe(exported) if s["codec_type"] == "video")
                self.assertEqual((video["codec_name"], video["pix_fmt"]), ("h264", "yuv420p"))
                self.assertEqual((video["width"], video["height"]), (720, 1280))
                self.assertEqual(int(video["nb_read_frames"]), 3)
                audio_streams = [s for s in _probe(exported) if s["codec_type"] == "audio"]
                self.assertEqual(len(audio_streams), int(audio))
                if audio:
                    self.assertEqual(audio_streams[0]["codec_name"], "aac")

    def test_publish_failure_keeps_raw_artifact_and_removes_temporary_export(self):
        self._source(audio=False)
        with self.harness.video(FakeBackend(), frame_count=3, fps=10.0), \
                patch("os.replace", side_effect=OSError("publish blocked")):
            with self.assertRaises(errors.VideoOutputError):
                video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                           sns_export=True)
        run = self.harness.run_dirs()[0]
        self.assertTrue((run / "video_pose_portrait.mp4").is_file())
        self.assertTrue((run / "video.mp4").is_file())
        self.assertFalse((run / "video_pose_sns.mp4").exists())
        self.assertFalse(any("sns" in p.name and p.suffix == ".mp4"
                             for p in run.iterdir()))

    def test_distinct_frames_keep_their_presentation_order(self):
        self._source(audio=False)
        new_capture = self.harness._new_capture

        def colored_capture(*args):
            capture = new_capture(*args)
            for index, frame in enumerate(capture._frames):
                frame[:] = 30 + index * 70
            return capture

        with patch.object(self.harness, "_new_capture", side_effect=colored_capture):
            with self.harness.video(FakeBackend(), frame_count=3, fps=10.0):
                video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                           sns_export=True)
        run = self.harness.run_dirs()[0]

        def frame_levels(path):
            capture = cv2.VideoCapture(str(path))
            self.assertTrue(capture.isOpened())
            levels = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    levels.append(float(np.median(frame[500:700, 300:420])))
            finally:
                capture.release()
            return levels

        raw = frame_levels(run / "video_pose_portrait.mp4")
        exported = frame_levels(run / "video_pose_sns.mp4")
        self.assertEqual(len(raw), 3)
        self.assertEqual(len(exported), 3)
        self.assertLess(raw[0], raw[1])
        self.assertLess(raw[1], raw[2])
        for actual, expected in zip(exported, raw):
            self.assertAlmostEqual(actual, expected, delta=8)

    def test_transcode_interruption_removes_temporary_export(self):
        self._source(audio=False)
        real_run = sns_export._run

        def interrupted_encode(args, timeout, error_type):
            if "libx264" in args:
                raise KeyboardInterrupt
            return real_run(args, timeout, error_type)

        with self.harness.video(FakeBackend(), frame_count=3, fps=10.0), \
                patch.object(sns_export, "_run", side_effect=interrupted_encode):
            with self.assertRaises(errors.ProcessingInterrupted) as ctx:
                video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                           sns_export=True)
        self.assertEqual(ctx.exception.exit_code, 130)
        run = self.harness.run_dirs()[0]
        self.assertTrue((run / "video_pose_portrait.mp4").is_file())
        self.assertFalse((run / "video_pose_sns.mp4").exists())
        self.assertFalse(any(p.name.startswith(".sns-") for p in run.iterdir()))


if __name__ == "__main__":
    unittest.main()
