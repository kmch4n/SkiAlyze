"""Run outcomes, cleanup and exit codes for video and still-image runs (#24).

Specification: docs/spec/output-and-failure-semantics.md §3.2.

Contracts: OUT-02
"""
import runpy
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import src.skialyze as skialyze_pkg
from src.skialyze import errors as skialyze_errors
from tests.fakes import (
    FakeBackend,
    PipelineHarness,
    coco_pose,
    image_module,
    video_module,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPLETION_MESSAGE = "処理が完了しました"
INTERRUPT_MESSAGE = "処理が中断されました"
TARGET = (10, 4, 20, 36)


_METRICS = ("left_knee", "right_knee", "left_hip", "right_hip",
            "shoulder_tilt", "left_ankle", "right_ankle")


def _scored_pose(frame, bbox=TARGET):
    """Return a pose whose analysis the real info panel can render (score 60)."""
    analysis = {
        "angles": {key: 100.0 for key in _METRICS},
        "evaluations": {key: {"status": "warning", "label": "Caution"} for key in _METRICS},
        "score": 60,
    }
    return coco_pose(bbox, analysis)


class _NoFastBackend:
    """Backend without ``estimate_full_frame`` (unsupported in fast mode)."""

    display_name = "No-fast backend"

    def __init__(self):
        self.closed = False

    def estimate(self, frame, bbox, timestamp_ms=None):
        return None, None

    def close(self):
        self.closed = True


class _HarnessTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)

    def _logs(self) -> str:
        return "\n".join(self.harness.logs)

    def _assert_captures_released(self):
        self.assertTrue(self.harness.captures)
        self.assertTrue(all(c.released for c in self.harness.captures))


class VideoInputValidationTest(_HarnessTest):
    """Invalid input fails before any model is constructed."""

    def _run_invalid(self, write_input=True, **video_kwargs):
        if write_input:
            self.harness.write_stub_video("clip.mp4")
        get_backend = MagicMock(return_value=FakeBackend())
        with self.harness.video(FakeBackend(), get_backend=get_backend, **video_kwargs):
            with self.assertRaises(skialyze_errors.InputError):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        get_backend.assert_not_called()
        self.assertEqual(self.harness.run_dirs(), [])
        self.assertIn("Error:", self._logs())

    def test_missing_input(self):
        self._run_invalid(write_input=False)

    def test_unopenable_input(self):
        self._run_invalid(capture_opened=False)
        self._assert_captures_released()

    def test_invalid_metadata(self):
        for kwargs in ({"fps": 0.0}, {"fps": float("nan")}, {"fps": float("inf")},
                       {"width": 0}, {"height": 0}):
            with self.subTest(**kwargs):
                self.harness.captures.clear()
                self._run_invalid(**kwargs)
                self._assert_captures_released()


class VideoRunOutcomeTest(_HarnessTest):

    def setUp(self):
        super().setUp()
        self.harness.write_stub_video("clip.mp4")

    def test_unsupported_fast_mode_fails_before_any_output(self):
        backend = _NoFastBackend()
        with self.harness.video(backend):
            with self.assertRaises(skialyze_errors.UnsupportedModeError):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self.assertEqual(self.harness.run_dirs(), [])

    def test_input_copy_failure_is_an_output_error(self):
        backend = FakeBackend()
        with self.harness.video(backend) as stack:
            stack.enter_context(patch.object(
                video_module.shutil, "copy2", side_effect=OSError("disk full")))
            with self.assertRaises(skialyze_errors.OutputError):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self.assertEqual(backend.full_frame_calls, 0)
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_best_shot_write_failure_is_an_output_error(self):
        backend = FakeBackend(estimate_full_frame=lambda f: [_scored_pose(f)])
        real_write = video_module.write_image
        with self.harness.video(backend) as stack:
            stack.enter_context(patch.object(
                video_module, "write_image",
                side_effect=lambda path, *a, **k: False if str(path).endswith("best_shot.jpg")
                else real_write(path, *a, **k)))
            with self.assertRaises(skialyze_errors.OutputError):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertTrue(backend.closed)
        run = self.harness.run_dirs()[0]
        self.assertGreater((run / "video_pose_fast.mp4").stat().st_size, 0)
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_unexpected_error_releases_resources_and_keeps_partial_output(self):
        calls = {"n": 0}

        def flaky(frame):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("CUDA out of memory")
            return []

        backend = FakeBackend(estimate_full_frame=flaky)
        with self.harness.video(backend, frame_count=4):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        run = self.harness.run_dirs()[0]
        self.assertTrue((run / "video.mp4").is_file())
        self.assertTrue((run / "video_pose_fast.mp4").is_file())
        self.assertIn("Error:", self._logs())
        self.assertIn(str(run), self._logs())
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def _assert_interrupted(self, backend, exc):
        self.assertEqual(exc.exit_code, 130)
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        run = self.harness.run_dirs()[0]
        self.assertGreater((run / "video_pose_fast.mp4").stat().st_size, 0)
        self.assertTrue((run / "best_shot.jpg").is_file())
        self.assertIn(INTERRUPT_MESSAGE, self._logs())
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_gui_quit_finalizes_outputs_and_reports_interruption(self):
        backend = FakeBackend(estimate_full_frame=lambda f: [_scored_pose(f)])
        with self.harness.video(backend, frame_count=5, SHOW_GUI=True) as stack:
            stack.enter_context(patch.object(video_module.cv2, "imshow"))
            stack.enter_context(patch.object(video_module.cv2, "destroyAllWindows"))
            stack.enter_context(patch.object(
                video_module.cv2, "waitKey", side_effect=[0, ord("q")]))
            with self.assertRaises(skialyze_errors.ProcessingInterrupted) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
            video_module.cv2.destroyAllWindows.assert_called_once()
        self.assertEqual(backend.full_frame_calls, 2)
        self._assert_interrupted(backend, ctx.exception)

    def test_keyboard_interrupt_finalizes_outputs_and_reports_interruption(self):
        calls = {"n": 0}

        def interrupted(frame):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return [_scored_pose(frame)]

        backend = FakeBackend(estimate_full_frame=interrupted)
        with self.harness.video(backend, frame_count=5):
            with self.assertRaises(skialyze_errors.ProcessingInterrupted) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self._assert_interrupted(backend, ctx.exception)

    def _run_cli_with_interrupted_writer(
        self, *, empty_output: bool, interrupt_before_or_during_write: str | None = None,
        two_pass: bool = False,
    ) -> None:
        """Exercise the CLI and real finalization with a fault-injected writer."""
        writer = MagicMock()
        writer.isOpened.return_value = True
        if interrupt_before_or_during_write == "during":
            writer.write.side_effect = KeyboardInterrupt
        finalized = []

        def open_writer(output_path, *_args):
            path = Path(output_path)

            def release() -> None:
                finalized.append(path)
                if empty_output:
                    path.touch()

            writer.release.side_effect = release
            return writer

        first_pose = KeyboardInterrupt() if interrupt_before_or_during_write == "before" else []
        backend = FakeBackend(
            estimate_full_frame=MagicMock(side_effect=[first_pose, KeyboardInterrupt()]),
        )
        args = ["run.py", "clip.mp4", "--target-mode", "largest", "--video-format"]
        args += (["portrait", "--stabilize"] if two_pass else
                 ["source", "--fast", "--no-stabilize"])
        with self.harness.video(backend, frame_count=3) as stack:
            stack.enter_context(patch.object(video_module.cv2, "VideoWriter",
                                             side_effect=open_writer))
            stack.enter_context(patch.object(sys, "argv", args))
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(REPO_ROOT / "run.py"), run_name="__main__")

        before_write = interrupt_before_or_during_write == "before"
        run, = self.harness.run_dirs()
        output, = finalized
        expected_name = "video_pose_portrait.mp4" if two_pass else "video_pose_fast.mp4"
        self.assertEqual(output, run / expected_name)
        self.assertEqual(len(self.harness.captures), 2 if two_pass else 1)
        self.assertEqual(writer.write.call_count, 0 if before_write else 1)
        writer.release.assert_called_once()
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self.assertTrue((run / "video.mp4").is_file())
        self.assertEqual(output.exists(), empty_output)
        if empty_output:
            self.assertEqual(output.stat().st_size, 0)
        self.assertIn(INTERRUPT_MESSAGE, self._logs())
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())
        failure = "Error: annotated video was not produced"
        if before_write:
            self.assertEqual(ctx.exception.code, 130)
            self.assertNotIn(failure, self._logs())
        else:
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn(failure, self._logs())

    def test_interrupt_with_missing_partial_video_exits_one(self):
        self._run_cli_with_interrupted_writer(empty_output=False)

    def test_interrupt_with_empty_partial_video_exits_one(self):
        self._run_cli_with_interrupted_writer(empty_output=True)

    def test_interrupt_inside_first_write_with_missing_output_exits_one(self):
        self._run_cli_with_interrupted_writer(empty_output=False,
                                              interrupt_before_or_during_write="during")

    def test_render_pass_interrupt_inside_first_write_checks_output(self):
        self._run_cli_with_interrupted_writer(
            empty_output=False, interrupt_before_or_during_write="during", two_pass=True,
        )

    def test_interrupt_before_first_write_with_missing_output_exits_130(self):
        self._run_cli_with_interrupted_writer(empty_output=False,
                                              interrupt_before_or_during_write="before")

    def test_completed_run_logs_completion(self):
        backend = FakeBackend(estimate_full_frame=lambda f: [_scored_pose(f)])
        with self.harness.video(backend):
            video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                       target_mode="largest")
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self.assertIn(COMPLETION_MESSAGE, self._logs())


def _fail_on_call(n, error):
    """Return a callable that raises ``error`` on its ``n``-th call, else ``[]``."""
    calls = {"n": 0}

    def call(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == n:
            raise error
        return []

    return call


class VideoCleanupAndStageLogTest(_HarnessTest):
    """Exception-safe video cleanup and stage-naming failure logs (#68)."""

    def setUp(self):
        super().setUp()
        self.harness.write_stub_video("clip.mp4")
        self.writers = []
        real_writer = video_module.cv2.VideoWriter

        def make_writer(*args, **kwargs):
            writer = MagicMock(wraps=real_writer(*args, **kwargs))
            self.writers.append(writer)
            return writer

        self._make_writer = make_writer

    @contextmanager
    def _video(self, backend, **kwargs):
        """``harness.video`` plus a recording wrapper around the real writer."""
        with self.harness.video(backend, **kwargs) as stack:
            stack.enter_context(patch.object(
                video_module.cv2, "VideoWriter", side_effect=self._make_writer))
            yield stack

    def _error_lines(self):
        return [line for line in self.harness.logs if line.startswith("Error:")]

    def _assert_writer_released(self):
        self.assertEqual(len(self.writers), 1)
        self.writers[0].release.assert_called_once_with()

    def test_backend_close_failure_keeps_the_processing_error_primary(self):
        primary = RuntimeError("CUDA out of memory")

        class _ClosingFails(FakeBackend):
            def close(self):
                self.closed = True
                raise RuntimeError("CUDA cache clear failed")

        backend = _ClosingFails(estimate_full_frame=_fail_on_call(2, primary))
        with self._video(backend, frame_count=4):
            with self.assertRaises(RuntimeError) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertIs(ctx.exception, primary)
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self._assert_writer_released()
        self.assertIn("CUDA cache clear failed", self._logs())
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_every_cleanup_step_runs_when_all_of_them_fail(self):
        primary = RuntimeError("render failed")
        backend = FakeBackend(estimate_full_frame=_fail_on_call(1, primary))
        backend.close = MagicMock(side_effect=RuntimeError("backend close failed"))

        def failing_release(capture):
            capture.released = True
            raise RuntimeError("capture release failed")

        def make_failing_writer(*args, **kwargs):
            writer = self._make_writer(*args, **kwargs)
            real_release = writer.release

            def release():
                real_release()
                raise RuntimeError("writer release failed")

            writer.release = MagicMock(side_effect=release)
            return writer

        with self._video(backend, frame_count=3, SHOW_GUI=True) as stack:
            stack.enter_context(patch("tests.fakes.FakeCapture.release", failing_release))
            stack.enter_context(patch.object(video_module.cv2, "imshow"))
            stack.enter_context(patch.object(video_module.cv2, "waitKey", return_value=0))
            destroy = stack.enter_context(patch.object(
                video_module.cv2, "destroyAllWindows",
                side_effect=RuntimeError("GUI close failed")))
            stack.enter_context(patch.object(
                video_module.cv2, "VideoWriter", side_effect=make_failing_writer))
            with self.assertRaises(RuntimeError) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertIs(ctx.exception, primary)
        self._assert_captures_released()
        self._assert_writer_released()
        backend.close.assert_called_once_with()
        destroy.assert_called_once_with()
        for message in ("capture release failed", "writer release failed",
                        "backend close failed", "GUI close failed"):
            self.assertIn(message, self._logs())

    def test_cleanup_failure_alone_propagates_without_completion(self):
        backend = FakeBackend(estimate_full_frame=lambda f: [_scored_pose(f)])
        cleanup_error = RuntimeError("CUDA cache clear failed")
        backend.close = MagicMock(side_effect=cleanup_error)
        with self._video(backend, frame_count=3):
            with self.assertRaises(RuntimeError) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertIs(ctx.exception, cleanup_error)
        backend.close.assert_called_once_with()
        self._assert_captures_released()
        self._assert_writer_released()
        self.assertIn("CUDA cache clear failed", self._logs())
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_failed_cleanup_diagnostic_preserves_first_error_and_releases(self):
        for formatting_fails in (False, True):
            with self.subTest(formatting_fails=formatting_fails):
                class UnformattableError(RuntimeError):
                    def __str__(self):
                        raise ValueError("formatting failed")

                first = UnformattableError() if formatting_fails else RuntimeError("release failed")
                later = MagicMock(side_effect=RuntimeError("later release failed"))
                last = MagicMock()
                with patch.object(video_module, "log_message", side_effect=BrokenPipeError):
                    with self.assertRaises(RuntimeError) as ctx:
                        video_module.run_cleanup_steps([
                            ("first", MagicMock(side_effect=first)),
                            ("later", later),
                            ("last", last),
                        ], None)
                self.assertIs(ctx.exception, first)
                later.assert_called_once_with()
                last.assert_called_once_with()

    def test_failed_stage_and_cleanup_diagnostics_preserve_render_error(self):
        primary = RuntimeError("render failed")
        backend = FakeBackend(estimate_full_frame=_fail_on_call(2, primary))

        def failing_release(capture):
            capture.released = True
            raise RuntimeError("capture release failed")

        def failing_diagnostics(message):
            if message.startswith("Error:"):
                raise BrokenPipeError("stdout closed")
            self.harness.logs.append(message)

        with self._video(backend, frame_count=3) as stack:
            stack.enter_context(patch("tests.fakes.FakeCapture.release", failing_release))
            stack.enter_context(patch.object(
                video_module, "log_message", side_effect=failing_diagnostics))
            with self.assertRaises(RuntimeError) as ctx:
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        self.assertIs(ctx.exception, primary)
        self._assert_captures_released()
        self._assert_writer_released()
        self.assertTrue(backend.closed)
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_setup_failure_log_names_the_setup_stage(self):
        backend = FakeBackend()
        with self._video(backend, frame_count=3, load_yolo_model=MagicMock(
                side_effect=RuntimeError("weights missing"))):
            with self.assertRaisesRegex(RuntimeError, "weights missing"):
                video_module.process_video(video_file="clip.mp4", target_mode="longest")
        [line] = self._error_lines()
        self.assertIn("during setup", line)
        self.assertNotIn("frame", line)
        self.assertIn("weights missing", line)
        self.assertIn(str(self.harness.run_dirs()[0]), line)
        self.assertTrue(backend.closed)
        self._assert_captures_released()

    def test_pre_scan_failure_log_names_the_pre_scan_and_its_frame(self):
        backend = FakeBackend()
        with self._video(backend, frame_count=5, run_yolo_detection=_fail_on_call(
                3, RuntimeError("detector crashed"))):
            with self.assertRaisesRegex(RuntimeError, "detector crashed"):
                video_module.process_video(video_file="clip.mp4", target_mode="longest")
        [line] = self._error_lines()
        self.assertIn("longest pre-scan at frame 3", line)
        self.assertIn("detector crashed", line)
        self.assertTrue(backend.closed)
        self._assert_captures_released()
        self._assert_writer_released()

    def test_render_loop_failure_log_names_the_loop_and_its_frame(self):
        backend = FakeBackend(
            estimate_full_frame=_fail_on_call(2, RuntimeError("CUDA out of memory")))
        with self._video(backend, frame_count=4):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                           target_mode="largest")
        [line] = self._error_lines()
        self.assertIn("render loop at frame 2", line)
        self.assertNotIn("pre-scan", line)


class LongestPreScanCleanupTest(_HarnessTest):
    """The dedicated pre-scan capture and progress bar have one owner."""

    def _scan(self):
        return video_module.build_longest_track_plan(
            "clip.mp4", 64, 48, 3, object(), "cpu", False, "cpu"
        )

    def test_unopenable_capture_is_released_without_progress_bar(self):
        progress = MagicMock()
        with self.harness.video(FakeBackend(), capture_opened=False) as stack:
            stack.enter_context(patch.object(video_module, "tqdm", return_value=progress))
            self.assertIsNone(self._scan())
        self._assert_captures_released()
        progress.close.assert_not_called()

    def test_tracker_setup_failure_releases_capture_before_progress_bar(self):
        progress = MagicMock()
        with self.harness.video(
            FakeBackend(), create_deepsort_tracker=MagicMock(
                side_effect=RuntimeError("tracker setup failed")
            )
        ) as stack:
            stack.enter_context(patch.object(video_module, "tqdm", return_value=progress))
            with self.assertRaisesRegex(RuntimeError, "tracker setup failed"):
                self._scan()
        self._assert_captures_released()
        progress.close.assert_not_called()

    def test_processing_failure_and_interrupt_close_pre_scan_resources(self):
        for failure in (RuntimeError("detection failed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                self.harness.captures.clear()
                progress = MagicMock()
                with self.harness.video(FakeBackend()) as stack:
                    stack.enter_context(patch.object(
                        video_module, "tqdm", return_value=progress
                    ))
                    stack.enter_context(patch.object(
                        video_module, "run_yolo_detection", side_effect=failure
                    ))
                    with self.assertRaises(type(failure)):
                        self._scan()
                self._assert_captures_released()
                progress.close.assert_called_once_with()

    def test_processing_failure_outweighs_both_cleanup_failures(self):
        for failure in (RuntimeError("detection failed"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                self.harness.captures.clear()
                progress = MagicMock()
                progress.close.side_effect = RuntimeError("progress close failed")
                capture_release = MagicMock(
                    side_effect=RuntimeError("capture release failed")
                )

                def make_progress(*args, **kwargs):
                    self.harness.captures[-1].release = capture_release
                    return progress

                with self.harness.video(FakeBackend()) as stack:
                    stack.enter_context(patch.object(
                        video_module, "tqdm", side_effect=make_progress
                    ))
                    stack.enter_context(patch.object(
                        video_module, "run_yolo_detection", side_effect=failure
                    ))
                    with self.assertRaises(type(failure)) as ctx:
                        self._scan()
                self.assertIs(ctx.exception, failure)
                progress.close.assert_called_once_with()
                capture_release.assert_called_once_with()

    def test_progress_close_failure_still_releases_capture(self):
        progress = MagicMock()
        progress.close.side_effect = RuntimeError("progress close failed")
        with self.harness.video(FakeBackend()) as stack:
            stack.enter_context(patch.object(video_module, "tqdm", return_value=progress))
            with self.assertRaisesRegex(RuntimeError, "progress close failed"):
                self._scan()
        self._assert_captures_released()
        progress.close.assert_called_once_with()


class ImageRunOutcomeTest(_HarnessTest):

    def _run(self, backend, name="skier.png", get_backend=None):
        overrides = {} if get_backend is None else {"get_backend": get_backend}
        with self.harness.image(backend, [TARGET], **overrides):
            image_module.process_image(image_file=name)

    def test_missing_and_corrupt_input_fail_before_backend_construction(self):
        (self.harness.input_dir / "broken.jpg").write_bytes(b"not an image")
        for name in ("missing.jpg", "broken.jpg"):
            with self.subTest(name=name):
                get_backend = MagicMock(return_value=FakeBackend())
                with self.assertRaises(skialyze_errors.InputError):
                    self._run(FakeBackend(), name=name, get_backend=get_backend)
                get_backend.assert_not_called()
                self.assertEqual(self.harness.run_dirs(), [])

    def test_annotated_image_write_failure_is_an_output_error(self):
        self.harness.write_image("skier.png")
        backend = FakeBackend(estimate=_scored_pose)
        real_write = image_module.write_image
        writer = MagicMock(side_effect=lambda path, *a, **k: False
                           if str(path).endswith("image_pose.jpg") else real_write(path, *a, **k))
        with patch.object(image_module, "write_image", writer):
            with self.assertRaises(skialyze_errors.OutputError):
                self._run(backend)
        self.assertTrue(backend.closed)
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())

    def test_input_copy_failure_is_an_output_error(self):
        self.harness.write_image("skier.png")
        backend = FakeBackend(estimate=_scored_pose)
        with patch.object(image_module.shutil, "copy2", side_effect=OSError("denied")):
            with self.assertRaises(skialyze_errors.OutputError):
                self._run(backend)
        self.assertTrue(backend.closed)
        self.assertEqual(backend.estimate_calls, [])

    def test_estimation_error_closes_the_backend(self):
        self.harness.write_image("skier.png")

        def broken(frame, bbox):
            raise RuntimeError("backend crashed")

        backend = FakeBackend(estimate=broken)
        with self.assertRaisesRegex(RuntimeError, "backend crashed"):
            self._run(backend)
        self.assertTrue(backend.closed)
        self.assertNotIn(COMPLETION_MESSAGE, self._logs())


class RunPyExitCodeTest(unittest.TestCase):
    """``run.py`` maps run outcomes to exit codes."""

    def _exit_code(self, argv, error):
        target = "process_image" if "--image" in argv else "process_video"

        def _fail(**_kwargs):
            raise error

        with patch.object(skialyze_pkg, target, side_effect=_fail), \
                patch.object(sys, "argv", ["run.py", *argv]):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(REPO_ROOT / "run.py"), run_name="__main__")
        return ctx.exception.code

    def test_exit_codes(self):
        errors = skialyze_errors
        cases = [
            (["clip.mp4"], errors.InputError("missing"), 1),
            (["clip.mp4"], errors.UnsupportedModeError("fast"), 1),
            (["clip.mp4"], errors.OutputError("copy"), 1),
            (["clip.mp4"], errors.VideoOutputError("writer"), 1),
            (["clip.mp4"], errors.ProcessingInterrupted("q"), 130),
            (["clip.mp4"], KeyboardInterrupt(), 130),
            (["skier.jpg", "--image"], errors.InputError("missing"), 1),
            (["skier.jpg", "--image"], errors.OutputError("imwrite"), 1),
        ]
        for argv, error, code in cases:
            with self.subTest(argv=argv, error=type(error).__name__):
                self.assertEqual(self._exit_code(argv, error), code)

    def test_video_output_error_is_also_exported_from_main(self):
        self.assertIs(video_module.VideoOutputError, skialyze_errors.VideoOutputError)
        self.assertTrue(issubclass(skialyze_errors.VideoOutputError, skialyze_errors.OutputError))


if __name__ == "__main__":
    unittest.main()
