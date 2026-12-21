"""FFmpeg and ffprobe subprocesses are bounded; expiry is MEDIA_TIMEOUT (#65).

Specification: docs/spec/web/alpha-implementation-contract.md, WEB-ALPHA-02
"Bounded external processes". The FFmpeg command lines are replaced by small
Python child processes, so a real process is stalled, killed and reaped on
every platform without FFmpeg; limits are shortened through ``Limits``.

Contracts: MEDIA-05
"""
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.skialyze.media import (
    ALPHA_LIMITS,
    MEDIA_TIMEOUT,
    MediaRejected,
    MediaTimeout,
)
from src.skialyze.media import decode as decode_module
from src.skialyze.media import probe as probe_module
from src.skialyze.media.decode import decode_preparation, source_frame_pts
from src.skialyze.media.probe import FfmpegTools, resolve_tools, run_ffprobe
from tests.test_web_media import classify, probe_json, video_stream

TOOLS = FfmpegTools("ffmpeg", "ffprobe", "v", "b")
SHORT = replace(ALPHA_LIMITS, version_timeout_s=0.5, probe_timeout_s=0.5,
                stream_inactivity_timeout_s=0.5)
#: Frame size of the 64x48 probe used below (canonical size is unchanged).
FRAME_BYTES = 64 * 48 * 3

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen


def _python(script: str):
    return [sys.executable, "-c", script]


class _ChildRecorder:
    """Replace the FFmpeg argv with ``script`` and keep the child processes."""

    def __init__(self, script: str):
        self.script = script
        self.children = []

    def popen(self, _argv, **kwargs):
        child = _REAL_POPEN(_python(self.script), **kwargs)
        self.children.append(child)
        return child

    def run(self, _argv, **kwargs):
        return _REAL_RUN(_python(self.script), **kwargs)


STALL = "import time; time.sleep(30)"


class LimitsTest(unittest.TestCase):

    def test_documented_limits(self):
        self.assertEqual(ALPHA_LIMITS.version_timeout_s, 30)
        self.assertEqual(ALPHA_LIMITS.probe_timeout_s, 60)
        self.assertEqual(ALPHA_LIMITS.stream_inactivity_timeout_s, 120)

    def test_media_timeout_is_a_rejection_with_its_own_code(self):
        error = MediaTimeout("The media inspection did not finish within 60 s.")
        self.assertIsInstance(error, MediaRejected)
        self.assertEqual(error.code, MEDIA_TIMEOUT)
        self.assertEqual(MEDIA_TIMEOUT, "MEDIA_TIMEOUT")


class ElapsedLimitTest(unittest.TestCase):

    def _assert_timeout(self, call, *args, **kwargs):
        recorder = _ChildRecorder(STALL)
        start = time.monotonic()
        with patch.object(probe_module.subprocess, "run", recorder.run), \
                self.assertRaises(MediaTimeout) as ctx:
            call(*args, **kwargs)
        self.assertLess(time.monotonic() - start, 10)
        self.assertEqual(ctx.exception.code, MEDIA_TIMEOUT)
        return ctx.exception

    def test_version_check(self):
        error = self._assert_timeout(resolve_tools, "ffmpeg", "ffprobe", timeout_s=0.5)
        self.assertIn("0.5 s", error.message)      # the message names the limit

    def test_metadata_probe_is_not_corrupt_media(self):
        path = Path(tempfile.gettempdir()) / "滑走.mp4"
        error = self._assert_timeout(run_ffprobe, path, TOOLS, SHORT)
        self.assertNotIn(str(path), error.message)
        self.assertNotIn("滑走", error.message)


class FrameEnumerationTest(unittest.TestCase):

    def _run(self, script, limits=SHORT):
        recorder = _ChildRecorder(script)
        with patch.object(decode_module.subprocess, "Popen", recorder.popen):
            try:
                return source_frame_pts(Path("unused.mp4"), TOOLS, limits)
            finally:
                for child in recorder.children:
                    self.assertIsNotNone(child.poll(), "child was not reaped")

    def test_stall_after_progress_times_out(self):
        script = "import sys, time; print('0'); print('512'); sys.stdout.flush(); time.sleep(30)"
        start = time.monotonic()
        with self.assertRaises(MediaTimeout):
            self._run(script)
        self.assertLess(time.monotonic() - start, 10)

    def test_slow_but_progressing_enumeration_succeeds(self):
        # Six lines 0.2 s apart: 1.2 s in total, more than the 0.5 s limit.
        script = ("import sys, time\n"
                  "for i in range(6):\n"
                  "    print(i * 512); sys.stdout.flush(); time.sleep(0.2)\n")
        self.assertEqual(self._run(script), [i * 512 for i in range(6)])

    def test_exit_after_output_is_bounded(self):
        script = "import os, time; os.write(1, b'0\\n'); os.close(1); time.sleep(30)"
        with self.assertRaises(MediaTimeout):
            self._run(script)


def _decode_script(frames: int, *, gap: float = 0.0, then: str = "") -> str:
    """FFmpeg stand-in writing ``frames`` blank frames and showinfo PTS lines."""
    return (
        "import os, sys, time\n"
        f"for i in range({frames}):\n"
        f"    sys.stdout.buffer.write(bytes({FRAME_BYTES})); sys.stdout.buffer.flush()\n"
        "    sys.stderr.write(f'n: {i} pts: {i * 512} pts_time:0\\n'); sys.stderr.flush()\n"
        f"    time.sleep({gap})\n"
        f"{then}\n"
    )


class DecodeTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.staging = Path(tmp.name) / "staging"
        self.probe = classify(probe_json([video_stream(width=64, height=48)]))

    def _prepare(self, script, pts=(0, 512), limits=SHORT):
        recorder = _ChildRecorder(script)
        with patch.object(decode_module, "source_frame_pts", return_value=list(pts)), \
                patch.object(decode_module.subprocess, "Popen", recorder.popen):
            try:
                return decode_preparation(Path("unused.mp4"), self.probe, TOOLS,
                                          self.staging / "prep", limits)
            finally:
                for child in recorder.children:
                    self.assertIsNotNone(child.poll(), "child was not reaped")

    def test_stalled_decode_times_out_and_cleans_staging(self):
        start = time.monotonic()
        with self.assertRaises(MediaTimeout) as ctx:
            self._prepare(_decode_script(1, then="time.sleep(30)"))
        self.assertLess(time.monotonic() - start, 10)
        self.assertEqual(ctx.exception.code, MEDIA_TIMEOUT)
        self.assertFalse(self.staging.exists())

    def test_decoder_launch_failure_leaves_staging_reusable(self):
        target = self.staging / "prep"
        target.mkdir(parents=True)
        missing_decoder = replace(TOOLS, ffmpeg=str(self.staging / "missing-ffmpeg"))
        with patch.object(decode_module, "source_frame_pts", return_value=[0, 512]):
            with self.assertRaises(FileNotFoundError):
                decode_preparation(Path("unused.mp4"), self.probe, missing_decoder,
                                   target, SHORT)
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(self._prepare(_decode_script(2)).frame_count, 2)

    def test_post_launch_setup_failure_reaps_child_and_leaves_staging_reusable(self):
        target = self.staging / "prep"
        target.mkdir(parents=True)
        recorder = _ChildRecorder(STALL)
        failure = RuntimeError("injected watchdog startup failure")
        with patch.object(decode_module, "source_frame_pts", return_value=[0, 512]), \
                patch.object(decode_module.subprocess, "Popen", recorder.popen), \
                patch.object(decode_module, "_InactivityWatchdog", side_effect=failure), \
                self.assertRaises(RuntimeError) as ctx:
            try:
                decode_preparation(Path("unused.mp4"), self.probe, TOOLS, target, SHORT)
            finally:
                for child in recorder.children:
                    try:
                        self.assertIsNotNone(child.poll(), "child was not reaped")
                        self.assertTrue(child.stdout.closed)
                        self.assertTrue(child.stderr.closed)
                    finally:
                        if child.poll() is None:
                            child.kill()
                            child.wait()
        self.assertIs(ctx.exception, failure)
        self.assertEqual(len(recorder.children), 1)
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(self._prepare(_decode_script(2)).frame_count, 2)

    def test_abort_failure_does_not_mask_timeout_or_prevent_retry(self):
        target = self.staging / "prep"
        target.mkdir(parents=True)
        original_abort = decode_module._DecodeSession.abort

        def abort_and_fail(session):
            original_abort(session)
            raise OSError("injected abort failure after reaping")

        with patch.object(decode_module._DecodeSession, "abort", abort_and_fail):
            with self.assertRaises(MediaTimeout) as ctx:
                self._prepare(_decode_script(1, then="time.sleep(30)"))
        self.assertEqual(ctx.exception.code, MEDIA_TIMEOUT)
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(self._prepare(_decode_script(2)).frame_count, 2)

    def test_slow_but_progressing_decode_succeeds(self):
        pts = [i * 512 for i in range(5)]
        result = self._prepare(_decode_script(5, gap=0.25), pts=pts)
        self.assertEqual(result.frame_count, 5)

    def test_slow_consumer_does_not_count_as_inactivity(self):
        real_imencode = decode_module.cv2.imencode

        def slow_imencode(*args, **kwargs):
            time.sleep(0.7)     # longer than the 0.5 s limit
            return real_imencode(*args, **kwargs)

        with patch.object(decode_module.cv2, "imencode", slow_imencode):
            result = self._prepare(_decode_script(2))
        self.assertEqual(result.frame_count, 2)

    def test_exit_after_the_last_frame_is_bounded(self):
        script = _decode_script(2, then="sys.stdout.close(); os.close(1); time.sleep(30)")
        with self.assertRaises(MediaTimeout):
            self._prepare(script)
        self.assertFalse(self.staging.exists())


if __name__ == "__main__":
    unittest.main()
