"""Optional H.264/AAC copy of a completed portrait analysis (SNS-03)."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

from .errors import ConfigurationError, InputError, ProcessingInterrupted, VideoOutputError

PROBE_TIMEOUT = 30
ENCODE_TIMEOUT = 3600
CAPTURE_LIMIT = 1024 * 1024


def _run(args: list[str], timeout: int, error_type: type[Exception]) -> subprocess.CompletedProcess:
    """Run a bounded child and retain at most 1 MiB from each output stream."""
    try:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise error_type(f"SNS export tool failed or timed out: {exc}") from exc

    captured = [bytearray(), bytearray()]

    def drain(pipe, buffer: bytearray) -> None:
        while chunk := pipe.read(8192):
            room = CAPTURE_LIMIT - len(buffer)
            if room > 0:
                buffer.extend(chunk[:room])
        pipe.close()

    workers = [threading.Thread(target=drain, args=(pipe, buffer), daemon=True)
               for pipe, buffer in zip((process.stdout, process.stderr), captured)]
    for worker in workers:
        worker.start()
    try:
        process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        process.kill()
        process.wait()
        for worker in workers:
            worker.join()
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise error_type(f"SNS export tool timed out after {timeout} s") from exc
    for worker in workers:
        worker.join()
    if process.returncode:
        detail = captured[1][-2048:].decode("utf-8", "replace")
        raise error_type(f"SNS export tool exited {process.returncode}: {detail}")
    return subprocess.CompletedProcess(args, process.returncode, bytes(captured[0]), bytes(captured[1]))


def _probe(ffprobe: str, path: str, error_type: type[Exception],
           count_frames: bool = False, timeout: int = PROBE_TIMEOUT) -> dict:
    options = [ffprobe, "-v", "error", "-show_streams", "-show_format"]
    if count_frames:
        options.append("-count_frames")
    report = _run(
        [*options, "-of", "json", path], timeout, error_type,
    )
    try:
        return json.loads(report.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_type(f"Could not parse SNS media probe for {path}") from exc


def _streams(document: dict, kind: str) -> list[dict]:
    return [stream for stream in document.get("streams", [])
            if stream.get("codec_type") == kind]


def _frames(stream: dict) -> int:
    try:
        return int(stream["nb_read_frames"])
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoOutputError("Could not count SNS export video frames") from exc


def _decode_timeout(document: dict) -> int:
    try:
        duration = float(document["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        duration = 60.0
    return max(60, min(3600, math.ceil(duration * 2)))


def preflight_sns_export(source: str) -> tuple[str, str, bool, str]:
    """Check tools, encoders, and input audio before model construction."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise ConfigurationError("SNS export requires ffmpeg and ffprobe on PATH")
    version = _run([ffmpeg, "-hide_banner", "-version"], PROBE_TIMEOUT, ConfigurationError)
    encoders = _run([ffmpeg, "-hide_banner", "-encoders"], PROBE_TIMEOUT, ConfigurationError)
    if b"libx264" not in encoders.stdout or b" aac " not in encoders.stdout:
        raise ConfigurationError("SNS export requires libx264 and AAC encoders")
    input_document = _probe(ffprobe, source, InputError)
    if not _streams(input_document, "video"):
        raise InputError("SNS export input has no video stream")
    version_lines = version.stdout.decode("utf-8", "replace").splitlines()
    if not version_lines:
        raise ConfigurationError("FFmpeg did not report a version")
    version_line = version_lines[0]
    return ffmpeg, ffprobe, bool(_streams(input_document, "audio")), version_line


def export_sns_video(
    ffmpeg: str, ffprobe: str, source: str, annotated: str, destination: str,
    has_audio: bool, fps: float,
) -> None:
    """Transcode, verify, then atomically publish an SNS copy in the run directory."""
    try:
        temporary = tempfile.NamedTemporaryFile(
            prefix=".sns-", suffix=".mp4", dir=os.path.dirname(destination), delete=False,
        )
    except OSError as exc:
        raise VideoOutputError(f"Could not create SNS export temporary file: {exc}") from exc
    temporary.close()
    try:
        raw_metadata = _probe(ffprobe, annotated, VideoOutputError)
        raw = _probe(ffprobe, annotated, VideoOutputError, count_frames=True,
                     timeout=_decode_timeout(raw_metadata))
        raw_video = _streams(raw, "video")
        if len(raw_video) != 1:
            raise VideoOutputError("Annotated video has no unique video stream")
        frame_count = _frames(raw_video[0])
        duration = frame_count / fps
        args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", annotated]
        if has_audio:
            args += ["-i", source]
        args += ["-map", "0:v:0"]
        if has_audio:
            args += ["-map", "1:a:0", "-af",
                     f"aresample=async=1:first_pts=0,apad,atrim=duration={duration:.9f}",
                     "-c:a", "aac"]
        args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                 "-t", f"{duration:.9f}", "-movflags", "+faststart", temporary.name]
        try:
            _run(args, ENCODE_TIMEOUT, VideoOutputError)
        except KeyboardInterrupt as exc:
            raise ProcessingInterrupted("SNS export interrupted") from exc
        if not os.path.isfile(temporary.name) or os.path.getsize(temporary.name) == 0:
            raise VideoOutputError("SNS export produced an empty file")
        exported = _probe(ffprobe, temporary.name, VideoOutputError, count_frames=True,
                          timeout=_decode_timeout(raw_metadata))
        videos, audios = _streams(exported, "video"), _streams(exported, "audio")
        if len(videos) != 1 or len(audios) != int(has_audio):
            raise VideoOutputError("SNS export stream count does not match input")
        video = videos[0]
        if (video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p"
                or (video.get("width"), video.get("height")) != (720, 1280)
                or _frames(video) != frame_count):
            raise VideoOutputError("SNS export video validation failed")
        try:
            output_fps = float(Fraction(video["avg_frame_rate"]))
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise VideoOutputError("SNS export frame rate is invalid") from exc
        if not math.isclose(output_fps, fps, abs_tol=0.01):
            raise VideoOutputError("SNS export frame rate changed")
        if has_audio:
            if audios[0].get("codec_name") != "aac":
                raise VideoOutputError("SNS export audio is not AAC")
            try:
                audio_duration = float(audios[0]["duration"])
            except (KeyError, TypeError, ValueError) as exc:
                raise VideoOutputError("SNS export audio duration is unavailable") from exc
            if abs(audio_duration - duration) > 1 / fps:
                raise VideoOutputError("SNS export audio duration differs from video")
        try:
            os.replace(temporary.name, destination)
        except OSError as exc:
            raise VideoOutputError(f"Could not publish SNS export: {exc}") from exc
    finally:
        active_failure = sys.exc_info()[0]
        try:
            Path(temporary.name).unlink(missing_ok=True)
        except OSError as exc:
            if active_failure is None:
                raise VideoOutputError(f"Could not remove SNS export temporary file: {exc}") from exc
