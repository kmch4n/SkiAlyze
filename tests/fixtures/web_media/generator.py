"""Synthetic MP4 fixtures for the Web alpha media contract.

Not a test module. ``tests/test_web_media.py`` calls these helpers to build
small numbered clips in a temporary directory; no media is committed. See
``README.md`` for the exact commands each helper runs.

Every generated frame carries two independent identity marks:

- a large decimal index drawn with OpenCV, for human inspection; and
- a flat ``MARKER_SIZE`` square in the top-left corner whose grey level is
  ``marker_value(index)``, which survives JPEG quality 90 well enough for a
  test to recover the index from the decoded pixels.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np

#: Corner marker geometry and grey-level encoding of the frame index.
MARKER_SIZE = 40
MARKER_BASE = 10
MARKER_STEP = 20

_BACKGROUND = 30


def marker_value(index: int) -> int:
    """Return the grey level that encodes ``index`` in the corner marker."""
    return MARKER_BASE + index * MARKER_STEP


def index_from_marker(image: np.ndarray) -> int:
    """Recover the frame index from a decoded BGR frame's corner marker."""
    patch = image[2:MARKER_SIZE - 2, 2:MARKER_SIZE - 2]
    level = float(np.median(patch))
    return int(round((level - MARKER_BASE) / MARKER_STEP))


def ffmpeg_available() -> bool:
    """Return True when both FFmpeg executables are on PATH."""
    return bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe"))


def _run(args: Sequence[str]) -> None:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{result.stderr}")


def numbered_frame(index: int, width: int, height: int) -> np.ndarray:
    """Return one BGR frame carrying ``index`` as text and as a marker."""
    frame = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    cv2.putText(
        frame, str(index), (int(width * 0.3), int(height * 0.7)),
        cv2.FONT_HERSHEY_SIMPLEX, height / 120.0, (255, 255, 255),
        max(2, height // 40),
    )
    level = marker_value(index)
    cv2.rectangle(frame, (0, 0), (MARKER_SIZE, MARKER_SIZE), (level,) * 3, -1)
    return frame


def _frames(count: int, width: int, height: int) -> Iterator[bytes]:
    for index in range(count):
        yield numbered_frame(index, width, height).tobytes()


def encode_numbered(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    frames: int = 6,
    fps: str = "30",
    output_args: Sequence[str] = (),
) -> Path:
    """Encode ``frames`` numbered frames as H.264 yuv420p into ``path``."""
    process = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", fps, "-i", "-",
            *output_args, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    with process:
        assert process.stdin is not None and process.stderr is not None
        try:
            for payload in _frames(frames, width, height):
                process.stdin.write(payload)
        finally:
            process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", "replace")
        returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed for {path}: {stderr}")
    return path


def _write_png_sequence(directory: Path, count: int, width: int, height: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        cv2.imwrite(
            str(directory / f"{index:03d}.png"), numbered_frame(index, width, height)
        )


def _concat_list(directory: Path, name: str, entries: Sequence[tuple[int, float]],
                 last_index: int) -> Path:
    lines = [f"file '{index:03d}.png'\nduration {duration}\n"
             for index, duration in entries]
    lines.append(f"file '{last_index:03d}.png'\n")
    path = directory / name
    path.write_text("".join(lines), encoding="utf-8")
    return path


def make_cfr(path: Path, *, fps: str = "30", frames: int = 6,
             width: int = 320, height: int = 240) -> Path:
    """Constant-frame-rate clip; the default accepted baseline fixture."""
    return encode_numbered(
        path, width=width, height=height, frames=frames, fps=fps
    )


def make_too_fast(path: Path, *, frames: int = 6) -> Path:
    """120 fps clip whose adjacent interval is shorter than 1/60 second."""
    return encode_numbered(path, width=160, height=120, frames=frames, fps="120")


def make_long_gop(path: Path) -> Path:
    """Thirteen distinct frames in a single GOP, including its last frame."""
    return encode_numbered(
        path, width=160, height=120, frames=13,
        output_args=("-g", "30", "-keyint_min", "30", "-sc_threshold", "0"),
    )


def make_long_audio(path: Path, source: Path) -> Path:
    """Copy a short video and mux one second of AAC without truncating audio."""
    _run(["-i", str(source), "-f", "lavfi", "-t", "1", "-i",
          "anullsrc=r=44100:cl=stereo", "-map", "0:v:0", "-map", "1:a:0",
          "-c:v", "copy", "-c:a", "aac", str(path)])
    return path


def make_vfr(path: Path, workdir: Path) -> Path:
    """Monotonic variable-frame-rate clip built from a concat list."""
    images = workdir / "vfr-frames"
    _write_png_sequence(images, 6, 160, 120)
    listing = _concat_list(
        images, "list.txt",
        [(0, 0.0333), (1, 0.05), (2, 0.0333), (3, 0.0667), (4, 0.0333), (5, 0.0333)],
        last_index=5,
    )
    _run(["-f", "concat", "-i", str(listing), "-fps_mode", "vfr",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


def make_duplicate_pts(path: Path, workdir: Path) -> Path:
    """Clip whose presentation timestamps repeat, so decode must reject it."""
    images = workdir / "dup-frames"
    _write_png_sequence(images, 4, 160, 120)
    listing = _concat_list(
        images, "dup.txt",
        [(0, 0.0333), (1, 0), (2, 0.0333), (3, 0.0333)],
        last_index=3,
    )
    _run(["-f", "concat", "-i", str(listing), "-fps_mode", "passthrough",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


def make_rotated(path: Path, source: Path) -> Path:
    """Remux ``source`` with a 90 degree display matrix."""
    _run(["-display_rotation", "90", "-i", str(source), "-c", "copy", str(path)])
    return path


def make_wide_gamut(path: Path) -> Path:
    """Clip tagged with the BT.2020 non-constant matrix instead of SDR.

    FFmpeg 8.0's libx264 output keeps ``color_space`` but drops the
    requested transfer and primaries, so this fixture exercises only the
    matrix branch; the transfer and primaries branches are covered by the
    canned-probe tests.
    """
    return encode_numbered(
        path, width=160, height=120, frames=4,
        output_args=("-color_primaries", "bt2020", "-color_trc", "smpte2084",
                     "-colorspace", "bt2020nc"),
    )


def make_two_video_streams(path: Path, source: Path) -> Path:
    """Mux the same video twice so the file carries two video streams."""
    _run(["-i", str(source), "-i", str(source), "-map", "0:v", "-map", "1:v",
          "-c", "copy", str(path)])
    return path


def make_with_audio(path: Path, source: Path, *, codec: str = "aac") -> Path:
    """Add one silent audio stream in ``codec`` to ``source``."""
    _run(["-i", str(source), "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
          "-shortest", "-c:v", "copy", "-c:a", codec, str(path)])
    return path


def make_start_offset(path: Path, *, offset: str = "5") -> Path:
    """CFR 30 clip whose first video PTS is ``offset`` seconds, not zero."""
    return encode_numbered(path, output_args=("-output_ts_offset", offset))


def make_start_offset_with_audio(path: Path, source: Path, *,
                                 offset: str = "5") -> Path:
    """Shift ``source`` plus silent AAC by ``offset`` seconds.

    AAC priming makes the audio start about 23 ms before the video, so the
    file start time differs from the video stream's start time.
    """
    _run(["-i", str(source), "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
          "-shortest", "-c:v", "copy", "-c:a", "aac",
          "-output_ts_offset", offset, str(path)])
    return path


def make_non_ascii_title(path: Path, source: Path, *,
                         title: str = "スキー滑走テスト") -> Path:
    """Remux ``source`` with a non-ASCII title; ``path`` may be non-ASCII too."""
    _run(["-i", str(source), "-c", "copy", "-metadata", f"title={title}",
          str(path)])
    return path


def make_two_audio_streams(path: Path, source: Path) -> Path:
    """Mux one video and two separate AAC streams."""
    _run(["-i", str(source), "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
          "-map", "0:v:0", "-map", "1:a:0", "-map", "1:a:0",
          "-shortest", "-c:v", "copy", "-c:a", "aac", str(path)])
    return path


def make_truncated(path: Path, source: Path, *, keep: float = 0.55) -> Path:
    """Copy ``source`` keeping only its first ``keep`` fraction of bytes."""
    payload = source.read_bytes()
    path.write_bytes(payload[: max(1, int(len(payload) * keep))])
    return path


def make_non_mp4(path: Path, source: Path) -> Path:
    """Remux ``source`` into Matroska, which the alpha does not accept."""
    _run(["-i", str(source), "-c", "copy", str(path)])
    return path


def build_all(directory: Path) -> dict:
    """Build every fixture class under ``directory`` and return their paths.

    Classes that FFmpeg 8.0 cannot synthesize are absent from the mapping;
    their rejection is covered by the canned-probe and timeline tests.
    """
    directory.mkdir(parents=True, exist_ok=True)
    baseline = make_cfr(directory / "cfr30.mp4")
    built = {
        "cfr30": baseline,
        "cfr60": make_cfr(directory / "cfr60.mp4", fps="60"),
        "long_gop": make_long_gop(directory / "long-gop.mp4"),
        "long_audio": make_long_audio(directory / "long-audio.mp4", baseline),
        "uhd": make_cfr(directory / "uhd.mp4", width=3840, height=2160, frames=3),
        "too_fast": make_too_fast(directory / "fps120.mp4"),
        "vfr": make_vfr(directory / "vfr.mp4", directory),
        "duplicate_pts": make_duplicate_pts(directory / "dup.mp4", directory),
        "rotated": make_rotated(directory / "rotated.mp4", baseline),
        "wide_gamut": make_wide_gamut(directory / "bt2020.mp4"),
        "two_video": make_two_video_streams(directory / "twovideo.mp4", baseline),
        "two_audio": make_two_audio_streams(directory / "twoaudio.mp4", baseline),
        "aac_audio": make_with_audio(directory / "aac.mp4", baseline),
        "mp3_audio": make_with_audio(directory / "mp3.mp4", baseline, codec="libmp3lame"),
        "start_offset": make_start_offset(directory / "start-offset.mp4"),
        "start_offset_audio": make_start_offset_with_audio(
            directory / "start-offset-aac.mp4", baseline
        ),
        "non_ascii": make_non_ascii_title(directory / "滑走.mp4", baseline),
        "truncated": make_truncated(directory / "truncated.mp4", baseline),
        "matroska": make_non_mp4(directory / "clip.mkv", baseline),
    }
    return built


__all__ = [
    "MARKER_BASE", "MARKER_SIZE", "MARKER_STEP", "build_all", "encode_numbered",
    "ffmpeg_available", "index_from_marker", "make_cfr", "make_duplicate_pts",
    "make_long_audio", "make_long_gop", "make_non_ascii_title",
    "make_non_mp4", "make_rotated", "make_start_offset",
    "make_start_offset_with_audio", "make_too_fast", "make_truncated",
    "make_two_audio_streams", "make_two_video_streams", "make_vfr",
    "make_wide_gamut", "make_with_audio",
    "marker_value", "numbered_frame",
]
