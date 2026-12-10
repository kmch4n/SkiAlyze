"""Input eligibility and the probed duration (MEDIA-01, MEDIA-02).

``run_ffprobe`` is the only part that touches a subprocess; ``classify_probe``
is pure, so every eligibility rule and every limit boundary is testable from a
canned ffprobe document without FFmpeg installed.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from . import (
    ALPHA_LIMITS,
    CORRUPT_MEDIA,
    LIMIT_EXCEEDED,
    Limits,
    MediaRejected,
    MediaTimeout,
    MediaToolsUnavailable,
    UNSUPPORTED_MEDIA,
)

#: Accepted container suffix and ffprobe format token.
ACCEPTED_SUFFIX = ".mp4"
ACCEPTED_FORMAT_TOKEN = "mp4"
ACCEPTED_VIDEO_CODEC = "h264"
ACCEPTED_PIX_FMT = "yuv420p"
ACCEPTED_AUDIO_CODEC = "aac"
#: Square-pixel aspect ratios; ffprobe omits the field when it is unknown.
SQUARE_ASPECT_RATIOS = frozenset({"1:1"})
#: An absent color tag is accepted as untagged SDR; a present one must be BT.709.
ACCEPTED_COLOR_TAG = "bt709"

_HASH_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class FfmpegTools:
    """Resolved external executables and their recorded provenance."""

    ffmpeg: str
    ffprobe: str
    version: str
    build_config: str


@dataclass(frozen=True)
class ProbeResult:
    """Probe-visible facts about an accepted source file."""

    container: str
    video_codec: str
    pix_fmt: str
    width: int
    height: int
    duration_us: int
    time_base_num: int
    time_base_den: int
    byte_length: int
    has_audio: bool
    audio_codec: Optional[str]
    source_sha256: Optional[str] = None

    @property
    def time_base(self) -> Fraction:
        """Return the video stream time base as an exact rational."""
        return Fraction(self.time_base_num, self.time_base_den)


def _reject(code: str, message: str) -> "MediaRejected":
    return MediaRejected(code, message)


def _seconds(value: float) -> str:
    return f"{value:g} s"


def resolve_tools(ffmpeg: Optional[str] = None,
                  ffprobe: Optional[str] = None,
                  timeout_s: float = ALPHA_LIMITS.version_timeout_s) -> FfmpegTools:
    """Resolve both executables and record version and build configuration.

    WEB-ALPHA-02 keeps FFmpeg external: nothing here downloads or bundles it.
    Startup revalidation calls this again and compares the recorded values.
    """
    ffmpeg_path = ffmpeg or shutil.which("ffmpeg")
    ffprobe_path = ffprobe or shutil.which("ffprobe")
    missing = [
        name for name, value in (("ffmpeg", ffmpeg_path), ("ffprobe", ffprobe_path))
        if not value
    ]
    if missing:
        raise MediaToolsUnavailable(
            f"Required executable(s) not found: {', '.join(missing)}"
        )

    # Read bytes and decode UTF-8 ourselves: text mode would use the locale
    # encoding (cp932 on Japanese Windows), not what FFmpeg writes (#62).
    # ``subprocess.run`` kills and reaps the child when the limit expires.
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-version"],
            capture_output=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaTimeout(
            f"The FFmpeg version check did not finish within {_seconds(timeout_s)}."
        ) from exc
    try:
        report = result.stdout.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise MediaToolsUnavailable(
            "ffmpeg reported a version that is not UTF-8"
        ) from exc
    if result.returncode != 0 or not report.strip():
        raise MediaToolsUnavailable("ffmpeg did not report a version")

    lines = report.splitlines()
    version = lines[0].strip()
    build_config = next(
        (line.strip() for line in lines if line.startswith("configuration:")), ""
    )
    return FfmpegTools(
        ffmpeg=str(Path(ffmpeg_path).resolve()),
        ffprobe=str(Path(ffprobe_path).resolve()),
        version=version,
        build_config=build_config,
    )


def run_ffprobe(path: Path, tools: FfmpegTools,
                limits: Limits = ALPHA_LIMITS) -> Dict[str, Any]:
    """Return the ffprobe document for ``path``.

    A nonzero exit or unparseable output is ``CORRUPT_MEDIA``: the file
    exists but cannot be read as media. ffprobe writes UTF-8 JSON, so the
    bytes are decoded as UTF-8 rather than in the locale encoding, which on
    Japanese Windows is cp932 and fails on a non-ASCII name or tag (#62).
    Exceeding ``limits.probe_timeout_s`` is ``MEDIA_TIMEOUT`` (#65).
    """
    try:
        result = subprocess.run(
            [
                tools.ffprobe, "-v", "error", "-show_streams", "-show_format",
                "-of", "json", str(path),
            ],
            capture_output=True, timeout=limits.probe_timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaTimeout(
            "The media inspection did not finish within "
            f"{_seconds(limits.probe_timeout_s)}."
        ) from exc
    if result.returncode != 0:
        raise _reject(CORRUPT_MEDIA, "The file could not be inspected as media.")
    try:
        document = json.loads(result.stdout.decode("utf-8", "strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _reject(
            CORRUPT_MEDIA, "The media inspection output could not be read."
        ) from exc
    if not isinstance(document, dict):
        raise _reject(CORRUPT_MEDIA, "The media inspection output was not an object.")
    return document


def hash_source(path: Path, limits: Limits = ALPHA_LIMITS) -> Tuple[int, str]:
    """Stream ``path`` once, returning ``(byte_length, sha256)``.

    The size bound is enforced while streaming, so an oversized file is
    rejected without reading all of it.
    """
    digest = hashlib.sha256()
    length = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            length += len(chunk)
            if length > limits.max_source_bytes:
                raise _reject(
                    LIMIT_EXCEEDED,
                    f"The file is larger than {limits.max_source_bytes} bytes.",
                )
            digest.update(chunk)
    if length == 0:
        raise _reject(UNSUPPORTED_MEDIA, "The file is empty.")
    return length, digest.hexdigest()


def copy_source_stream(
    source: BinaryIO, target: Path, limits: Limits = ALPHA_LIMITS
) -> Tuple[int, str]:
    """Copy an upload into a new staged file with a bounded streaming hash.

    The workspace layer supplies a safe staging path and owns publication.
    A failed or empty copy removes only the file created by this call.
    """
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    digest = hashlib.sha256()
    length = 0
    try:
        with destination.open("xb") as handle:
            created = True
            while True:
                chunk = source.read(_HASH_CHUNK)
                if not chunk:
                    break
                length += len(chunk)
                if length > limits.max_source_bytes:
                    raise _reject(
                        LIMIT_EXCEEDED,
                        f"The file is larger than {limits.max_source_bytes} bytes.",
                    )
                handle.write(chunk)
                digest.update(chunk)
        if length == 0:
            raise _reject(UNSUPPORTED_MEDIA, "The file is empty.")
        return length, digest.hexdigest()
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _positive_seconds(value: Any) -> Optional[Fraction]:
    """Return a finite positive duration in seconds, or None when absent."""
    if value is None:
        return None
    try:
        seconds = Fraction(Decimal(str(value).strip()))
    except (InvalidOperation, ValueError, ZeroDivisionError, ArithmeticError):
        return None
    return seconds if seconds > 0 else None


def _time_base(stream: Dict[str, Any]) -> Optional[Fraction]:
    raw = stream.get("time_base")
    if not isinstance(raw, str) or "/" not in raw:
        return None
    numerator, _, denominator = raw.partition("/")
    num, den = _as_int(numerator), _as_int(denominator)
    if not num or not den or num <= 0 or den <= 0:
        return None
    return Fraction(num, den)


def _stream_duration(stream: Dict[str, Any]) -> Optional[Fraction]:
    """Return a stream duration in seconds from ``duration_ts * time_base``."""
    time_base = _time_base(stream)
    ticks = _as_int(stream.get("duration_ts"))
    if time_base is not None and ticks is not None and ticks > 0:
        return ticks * time_base
    return None


def _rotation_is_zero(stream: Dict[str, Any]) -> bool:
    def is_zero(value: Any) -> bool:
        try:
            angle = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return False
        return angle.is_finite() and angle == 0

    side_data = stream.get("side_data_list")
    if side_data is not None:
        if not isinstance(side_data, list):
            return False
        for entry in side_data:
            if not isinstance(entry, dict):
                return False
            if str(entry.get("side_data_type", "")).lower() == "display matrix":
                return False
            if "rotation" in entry and not is_zero(entry["rotation"]):
                return False
    tags = stream.get("tags")
    if tags is not None:
        if not isinstance(tags, dict):
            return False
        if "rotate" in tags and not is_zero(tags["rotate"]):
            return False
    return True


def _check_video_stream(stream: Dict[str, Any], limits: Limits) -> None:
    if stream.get("codec_name") != ACCEPTED_VIDEO_CODEC:
        raise _reject(
            UNSUPPORTED_MEDIA,
            "Only H.264 video is supported in this release.",
        )
    if stream.get("pix_fmt") != ACCEPTED_PIX_FMT:
        raise _reject(
            UNSUPPORTED_MEDIA,
            "Only 8-bit 4:2:0 video is supported in this release.",
        )

    width, height = _as_int(stream.get("width")), _as_int(stream.get("height"))
    if not width or not height or width < 2 or height < 2:
        raise _reject(UNSUPPORTED_MEDIA, "The video dimensions are unknown.")
    if width > limits.max_width or height > limits.max_height:
        raise _reject(
            LIMIT_EXCEEDED,
            f"The video is larger than {limits.max_width}x{limits.max_height}.",
        )

    aspect = stream.get("sample_aspect_ratio")
    if aspect is not None and aspect not in SQUARE_ASPECT_RATIOS:
        raise _reject(UNSUPPORTED_MEDIA, "Only square pixels are supported.")
    display = stream.get("display_aspect_ratio")
    if display is not None:
        parts = str(display).split(":")
        numerator = _as_int(parts[0]) if len(parts) == 2 else None
        denominator = _as_int(parts[1]) if len(parts) == 2 else None
        if (not numerator or not denominator or numerator <= 0 or denominator <= 0
                or Fraction(numerator, denominator) != Fraction(width, height)):
            raise _reject(UNSUPPORTED_MEDIA, "Only square pixels are supported.")

    for field in ("color_transfer", "color_primaries", "color_space"):
        tag = stream.get(field)
        if tag is not None and tag != ACCEPTED_COLOR_TAG:
            raise _reject(
                UNSUPPORTED_MEDIA,
                "Only untagged or BT.709 standard dynamic range video is supported.",
            )

    if not _rotation_is_zero(stream):
        raise _reject(
            UNSUPPORTED_MEDIA,
            "Rotated video is not supported in this release.",
        )

    if _time_base(stream) is None:
        raise _reject(UNSUPPORTED_MEDIA, "The video time base is unknown.")


def _duration_us(document: Dict[str, Any], streams: List[Dict[str, Any]]) -> int:
    """Return the ceiling of the longest declared duration, in microseconds.

    WEB-ALPHA-02 takes the maximum of ``format.duration`` and every stream's
    ``duration_ts * time_base``, by exact rational arithmetic. Every included
    stream must declare a positive duration; a format duration that is present
    but unreadable is an unknown property and is rejected.
    """
    candidates: List[Fraction] = []

    container = document.get("format") or {}
    if "duration" in container:
        declared = _positive_seconds(container.get("duration"))
        if declared is None:
            raise _reject(
                UNSUPPORTED_MEDIA, "The declared media duration is unreadable."
            )
        candidates.append(declared)

    for stream in streams:
        duration = _stream_duration(stream)
        if duration is None:
            raise _reject(
                UNSUPPORTED_MEDIA,
                "A media stream does not declare a positive duration.",
            )
        candidates.append(duration)

    longest = max(candidates)
    return int(math.ceil(longest * 1_000_000))


def classify_probe(
    document: Dict[str, Any],
    *,
    filename: str,
    byte_length: int,
    limits: Limits = ALPHA_LIMITS,
) -> ProbeResult:
    """Judge one ffprobe document against WEB-ALPHA-02. Pure, no subprocess."""
    if Path(filename).suffix.lower() != ACCEPTED_SUFFIX:
        raise _reject(UNSUPPORTED_MEDIA, "Only .mp4 files are supported.")

    if byte_length <= 0:
        raise _reject(UNSUPPORTED_MEDIA, "The file is empty.")
    if byte_length > limits.max_source_bytes:
        raise _reject(
            LIMIT_EXCEEDED,
            f"The file is larger than {limits.max_source_bytes} bytes.",
        )

    container = str((document.get("format") or {}).get("format_name") or "")
    if ACCEPTED_FORMAT_TOKEN not in {part.strip() for part in container.split(",")}:
        raise _reject(UNSUPPORTED_MEDIA, "Only the MP4 container is supported.")

    streams = [s for s in (document.get("streams") or []) if isinstance(s, dict)]
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if len(video) != 1:
        raise _reject(
            UNSUPPORTED_MEDIA, "Exactly one video stream is supported."
        )
    if len(audio) > 1:
        raise _reject(UNSUPPORTED_MEDIA, "At most one audio stream is supported.")
    if len(video) + len(audio) != len(streams):
        raise _reject(
            UNSUPPORTED_MEDIA,
            "Only one video stream and an optional audio stream are supported.",
        )
    if audio and audio[0].get("codec_name") != ACCEPTED_AUDIO_CODEC:
        raise _reject(UNSUPPORTED_MEDIA, "Only AAC audio is supported.")

    _check_video_stream(video[0], limits)

    duration_us = _duration_us(document, streams)
    if duration_us > limits.max_duration_us:
        raise _reject(
            LIMIT_EXCEEDED,
            f"The clip is longer than {limits.max_duration_us // 1_000_000} seconds.",
        )

    time_base = _time_base(video[0])
    assert time_base is not None  # _check_video_stream rejected a missing one.
    return ProbeResult(
        container=container,
        video_codec=str(video[0].get("codec_name")),
        pix_fmt=str(video[0].get("pix_fmt")),
        width=int(_as_int(video[0].get("width"))),
        height=int(_as_int(video[0].get("height"))),
        duration_us=duration_us,
        time_base_num=time_base.numerator,
        time_base_den=time_base.denominator,
        byte_length=byte_length,
        has_audio=bool(audio),
        audio_codec=str(audio[0].get("codec_name")) if audio else None,
    )


def probe_asset(
    path: Path, tools: FfmpegTools, limits: Limits = ALPHA_LIMITS
) -> ProbeResult:
    """Probe one local file; raises MediaRejected when it is not eligible."""
    source = Path(path)
    if not source.is_file():
        raise _reject(UNSUPPORTED_MEDIA, "The file does not exist.")
    byte_length, digest = hash_source(source, limits)
    document = run_ffprobe(source, tools, limits)
    return replace(
        classify_probe(
            document, filename=source.name, byte_length=byte_length, limits=limits
        ),
        source_sha256=digest,
    )


__all__ = [
    "ACCEPTED_AUDIO_CODEC", "ACCEPTED_PIX_FMT", "ACCEPTED_SUFFIX",
    "ACCEPTED_VIDEO_CODEC", "FfmpegTools", "ProbeResult", "classify_probe",
    "copy_source_stream", "hash_source", "probe_asset", "resolve_tools",
    "run_ffprobe",
]
