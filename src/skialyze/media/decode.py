"""Decode policy version 1 (MEDIA-03).

One FFmpeg pass decodes the source in presentation order with no rate
conversion, duplication or dropping, scales it to the canonical size and
emits ``bgr24``, which is encoded to the JPEGs that both the model and the
review UI later read. ``ffprobe`` and ``showinfo`` timestamps must agree.
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from . import (
    ALPHA_LIMITS,
    CORRUPT_MEDIA,
    LIMIT_EXCEEDED,
    Limits,
    MediaRejected,
    MediaTimeout,
)
from .frame_map import (
    FRAME_MAP_FILENAME,
    FRAMES_DIRNAME,
    INT64_MAX,
    INT64_MIN,
    FrameMapRow,
    jpeg_relpath,
    validate_frame_map,
    write_frame_map,
)
from .probe import FfmpegTools, ProbeResult

#: Decode policy identifier; OpenAPI fixes RunManifest.decode_policy_version.
DECODE_POLICY_VERSION = "1"
#: Canonical bound applied before any scaling decision.
CANONICAL_MAX_WIDTH = 1920
CANONICAL_MAX_HEIGHT = 1080
#: Smallest canonical edge the policy allows.
MIN_CANONICAL_EDGE = 2
JPEG_QUALITY = 90

_SHOWINFO_RE = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\b")


@dataclass(frozen=True)
class CanonicalSize:
    """Canonical frame size and the exact source-to-canonical scales."""

    width: int
    height: int
    scale_x: Fraction
    scale_y: Fraction

    @property
    def scale_filter(self) -> str:
        """Return the FFmpeg filter string recorded with the preparation."""
        return f"scale={self.width}:{self.height}:flags=bicubic"


@dataclass(frozen=True)
class PreparationResult:
    """Everything a caller needs to publish one immutable preparation."""

    policy_version: str
    source_width: int
    source_height: int
    canonical_width: int
    canonical_height: int
    scale_x: Fraction
    scale_y: Fraction
    scale_filter: str
    frame_count: int
    duration_us: int
    rows: List[FrameMapRow]
    frame_map_relpath: str
    frame_map_sha256: str


def _fits_int64(value: int) -> bool:
    """Return True when ``value`` is a signed 64-bit integer (#66)."""
    return INT64_MIN <= value <= INT64_MAX


def _even_floor(value: Fraction) -> int:
    return int(math.floor(value)) // 2 * 2


def canonical_size(width: int, height: int) -> CanonicalSize:
    """Return the canonical size for a source frame.

    ``scale = min(1, 1920/width, 1080/height)``; each scaled edge is floored
    to an even integer with a minimum of two, and the source is never
    upscaled. The returned scales are the achieved rational ratios, which is
    what later maps source geometry onto canonical pixels.
    """
    if width < 2 or height < 2:
        raise ValueError("Source dimensions must be at least 2x2")
    scale = min(
        Fraction(1),
        Fraction(CANONICAL_MAX_WIDTH, width),
        Fraction(CANONICAL_MAX_HEIGHT, height),
    )
    canonical_width = max(MIN_CANONICAL_EDGE, _even_floor(width * scale))
    canonical_height = max(MIN_CANONICAL_EDGE, _even_floor(height * scale))
    return CanonicalSize(
        width=canonical_width,
        height=canonical_height,
        scale_x=Fraction(canonical_width, width),
        scale_y=Fraction(canonical_height, height),
    )


def relative_timestamps_us(
    pts_list: Sequence[int], time_base: Fraction
) -> List[int]:
    """Return ``floor((pts - first_pts) * num * 1e6 / den)`` for each frame."""
    if not pts_list:
        return []
    first = pts_list[0]
    return [
        int(math.floor((pts - first) * time_base * 1_000_000))
        for pts in pts_list
    ]


def check_pixel_budget(
    frame_count: int, width: int, height: int, limits: Limits = ALPHA_LIMITS
) -> None:
    """Reject a source whose decoded pixel total exceeds the alpha budget."""
    total = frame_count * width * height
    if total > limits.max_total_pixels:
        raise MediaRejected(
            LIMIT_EXCEEDED,
            f"The clip decodes more than {limits.max_total_pixels} pixels.",
        )


def validate_timeline(
    pts_list: Sequence[int],
    time_base: Fraction,
    duration_us: int,
    limits: Limits = ALPHA_LIMITS,
) -> List[int]:
    """Validate the presentation timeline and return relative timestamps.

    Adjacent intervals are compared as exact rationals against the limit, so
    average frame rate never takes part in the decision.
    """
    if not pts_list:
        raise MediaRejected(CORRUPT_MEDIA, "The clip decodes no frames.")
    if len(pts_list) > limits.max_frames:
        raise MediaRejected(
            LIMIT_EXCEEDED,
            f"The clip has more than {limits.max_frames} frames.",
        )
    if any(not _fits_int64(pts) for pts in pts_list):
        raise MediaRejected(
            CORRUPT_MEDIA, "A presentation timestamp overflows 64 bits."
        )

    for previous, current in zip(pts_list, pts_list[1:]):
        if current <= previous:
            raise MediaRejected(
                CORRUPT_MEDIA,
                "The presentation timestamps repeat or move backwards.",
            )
        if (current - previous) * time_base < limits.min_frame_interval:
            raise MediaRejected(
                CORRUPT_MEDIA,
                "The source frame interval is faster than 60 frames per second.",
            )

    timestamps = relative_timestamps_us(pts_list, time_base)
    if any(not _fits_int64(stamp) for stamp in timestamps):
        raise MediaRejected(
            CORRUPT_MEDIA, "A relative timestamp overflows 64 bits."
        )
    for previous, current in zip(timestamps, timestamps[1:]):
        if current <= previous:
            raise MediaRejected(
                CORRUPT_MEDIA, "The relative timestamps do not increase."
            )
    if timestamps[-1] > duration_us:
        raise MediaRejected(
            CORRUPT_MEDIA,
            "The last frame lies beyond the declared media duration.",
        )
    return timestamps


class _InactivityWatchdog:
    """Kill a child that leaves a read waiting longer than ``limit`` seconds.

    The clock runs only between :meth:`arm` and :meth:`disarm`, that is while
    the media layer waits for the child's next frame, so time spent encoding
    and writing frames does not count, and each frame restarts it (#65).
    """

    def __init__(self, process: subprocess.Popen, limit: float, stage: str) -> None:
        self._process = process
        self.limit = limit
        self._stage = stage
        self._lock = threading.Lock()
        self._deadline: Optional[float] = None
        self._stopped = threading.Event()
        self.expired = False
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def arm(self) -> None:
        with self._lock:
            self._deadline = time.monotonic() + self.limit

    def disarm(self) -> None:
        with self._lock:
            self._deadline = None

    def _watch(self) -> None:
        interval = min(0.5, self.limit / 5)
        while not self._stopped.wait(interval):
            with self._lock:
                late = self._deadline is not None and time.monotonic() > self._deadline
            if late:
                self.expired = True
                if self._process.poll() is None:
                    self._process.kill()
                return

    def stop(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=5)

    def timeout(self) -> MediaTimeout:
        return MediaTimeout(
            f"The {self._stage} made no progress for {self.limit:g} s."
        )

    def wait(self) -> int:
        """Wait for the child to exit after its output ended, within ``limit``."""
        try:
            return self._process.wait(timeout=self.limit)
        except subprocess.TimeoutExpired:
            self.expired = True
            self._process.kill()
            self._process.wait()
            raise self.timeout() from None


def source_frame_pts(
    path: Path, tools: FfmpegTools, limits: Limits = ALPHA_LIMITS
) -> List[int]:
    """Stream each best-effort PTS and stop before storing an excess frame.

    A wait longer than ``limits.stream_inactivity_timeout_s`` for the next
    line, or for the exit after the last one, is ``MEDIA_TIMEOUT`` (#65).
    """
    process = subprocess.Popen(
        [
            tools.ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_entries", "frame=best_effort_timestamp",
            "-of", "csv=p=0", str(path),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    assert process.stdout is not None
    watchdog = _InactivityWatchdog(
        process, limits.stream_inactivity_timeout_s, "frame inspection"
    )
    lines = iter(process.stdout)
    timestamps: List[int] = []
    try:
        while True:
            watchdog.arm()
            line = next(lines, None)
            watchdog.disarm()
            if watchdog.expired:
                raise watchdog.timeout()
            if line is None:
                break
            # The CSV writer can append first-frame H.264 side-data after a
            # comma even when only the frame PTS was requested.
            value = line.partition(",")[0].strip()
            if re.fullmatch(r"-?\d{1,19}", value) is None:
                raise MediaRejected(
                    CORRUPT_MEDIA,
                    "A frame does not declare a valid presentation timestamp.",
                )
            pts = int(value)
            if not _fits_int64(pts):
                raise MediaRejected(
                    CORRUPT_MEDIA, "A presentation timestamp overflows 64 bits."
                )
            timestamps.append(pts)
            if len(timestamps) > limits.max_frames:
                raise MediaRejected(
                    LIMIT_EXCEEDED,
                    f"The clip has more than {limits.max_frames} frames.",
                )
        if watchdog.wait() != 0:
            raise MediaRejected(CORRUPT_MEDIA, "The clip's frames could not be read.")
        return timestamps
    except BaseException as exc:
        if process.poll() is None:
            process.kill()
        process.wait()
        if watchdog.expired and not isinstance(exc, MediaTimeout):
            raise watchdog.timeout() from exc
        raise
    finally:
        watchdog.stop()
        process.stdout.close()


def _read_exactly(stream, size: int) -> Optional[bytes]:
    """Read exactly ``size`` bytes, or return None at a clean end of stream."""
    chunks: List[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None if not chunks else b"".join(chunks)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class _DecodeSession:
    """One FFmpeg decode pass whose frames are consumed as they arrive.

    Frames are never accumulated: at 1080p a single frame is about 6 MB, so
    holding the alpha's 9,000-frame maximum would need tens of gigabytes.
    The caller encodes and writes each frame before the next is read, which
    keeps peak memory at roughly one frame.

    ``showinfo`` writes to stderr while pixels stream on stdout, so stderr is
    drained on its own thread; reading both from one thread deadlocks once a
    pipe buffer fills.

    ``-copyts`` keeps the input timestamps. Without it FFmpeg subtracts the
    file's start time, so ``showinfo`` would report rebased PTS that never
    match ffprobe's ``best_effort_timestamp`` for a clip that does not start
    at zero (#61).
    """

    def __init__(self, source: Path, tools: FfmpegTools, size: CanonicalSize,
                 inactivity_timeout_s: float = ALPHA_LIMITS.stream_inactivity_timeout_s,
                 ) -> None:
        self._size = size
        self._frame_bytes = size.width * size.height * 3
        self._stderr_chunks: List[bytes] = []
        self._process = subprocess.Popen(
            [
                tools.ffmpeg, "-hide_banner", "-loglevel", "info", "-nostdin",
                "-copyts", "-i", str(source),
                "-vf", f"{size.scale_filter},showinfo",
                "-fps_mode", "passthrough", "-an", "-sn", "-dn",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        reader: Optional[threading.Thread] = None
        try:
            assert self._process.stdout is not None
            assert self._process.stderr is not None
            reader = threading.Thread(target=self._drain, daemon=True)
            self._reader = reader
            reader.start()
            self._watchdog = _InactivityWatchdog(
                self._process, inactivity_timeout_s, "decoder"
            )
        except BaseException as primary:
            self._discard_failed_setup(reader, primary)
            raise

    def _discard_failed_setup(
        self, reader: Optional[threading.Thread], primary: BaseException
    ) -> None:
        """Release post-launch resources even if the constructor cannot return."""
        process = self._process

        def attempt(action: Callable[[], object]) -> None:
            try:
                action()
            except BaseException as secondary:
                primary.add_note(
                    f"Decoder setup cleanup failed ({type(secondary).__name__})."
                )

        if process.poll() is None:
            attempt(process.kill)
        attempt(lambda: process.wait(timeout=5))
        if process.stdout is not None:
            attempt(process.stdout.close)
        if reader is not None and reader.ident is not None:
            attempt(lambda: reader.join(timeout=5))
        if process.stderr is not None and (reader is None or not reader.is_alive()):
            attempt(process.stderr.close)

    def _drain(self) -> None:
        for line in iter(self._process.stderr.readline, b""):
            self._stderr_chunks.append(line)

    def frames(self):
        """Yield each decoded frame as a ``(height, width, 3)`` BGR array."""
        while True:
            self._watchdog.arm()
            payload = _read_exactly(self._process.stdout, self._frame_bytes)
            self._watchdog.disarm()
            if self._watchdog.expired:
                raise self._watchdog.timeout()
            if payload is None:
                return
            if len(payload) != self._frame_bytes:
                raise MediaRejected(
                    CORRUPT_MEDIA, "The decoder produced a truncated frame."
                )
            yield np.frombuffer(payload, dtype=np.uint8).reshape(
                self._size.height, self._size.width, 3
            )

    def finish(self) -> List[int]:
        """Close the pass and return the ``showinfo`` presentation timestamps."""
        self._process.stdout.close()
        try:
            returncode = self._watchdog.wait()
        finally:
            self._watchdog.stop()
        self._reader.join(timeout=10)
        self._process.stderr.close()
        stderr_text = b"".join(self._stderr_chunks).decode("utf-8", "replace")
        if returncode != 0:
            raise MediaRejected(CORRUPT_MEDIA, "The clip could not be decoded.")
        return [int(m.group(2)) for m in _SHOWINFO_RE.finditer(stderr_text)]

    def abort(self) -> None:
        """Stop the pass without inspecting its result.

        stderr is closed only after the drain thread has exited: closing it
        while ``_drain`` is inside ``readline`` raises in that thread (#55).
        """
        self._watchdog.stop()
        if self._process.poll() is None:
            self._process.kill()
        stdout = self._process.stdout
        if stdout is not None and not stdout.closed:
            stdout.close()
        self._process.wait()
        self._reader.join(timeout=10)
        stderr = self._process.stderr
        if stderr is not None and not stderr.closed and not self._reader.is_alive():
            stderr.close()


def decode_preparation(
    source: Path,
    probe: ProbeResult,
    tools: FfmpegTools,
    out_dir: Path,
    limits: Limits = ALPHA_LIMITS,
) -> PreparationResult:
    """Decode ``source`` into an immutable preparation under ``out_dir``."""
    source_path = Path(source)
    directory = Path(out_dir)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("A media preparation requires an empty staging directory.")

    pixel_frame_limit = limits.max_total_pixels // (probe.width * probe.height)
    inspection_limits = replace(
        limits, max_frames=min(limits.max_frames, pixel_frame_limit)
    )
    pts_list = source_frame_pts(source_path, tools, inspection_limits)
    time_base = probe.time_base
    timestamps = validate_timeline(pts_list, time_base, probe.duration_us, limits)
    check_pixel_budget(len(pts_list), probe.width, probe.height, limits)

    size = canonical_size(probe.width, probe.height)
    frames_dir = directory / FRAMES_DIRNAME
    # Directories this call creates, deepest first, so a rejection can
    # remove them again and leave the staging area as it found it (#66).
    created_dirs: List[Path] = []
    candidate = frames_dir
    while not candidate.exists():
        created_dirs.append(candidate)
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    rows: List[FrameMapRow] = []
    written_paths: List[Path] = []

    def discard_staged_files(primary: BaseException) -> None:
        for path in written_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                primary.add_note(
                    f"Staged media file removal failed ({type(cleanup_error).__name__})."
                )
        for created in created_dirs:
            try:
                created.rmdir()
            except FileNotFoundError:
                continue
            except OSError as cleanup_error:
                primary.add_note(
                    f"Staged media directory removal failed ({type(cleanup_error).__name__})."
                )
                break

    session: Optional[_DecodeSession] = None
    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
        session = _DecodeSession(source_path, tools, size,
                                 limits.stream_inactivity_timeout_s)
        for index, image in enumerate(session.frames()):
            if index >= len(pts_list):
                raise MediaRejected(
                    CORRUPT_MEDIA,
                    "The decoder produced more frames than the inspector found.",
                )
            encoded, buffer = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if not encoded:
                raise MediaRejected(
                    CORRUPT_MEDIA, "A decoded frame could not be stored."
                )
            jpeg = buffer.tobytes()
            relpath = jpeg_relpath(index)
            jpeg_path = directory / relpath
            written_paths.append(jpeg_path)
            jpeg_path.write_bytes(jpeg)
            rows.append(
                FrameMapRow(
                    frame_index=index,
                    source_pts=int(pts_list[index]),
                    time_base_num=time_base.numerator,
                    time_base_den=time_base.denominator,
                    timestamp_us=timestamps[index],
                    canonical_width=size.width,
                    canonical_height=size.height,
                    jpeg_relpath=relpath,
                    jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
                    jpeg_byte_length=len(jpeg),
                )
            )

        showinfo_pts = session.finish()

        if len(rows) != len(pts_list):
            raise MediaRejected(
                CORRUPT_MEDIA,
                "The decoded frame count does not match the inspected frame count.",
            )
        if showinfo_pts != list(pts_list):
            raise MediaRejected(
                CORRUPT_MEDIA,
                "The decoder and the inspector disagree about presentation timestamps.",
            )

        validate_frame_map(
            rows, directory,
            expected_size=(size.width, size.height),
            expected_count=len(pts_list),
        )
        frame_map_path = directory / FRAME_MAP_FILENAME
        written_paths.append(frame_map_path)
        frame_map_sha256 = write_frame_map(rows, frame_map_path)

        return PreparationResult(
            policy_version=DECODE_POLICY_VERSION,
            source_width=probe.width,
            source_height=probe.height,
            canonical_width=size.width,
            canonical_height=size.height,
            scale_x=size.scale_x,
            scale_y=size.scale_y,
            scale_filter=size.scale_filter,
            frame_count=len(rows),
            duration_us=probe.duration_us,
            rows=rows,
            frame_map_relpath=FRAME_MAP_FILENAME,
            frame_map_sha256=frame_map_sha256,
        )
    except BaseException as primary:
        try:
            if session is not None:
                session.abort()
        except BaseException as abort_error:
            primary.add_note(f"Decoder abort failed ({type(abort_error).__name__}).")
        finally:
            discard_staged_files(primary)
        raise


__all__ = [
    "CANONICAL_MAX_HEIGHT", "CANONICAL_MAX_WIDTH", "CanonicalSize",
    "DECODE_POLICY_VERSION", "JPEG_QUALITY", "PreparationResult",
    "canonical_size", "check_pixel_budget", "decode_preparation",
    "relative_timestamps_us", "source_frame_pts", "validate_timeline",
]
