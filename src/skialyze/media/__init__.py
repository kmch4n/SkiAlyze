"""Media layer for the Windows Web alpha (Task 1).

Contracts: WEB-ALPHA-02 and WEB-ALPHA-03 in
``docs/spec/web/alpha-implementation-contract.md``; matrix rows MEDIA-01 to
MEDIA-04. This package owns input eligibility, the probed duration, the
presentation-order decode policy and the frame map. It knows nothing about
SQLite, the workspace layout, jobs or the HTTP API: callers pass an output
directory and own where it lives.

Importing this package pulls in no heavy dependency; ``decode`` and
``frame_map`` import OpenCV and NumPy when they are imported themselves.
"""
from dataclasses import dataclass
from fractions import Fraction

#: Error codes from the OpenAPI ``ErrorCode`` enum that this layer raises.
UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
CORRUPT_MEDIA = "CORRUPT_MEDIA"
LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
MEDIA_TIMEOUT = "MEDIA_TIMEOUT"


class MediaError(RuntimeError):
    """Base class for media-layer failures."""


class MediaToolsUnavailable(MediaError):
    """FFmpeg or ffprobe could not be resolved or did not report a version."""


class MediaRejected(MediaError):
    """An input is not acceptable, carrying its OpenAPI error code.

    ``message`` is already sanitized for a user-visible error envelope: it
    never contains an absolute path or a subprocess trace.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class MediaTimeout(MediaRejected):
    """FFmpeg or ffprobe exceeded its elapsed or inactivity limit (#65).

    Not a verdict on the file: a slow disk can expire a limit on a valid clip.
    """

    def __init__(self, message: str) -> None:
        super().__init__(MEDIA_TIMEOUT, message)


@dataclass(frozen=True)
class Limits:
    """Design bounds from WEB-ALPHA-02; not measured capacity claims."""

    max_source_bytes: int = 512 * 1024 * 1024
    max_duration_us: int = 300_000_000
    max_width: int = 3840
    max_height: int = 2160
    #: Shortest permitted interval between adjacent source timestamps.
    min_frame_interval: Fraction = Fraction(1, 60)
    max_frames: int = 9_000
    #: Sum of decoded source width x height over every frame.
    max_total_pixels: int = 20_000_000_000
    min_free_bytes_to_start: int = 5 * 1024 ** 3
    min_free_bytes_to_continue: int = 2 * 1024 ** 3
    #: Elapsed-time limit of the ``ffmpeg -version`` check, in seconds.
    version_timeout_s: float = 30
    #: Elapsed-time limit of the metadata probe, in seconds.
    probe_timeout_s: float = 60
    #: Longest wait for the next frame (or the exit after the last one) from
    #: frame enumeration and the decode pass, in seconds.
    stream_inactivity_timeout_s: float = 120


ALPHA_LIMITS = Limits()


__all__ = [
    "ALPHA_LIMITS",
    "CORRUPT_MEDIA",
    "LIMIT_EXCEEDED",
    "Limits",
    "MediaError",
    "MediaRejected",
    "MEDIA_TIMEOUT",
    "MediaTimeout",
    "MediaToolsUnavailable",
    "UNSUPPORTED_MEDIA",
]
