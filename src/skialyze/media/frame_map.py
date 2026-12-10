"""The immutable frame map of one media preparation (MEDIA-04).

Rows match the OpenAPI ``FrameMapRow`` field for field. Nothing here decides
where a preparation lives; the caller supplies the directory.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import CORRUPT_MEDIA, MediaRejected

#: Names inside a preparation directory.
FRAME_MAP_FILENAME = "frame-map.jsonl"
FRAMES_DIRNAME = "frames"

#: Signed 64-bit bounds; JSON and SQLite consumers cannot hold wider PTS (#66).
INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1

#: Field order of the OpenAPI FrameMapRow schema.
FIELD_ORDER = (
    "frame_index", "source_pts", "time_base_num", "time_base_den",
    "timestamp_us", "canonical_width", "canonical_height", "jpeg_relpath",
    "jpeg_sha256", "jpeg_byte_length",
)

_INTEGER_MINIMUMS = {
    "frame_index": 0, "time_base_num": 1, "time_base_den": 1,
    "timestamp_us": 0, "canonical_width": 2, "canonical_height": 2,
    "jpeg_byte_length": 1,
}


def _validate_row_schema(row: "FrameMapRow") -> None:
    """Reject values outside the OpenAPI FrameMapRow schema."""
    if not isinstance(row, FrameMapRow):
        raise MediaRejected(CORRUPT_MEDIA, "A frame map row does not match the schema.")
    for name in (*_INTEGER_MINIMUMS, "source_pts"):
        value = getattr(row, name)
        if type(value) is not int or not INT64_MIN <= value <= INT64_MAX or (
            name in _INTEGER_MINIMUMS and value < _INTEGER_MINIMUMS[name]
        ):
            raise MediaRejected(CORRUPT_MEDIA, "A frame map row does not match the schema.")
    if (
        type(row.jpeg_relpath) is not str or not row.jpeg_relpath
        or type(row.jpeg_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", row.jpeg_sha256) is None
    ):
        raise MediaRejected(CORRUPT_MEDIA, "A frame map row does not match the schema.")


@dataclass(frozen=True)
class FrameMapRow:
    """One presentation-order frame, exactly as the API serialises it."""

    frame_index: int
    source_pts: int
    time_base_num: int
    time_base_den: int
    timestamp_us: int
    canonical_width: int
    canonical_height: int
    jpeg_relpath: str
    jpeg_sha256: str
    jpeg_byte_length: int

    def to_json_dict(self) -> dict:
        """Return the row in the schema's field order."""
        values = asdict(self)
        return {name: values[name] for name in FIELD_ORDER}

    @classmethod
    def from_json_dict(cls, payload: dict) -> "FrameMapRow":
        """Build a row from one parsed JSONL line, rejecting unknown fields."""
        if not isinstance(payload, dict) or set(payload) != set(FIELD_ORDER):
            raise MediaRejected(
                CORRUPT_MEDIA, "A frame map row does not match the schema."
            )
        row = cls(**payload)
        _validate_row_schema(row)
        return row


def jpeg_relpath(frame_index: int) -> str:
    """Return the preparation-relative JPEG path for one frame index."""
    return f"{FRAMES_DIRNAME}/{frame_index:06d}.jpg"


def write_frame_map(rows: Sequence[FrameMapRow], path: Path) -> str:
    """Write ``rows`` as UTF-8 JSON Lines and return the file's SHA-256."""
    payload = "".join(
        json.dumps(row.to_json_dict(), ensure_ascii=False,
                   allow_nan=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_frame_map(path: Path) -> List[FrameMapRow]:
    """Read a frame map written by :func:`write_frame_map`."""
    rows: List[FrameMapRow] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise MediaRejected(CORRUPT_MEDIA, "The frame map is not UTF-8.") from exc
    for line in lines:
        if not line.strip():
            raise MediaRejected(
                CORRUPT_MEDIA, "The frame map contains an empty row."
            )
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MediaRejected(
                CORRUPT_MEDIA, "The frame map could not be read."
            ) from exc
        rows.append(FrameMapRow.from_json_dict(payload))
    return rows


def validate_frame_map(
    rows: Sequence[FrameMapRow],
    directory: Path,
    *,
    expected_size: Optional[Tuple[int, int]] = None,
    expected_count: Optional[int] = None,
) -> None:
    """Check a preparation before it may be published.

    Verifies index continuity from zero, the row count, strictly increasing
    relative timestamps, every JPEG's SHA-256 and byte length, and that each
    stored image really decodes at the canonical size.
    """
    base = Path(directory)
    if not rows:
        raise MediaRejected(CORRUPT_MEDIA, "The preparation has no frames.")
    if expected_count is not None and len(rows) != expected_count:
        raise MediaRejected(
            CORRUPT_MEDIA, "The frame map does not match the decoded frame count."
        )

    previous_timestamp = -1
    resolved_base = base.resolve()
    for position, row in enumerate(rows):
        _validate_row_schema(row)
        if position == 0 and row.timestamp_us != 0:
            raise MediaRejected(
                CORRUPT_MEDIA, "The frame map must start at timestamp zero."
            )
        if row.frame_index != position:
            raise MediaRejected(
                CORRUPT_MEDIA, "The frame map indices are not contiguous from zero."
            )
        if row.timestamp_us <= previous_timestamp:
            raise MediaRejected(
                CORRUPT_MEDIA, "The frame map timestamps do not increase."
            )
        previous_timestamp = row.timestamp_us

        if expected_size is not None and (
            (row.canonical_width, row.canonical_height) != expected_size
        ):
            raise MediaRejected(
                CORRUPT_MEDIA, "A frame map row has unexpected canonical dimensions."
            )

        if row.jpeg_relpath != jpeg_relpath(position):
            raise MediaRejected(
                CORRUPT_MEDIA, "A frame map row has an unexpected JPEG path."
            )
        target = base / row.jpeg_relpath
        if not target.resolve().is_relative_to(resolved_base):
            raise MediaRejected(
                CORRUPT_MEDIA, "A preparation frame escapes its directory."
            )
        if not target.is_file():
            raise MediaRejected(CORRUPT_MEDIA, "A preparation frame is missing.")
        payload = target.read_bytes()
        if len(payload) != row.jpeg_byte_length:
            raise MediaRejected(
                CORRUPT_MEDIA, "A preparation frame has an unexpected size."
            )
        if hashlib.sha256(payload).hexdigest() != row.jpeg_sha256:
            raise MediaRejected(
                CORRUPT_MEDIA, "A preparation frame does not match its digest."
            )

        # Decode the bytes already read: cv2.imread fails on non-ASCII
        # Windows paths (#59).
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise MediaRejected(CORRUPT_MEDIA, "A preparation frame cannot be decoded.")
        if (image.shape[1], image.shape[0]) != (
            row.canonical_width, row.canonical_height
        ):
            raise MediaRejected(
                CORRUPT_MEDIA, "A preparation frame has unexpected dimensions."
            )


__all__ = [
    "FIELD_ORDER", "FRAMES_DIRNAME", "FRAME_MAP_FILENAME", "FrameMapRow",
    "INT64_MAX", "INT64_MIN", "jpeg_relpath", "read_frame_map",
    "validate_frame_map", "write_frame_map",
]
