"""Records, ski tracks, overlay drawing and sidecars of two-pass video runs.

Contracts: docs/spec/video-processing.md §8 (VID-09),
docs/spec/ski-trajectory.md §5-§7 (SKI-04, SKI-05).

Pass 1 keeps one small ``FrameRecord`` per decoded frame. Between the
passes ``SkiTracks`` smooths each ski's tracked points in the camera
reference frame. Pass 2 draws the trails, ski lines and points from them,
builds the panoramas and finally writes ``ski_trajectory.json``.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._logging import SuppressStderr
from .camera_motion import project, project_many, segment_lengths
from .image_io import write_image
from .ski_tracking import SkiObservation
from .trajectory_smoothing import SmoothPiece, smooth_trajectory
from .video_render import clip_bbox_to_source

with SuppressStderr():
    import cv2

BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]
Mapper = Callable[[np.ndarray], np.ndarray]  # (N, 2) source px -> (N, 2) output px

SIDES = ("left", "right")
#: BGR. Left ski amber, right ski blue (ski-trajectory.md §5).
SIDE_COLORS = {"left": (0, 170, 255), "right": (255, 140, 30)}
TRAIL_ALPHA = 0.55
SUBPIXEL_SHIFT = 4  # cv2 fixed-point bits: draw at 1/16 px
PORTRAIT_THICKNESS = 2
PANORAMA_EVERY = 6
PANORAMA_MIN_FRAMES = 30
PANORAMA_WORK_WIDTH = 960
PANORAMA_MAX_SIDE = 4000
PANORAMA_TRAIL_ALPHA = 0.8
PANORAMA_TRAIL_THICKNESS = 2
SCHEMA_VERSION = 1

#: Pose entry keys kept in a record; meshes and other payloads are dropped.
ENTRY_KEYS = ("landmarks", "bbox", "detection_bbox", "topology",
              "torso_center", "shoulder_center", "hip_center")


def slim_entry(entry: Optional[dict]) -> Optional[dict]:
    """Copy of a pose entry without heavy backend payloads (VID-09)."""
    if entry is None:
        return None
    return {key: entry[key] for key in ENTRY_KEYS if key in entry}


@dataclass
class FrameRecord:
    """Everything pass 2 needs to render one frame."""

    frame: int                       # one-based, like ``current_frame``
    target_bbox: Optional[BBox]
    target_matched: bool
    identity: Optional[str]
    entry: Optional[dict]
    analysis: Optional[dict]
    segment: int = 0
    camera_ok: bool = False
    h_to_ref: np.ndarray = field(default_factory=lambda: np.eye(3))
    ski: Optional[SkiObservation] = None


def overlay_thickness(output_width: int, portrait: bool) -> int:
    """Trail width unit ``t`` (ski-trajectory.md §5)."""
    if portrait:
        return PORTRAIT_THICKNESS
    return max(1, int(round(output_width / 1280)))


# -- smoothing -----------------------------------------------------------------

TrackKey = Tuple[int, Optional[str]]


class SkiTracks:
    """Smoothed per-ski tracks of a whole clip (ski-trajectory.md §5)."""

    def __init__(self, records: Sequence[FrameRecord], fps: float, smooth_sec: float) -> None:
        samples: Dict[Tuple[TrackKey, str], list] = {}
        for record in records:
            if record.ski is None:
                continue
            for side in SIDES:
                point = getattr(record.ski, side)
                if point is not None:
                    samples.setdefault(((record.segment, record.identity), side), []).append(
                        (record.frame, *project(record.h_to_ref, point)))
        self.pieces: Dict[Tuple[TrackKey, str], List[SmoothPiece]] = {
            key: smooth_trajectory(values, fps, smooth_sec=smooth_sec)
            for key, values in samples.items()
        }
        self._at_frame: Dict[Tuple[TrackKey, str], Dict[int, Point]] = {}
        for key, pieces in self.pieces.items():
            lookup = self._at_frame.setdefault(key, {})
            for piece in pieces:
                for t, xy in zip(piece.t_frames, piece.xy_frames):
                    lookup[int(t)] = (float(xy[0]), float(xy[1]))

    def smoothed(self, record: FrameRecord, side: str) -> Optional[Point]:
        """Smoothed point of a frame in its own source pixels, if kept."""
        ref = self._at_frame.get(((record.segment, record.identity), side), {}).get(record.frame)
        if ref is None:
            return None
        return project(np.linalg.inv(record.h_to_ref), ref)

    def trails(self, record: FrameRecord) -> Dict[str, List[np.ndarray]]:
        """Each side's curves up to this frame, in this frame's source pixels."""
        ref_to_cur = np.linalg.inv(record.h_to_ref)
        out: Dict[str, List[np.ndarray]] = {side: [] for side in SIDES}
        for side in SIDES:
            for piece in self.pieces.get(((record.segment, record.identity), side), []):
                upto = piece.xy[piece.t <= record.frame]
                if len(upto) >= 2:
                    out[side].append(project_many(ref_to_cur, upto))
        return out

    def segment_curves(self, segment: int) -> List[Tuple[str, np.ndarray]]:
        """Every complete curve of a segment, in reference pixels."""
        return [(side, piece.xy) for (key, side), pieces in self.pieces.items()
                if key[0] == segment for piece in pieces]

    def outliers(self) -> int:
        """Samples removed by the Hampel filter over every track."""
        return sum(p.n_outliers for pieces in self.pieces.values() for p in pieces)


# -- drawing ---------------------------------------------------------------------

def _fx(p: np.ndarray) -> Tuple[int, int]:
    """Fixed-point pixel coordinates for ``shift=SUBPIXEL_SHIFT`` drawing."""
    return int(round(p[0] * (1 << SUBPIXEL_SHIFT))), int(round(p[1] * (1 << SUBPIXEL_SHIFT)))


def draw_polyline_alpha(img: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int],
                        thickness: int,
                        alpha: float) -> None:
    """Anti-aliased, sub-pixel polyline blended into ``img`` in place."""
    pts = np.asarray(pts, float)
    if len(pts) < 2 or not np.all(np.isfinite(pts)):
        return
    pad = thickness + 2
    height, width = img.shape[:2]
    x0 = max(int(np.floor(pts[:, 0].min())) - pad, 0)
    y0 = max(int(np.floor(pts[:, 1].min())) - pad, 0)
    x1 = min(int(np.ceil(pts[:, 0].max())) + pad, width)
    y1 = min(int(np.ceil(pts[:, 1].max())) + pad, height)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    over = roi.copy()
    fixed = np.round((pts - [x0, y0]) * (1 << SUBPIXEL_SHIFT)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(over, [fixed], False, color, thickness, cv2.LINE_AA, shift=SUBPIXEL_SHIFT)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, dst=roi)


def draw_trails(out: np.ndarray, trails: Dict[str, List[np.ndarray]], mapper: Mapper,
                thickness: int) -> None:
    """Trails under the body overlay (ski-trajectory.md §5 order)."""
    for side in SIDES:
        for curve in trails.get(side, []):
            draw_polyline_alpha(out, mapper(curve), SIDE_COLORS[side], thickness, TRAIL_ALPHA)


def draw_ski_lines(out: np.ndarray, observation: Optional[SkiObservation], mapper: Mapper,
                   thickness: int) -> None:
    """Separated ski lines; a shared ``both`` line is never drawn."""
    if observation is None:
        return
    for line in observation.lines:
        if line.side not in SIDE_COLORS:
            continue
        q = mapper(np.array([line.p1, line.p2], float))
        if not np.all(np.isfinite(q)):
            continue
        cv2.line(out, _fx(q[0]), _fx(q[1]), SIDE_COLORS[line.side], 2 * thickness,
                 cv2.LINE_AA, shift=SUBPIXEL_SHIFT)


def draw_ski_points(out: np.ndarray, points: Dict[str, Optional[Point]], mapper: Mapper,
                    thickness: int) -> None:
    """The current smoothed point of each ski."""
    for side in SIDES:
        point = points.get(side)
        if point is None:
            continue
        q = mapper(np.array([point], float))[0]
        if not np.all(np.isfinite(q)):
            continue
        cv2.circle(out, _fx(q), 2 * thickness * (1 << SUBPIXEL_SHIFT), SIDE_COLORS[side], -1,
                   cv2.LINE_AA, shift=SUBPIXEL_SHIFT)


@dataclass
class SkiLayer:
    """The ski overlay of one output frame (ski-trajectory.md §5)."""

    trails: Dict[str, List[np.ndarray]]
    observation: Optional[SkiObservation]
    points: Dict[str, Optional[Point]]
    thickness: int
    show_trails: bool = True
    show_lines: bool = True

    @classmethod
    def for_record(cls, tracks: "SkiTracks", record: FrameRecord, thickness: int,
                   show_trails: bool = True, show_lines: bool = True) -> "SkiLayer":
        trails = tracks.trails(record) if show_trails else {}
        points = {side: tracks.smoothed(record, side) for side in SIDES} if show_trails else {}
        return cls(trails, record.ski, points, thickness, show_trails, show_lines)

    def draw_under(self, out: np.ndarray, mapper: Mapper) -> None:
        """Trails, drawn before the box and skeleton."""
        if self.show_trails:
            draw_trails(out, self.trails, mapper, self.thickness)

    def draw_over(self, out: np.ndarray, mapper: Mapper) -> None:
        """Ski lines and current points, drawn after the skeleton."""
        if self.show_lines:
            draw_ski_lines(out, self.observation, mapper, self.thickness)
        if self.show_trails:
            draw_ski_points(out, self.points, mapper, self.thickness)


# -- panoramas -----------------------------------------------------------------

class PanoramaBuilder:
    """Builds one camera-compensated still per long segment during pass 2.

    Canvas bounds are known from pass 1, so only the current segment's
    canvas is held in memory. Write failures are collected and reported by
    the caller after the video is finalised.
    """

    def __init__(self, records: Sequence[FrameRecord], width: int, height: int,
                 tracks: SkiTracks, output_dir: str) -> None:
        self.tracks = tracks
        self.output_dir = output_dir
        self.scale = min(1.0, PANORAMA_WORK_WIDTH / width)
        self.small_size = (max(1, int(width * self.scale)), max(1, int(height * self.scale)))
        self.written: List[str] = []
        self.failed: List[str] = []
        lengths = segment_lengths([r.segment for r in records])
        self._sampled: Dict[int, List[int]] = {}
        position: Dict[int, int] = {}
        for index, record in enumerate(records):
            pos = position.get(record.segment, 0)
            position[record.segment] = pos + 1
            if lengths[record.segment] >= PANORAMA_MIN_FRAMES and pos % PANORAMA_EVERY == 0:
                self._sampled.setdefault(record.segment, []).append(index)
        self._sampled_set = {index for idx in self._sampled.values() for index in idx}
        self._last_index = {seg: idx[-1] for seg, idx in self._sampled.items()}
        self._layout = {seg: self._plan(records, idx) for seg, idx in self._sampled.items()}
        self._canvas: Optional[np.ndarray] = None
        self._segment: Optional[int] = None

    def _small_h(self, h_to_ref: np.ndarray) -> np.ndarray:
        s = np.diag([self.scale, self.scale, 1.0])
        return s @ h_to_ref @ np.linalg.inv(s)

    def _plan(self, records: Sequence[FrameRecord],
              indices: Sequence[int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        w, h = self.small_size
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        allc = np.concatenate([project_many(self._small_h(records[i].h_to_ref), corners)
                               for i in indices])
        x0, y0 = allc.min(axis=0)
        x1, y1 = allc.max(axis=0)
        fit = min(1.0, PANORAMA_MAX_SIDE / max(x1 - x0, y1 - y0, 1.0))
        offset = np.array([[fit, 0, -x0 * fit], [0, fit, -y0 * fit], [0, 0, 1]])
        size = (min(PANORAMA_MAX_SIDE, max(1, int(np.ceil((x1 - x0) * fit)))),
                min(PANORAMA_MAX_SIDE, max(1, int(np.ceil((y1 - y0) * fit)))))
        return offset, size

    def add(self, index: int, record: FrameRecord, frame: np.ndarray) -> None:
        """Warp frame ``index`` in when it is sampled; flush at segment end."""
        if index not in self._sampled_set:
            return
        offset, size = self._layout[record.segment]
        if self._segment != record.segment:
            self._canvas = np.zeros((size[1], size[0], 3), np.uint8)
            self._segment = record.segment
        small = cv2.resize(frame, self.small_size, interpolation=cv2.INTER_AREA)
        m = offset @ self._small_h(record.h_to_ref)
        warped = cv2.warpPerspective(small, m, size)
        mask = cv2.warpPerspective(np.full(small.shape[:2], 255, np.uint8), m, size)
        self._canvas[mask > 0] = warped[mask > 0]
        if index == self._last_index[record.segment]:
            self._flush(record.segment)

    def _flush(self, segment: int) -> None:
        offset, _size = self._layout[segment]
        to_canvas = offset @ np.diag([self.scale, self.scale, 1.0])
        for side, curve in self.tracks.segment_curves(segment):
            draw_polyline_alpha(self._canvas, project_many(to_canvas, curve), SIDE_COLORS[side],
                                PANORAMA_TRAIL_THICKNESS, PANORAMA_TRAIL_ALPHA)
        path = os.path.join(self.output_dir, f"ski_panorama_seg{segment:02d}.jpg")
        if write_image(path, self._canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            self.written.append(path)
        else:
            self.failed.append(path)
        self._canvas = None
        self._segment = None


# -- sidecar -------------------------------------------------------------------

def _point(p: Optional[Point]) -> Optional[List[float]]:
    return None if p is None else [round(float(p[0]), 2), round(float(p[1]), 2)]


def _clipped(bbox: Optional[BBox], frame_size: Tuple[int, int]) -> Optional[List[int]]:
    box = clip_bbox_to_source(bbox, frame_size[0], frame_size[1])
    return None if box is None else [int(round(v)) for v in box]


def ski_trajectory_document(records: Sequence[FrameRecord], tracks: SkiTracks, fps: float,
                            frame_size: Tuple[int, int], settings: dict) -> dict:
    """The ``ski_trajectory.json`` document, schema version 1 (SKI-05)."""
    frames = []
    for record in records:
        ski = record.ski
        frames.append({
            "frame": record.frame,
            "segment": record.segment,
            "camera_ok": record.camera_ok,
            "h_to_ref": np.round(record.h_to_ref, 6).tolist(),
            "target_id": record.identity,
            "target_bbox": _clipped(record.target_bbox, frame_size),
            "ski_lines": [] if ski is None else [
                {"side": line.side, "p1": _point(line.p1), "p2": _point(line.p2)}
                for line in ski.lines
            ],
            **{side: {"raw": _point(getattr(ski, side) if ski else None),
                      "smoothed": _point(tracks.smoothed(record, side))}
               for side in SIDES},
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "fps": float(fps),
        "frame_size": [int(frame_size[0]), int(frame_size[1])],
        "settings": settings,
        "frames": frames,
    }


def write_json(path: str, document: dict) -> bool:
    """Write UTF-8 JSON with 4-space indent; False on an OS error."""
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(document, handle, indent=4, ensure_ascii=False)
            handle.write("\n")
    except OSError:
        return False
    return True


def coverage_summary(records: Sequence[FrameRecord]) -> Dict[str, float]:
    """Share of analysed frames with separated / shared lines and points."""
    analysed = [r for r in records if r.ski is not None]
    n = len(analysed) or 1

    def share(pred) -> float:
        return sum(1 for r in analysed if pred(r.ski)) / n

    return {
        "analysed": float(len(analysed)),
        "separated": share(lambda s: len(s.lines) == 2),
        "shared": share(lambda s: len(s.lines) == 1),
        "left": share(lambda s: s.left is not None),
        "right": share(lambda s: s.right is not None),
    }
