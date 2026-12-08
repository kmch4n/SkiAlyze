"""Per-frame ski observation for the selected target.

Contract: docs/spec/ski-trajectory.md §3 (SKI-02).

A COCO-trained Ultralytics segmentation model finds ``skis`` masks in a
search region around the selected person box. ``ski_lines`` reduces them
to one lengthwise line per ski, and each ski's tracked point is the
matching ankle projected onto that line.
"""
import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._logging import SuppressStderr
from .config import MODEL_DIR, POSE_VISIBILITY_THRESHOLD_LEGS
from .ski_lines import SkiLine, build_ski_lines, fit_line, side_points

SKIS_CLASS = 30
MIN_MASK_PIXELS = 15
SEARCH_EXPAND = (0.8, 0.0, 0.8, 0.35)  # left, top, right, bottom (box ratios)
ANCHOR_RADIUS = 0.6                    # times the box height

BBox = Tuple[float, float, float, float]  # x, y, w, h
Point = Tuple[float, float]


@dataclass
class SkiObservation:
    """Ski lines and per-ski tracked points of one frame (source pixels)."""

    lines: List[SkiLine] = field(default_factory=list)
    left: Optional[Point] = None
    right: Optional[Point] = None


def load_ski_segmenter(model_filename: str, use_gpu: bool, device):
    """Load the segmentation checkpoint from ``models/``, downloading it once.

    Mirrors the YOLO-Pose weight handling: a copy in the working directory
    is moved into ``models/``; otherwise Ultralytics downloads it while
    ``models/`` is the working directory.
    """
    with SuppressStderr():
        from ultralytics import YOLO
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, model_filename)
    if not os.path.exists(path):
        cwd_path = os.path.abspath(model_filename)
        if os.path.exists(cwd_path) and os.path.dirname(cwd_path) != os.path.abspath(MODEL_DIR):
            shutil.move(cwd_path, path)
        else:
            original_cwd = os.getcwd()
            try:
                os.chdir(MODEL_DIR)
                with SuppressStderr():
                    YOLO(model_filename)
            finally:
                os.chdir(original_cwd)
    with SuppressStderr():
        model = YOLO(path)
        if use_gpu and device is not None:
            model.to(device)
    return model


def entry_ankles(entry: Optional[dict],
                 threshold: float = POSE_VISIBILITY_THRESHOLD_LEGS
                 ) -> Tuple[Optional[Point], Optional[Point]]:
    """Left and right ankle of a pose entry in source pixels, when visible."""
    if entry is None:
        return None, None
    topology = entry.get("topology")
    landmarks = entry.get("landmarks") or []
    bx, by, bw, bh = entry["bbox"]
    out: List[Optional[Point]] = []
    for name in ("left_ankle", "right_ankle"):
        index = topology.indices.get(name) if topology is not None else None
        if index is None or index >= len(landmarks):
            out.append(None)
            continue
        landmark = landmarks[index]
        if landmark.visibility < threshold:
            out.append(None)
            continue
        out.append((bx + landmark.x * bw, by + landmark.y * bh))
    return out[0], out[1]


def search_region(bbox: BBox, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    """Expanded, clipped ``(x1, y1, x2, y2)`` region around a person box."""
    x, y, w, h = bbox
    left, top, right, bottom = SEARCH_EXPAND
    x1 = int(max(0, x - w * left))
    y1 = int(max(0, y - h * top))
    x2 = int(min(width, x + w * (1 + right)))
    y2 = int(min(height, y + h * (1 + bottom)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def masks_near_anchor(masks: Sequence[np.ndarray], offset: Tuple[int, int],
                      anchor: Point, max_distance: float) -> List[np.ndarray]:
    """Pixel sets (source pixels) of masks whose axis centre is near ``anchor``."""
    kept: List[np.ndarray] = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        if len(xs) < MIN_MASK_PIXELS:
            continue
        pts = np.stack([xs + offset[0], ys + offset[1]], axis=1).astype(np.float64)
        center = fit_line(pts)[0]
        if np.hypot(center[0] - anchor[0], center[1] - anchor[1]) > max_distance:
            continue
        kept.append(pts)
    return kept


class SkiObserver:
    """Segments the skis of the selected target, frame by frame."""

    def __init__(self, segmenter, device, quantize: Optional[int], confidence: float) -> None:
        self.segmenter = segmenter
        self.device = device
        self.quantize = quantize
        self.confidence = confidence
        self._prev_points: Dict[str, Point] = {}
        self._identity: Optional[str] = None

    def release(self) -> None:
        """Drop the segmentation model (run cleanup, ski-trajectory.md §7)."""
        self.segmenter = None

    def _segment(self, roi: np.ndarray) -> List[np.ndarray]:
        with SuppressStderr():
            result = self.segmenter(
                roi, classes=[SKIS_CLASS], conf=self.confidence, retina_masks=True,
                device=self.device, quantize=self.quantize, verbose=False,
            )[0]
        if result.masks is None:
            return []
        return list(result.masks.data.cpu().numpy() > 0.5)

    def observe(self, frame: np.ndarray, bbox: BBox, identity: Optional[str],
                left_ankle: Optional[Point], right_ankle: Optional[Point]) -> SkiObservation:
        """Observe the skis of the target in ``bbox`` (§3 steps 2-6)."""
        if identity != self._identity:
            self._prev_points = {}
            self._identity = identity
        height, width = frame.shape[:2]
        region = search_region(bbox, width, height)
        if region is None:
            return SkiObservation()
        x1, y1, x2, y2 = region
        masks = self._segment(frame[y1:y2, x1:x2])
        ankles = [a for a in (left_ankle, right_ankle) if a is not None]
        if ankles:
            anchor = (float(np.mean([a[0] for a in ankles])), float(np.mean([a[1] for a in ankles])))
        else:
            anchor = (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3])
        kept = masks_near_anchor(masks, (x1, y1), anchor, ANCHOR_RADIUS * bbox[3])
        lines = build_ski_lines(kept, left_ankle, right_ankle, self._prev_points)
        points = side_points(lines, left_ankle, right_ankle)
        self._prev_points.update(points)
        return SkiObservation(lines, points.get("left"), points.get("right"))
