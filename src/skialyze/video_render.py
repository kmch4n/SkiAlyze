"""Source-to-output geometry for optional portrait and centered video."""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal, Optional, Tuple

import cv2
import numpy as np


BBox = Tuple[float, float, float, float]
Point = Tuple[float, float]
PORTRAIT_ZOOM_FACTOR = 0.75
# Horizontal bounds of the portrait safe rectangle: the inner edges of the two
# information columns (184 and 536 px) plus a 12 px gap (zoom-and-rendering.md
# §11, PNL-01).
PORTRAIT_SAFE_LEFT = 196.0
PORTRAIT_SAFE_RIGHT = 524.0


def clip_bbox_to_source(
    bbox: Optional[BBox], width: int, height: int
) -> Optional[BBox]:
    """Return the visible part of an xywh box or None when it is empty."""
    if bbox is None or width <= 0 or height <= 0:
        return None
    x, y, box_w, box_h = bbox
    if not all(isfinite(value) for value in bbox) or box_w <= 0 or box_h <= 0:
        return None
    left = max(0.0, float(x))
    top = max(0.0, float(y))
    right = min(float(width), float(x + box_w))
    bottom = min(float(height), float(y + box_h))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


@dataclass(frozen=True)
class VideoRenderOptions:
    format: Literal["source", "portrait"] = "source"
    center_person: bool = False
    zoom_enabled: bool = True
    target_area_ratio: float = 0.35
    max_scale: float = 5.0
    # False keeps the scale at >= 1 so the crop stays inside the source and
    # no black padding is rendered: the default zoomed output (#23,
    # zoom-and-rendering.md §8). Strict-center output pads; target-following
    # portrait output never does, whatever this flag (PNL-01).
    allow_padding: bool = True

    def __post_init__(self) -> None:
        if self.format not in ("source", "portrait"):
            raise ValueError(f"Unsupported video format: {self.format}")
        if not 0 < self.target_area_ratio < 1:
            raise ValueError("target_area_ratio must be between 0 and 1")
        if self.max_scale < 1:
            raise ValueError("max_scale must be at least 1")
        if not self.allow_padding and (self.format != "source" or self.center_person):
            raise ValueError(
                "allow_padding=False is only valid for source format without center_person"
            )


@dataclass(frozen=True)
class FrameTransform:
    """One affine mapping from source pixels to rendered output pixels."""

    crop_xyxy: Tuple[float, float, float, float]
    output_width: int
    output_height: int

    def map_point(self, x: float, y: float) -> Point:
        x1, y1, x2, y2 = self.crop_xyxy
        return (
            (x - x1) * self.output_width / (x2 - x1),
            (y - y1) * self.output_height / (y2 - y1),
        )

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Sample source pixels with opaque black outside the source frame."""
        x1, y1, x2, y2 = self.crop_xyxy
        scale_x = self.output_width / (x2 - x1)
        scale_y = self.output_height / (y2 - y1)
        matrix = np.array(
            [[scale_x, 0.0, -x1 * scale_x],
             [0.0, scale_y, -y1 * scale_y]],
            dtype=np.float64,
        )
        return cv2.warpAffine(
            frame, matrix, (self.output_width, self.output_height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )


class VideoRenderer:
    """Retain only the previous rendered crop rectangle across target gaps."""

    def __init__(
        self, options: VideoRenderOptions, source_width: int, source_height: int
    ) -> None:
        if source_width <= 0 or source_height <= 0:
            raise ValueError("Source dimensions must be positive")
        self.options = options
        self.source_width = source_width
        self.source_height = source_height
        if options.format == "portrait":
            self.output_width, self.output_height = 720, 1280
            self.base_height = min(float(source_height), source_width * 16.0 / 9.0)
            self.base_width = self.base_height * 9.0 / 16.0
        else:
            self.output_width, self.output_height = source_width, source_height
            self.base_width = float(source_width)
            self.base_height = float(source_height)
        self._last_crop: Optional[Tuple[float, float, float, float]] = None
        self._missing_frames = 0
        # Per-run turn count and edge trace of portrait video, set by the
        # caller that knows the frame rate (edge-angle.md §5).
        self.lean_history = None

    def next_transform(
        self, selected_bbox: Optional[BBox], torso_center: Optional[Point]
    ) -> FrameTransform:
        """Return one frame transform without changing target identity."""
        bbox = clip_bbox_to_source(
            selected_bbox, self.source_width, self.source_height
        )
        if bbox is not None:
            x, y, box_w, box_h = bbox
            if self.options.center_person:
                center_x, center_y = x + box_w / 2, y + box_h / 2
            elif torso_center is not None and all(isfinite(v) for v in torso_center):
                center_x, center_y = torso_center
            else:
                center_x, center_y = x + box_w / 2, y + box_h / 2

            if self.options.zoom_enabled:
                requested = sqrt(
                    self.base_width * self.base_height
                    * self.options.target_area_ratio / (box_w * box_h)
                )
                requested = min(max(requested, 1.0), self.options.max_scale)
                if self.options.format == "portrait":
                    requested = max(1.0, requested * PORTRAIT_ZOOM_FACTOR)
            else:
                requested = 1.0
            portrait = self.options.format == "portrait"
            safe_left = PORTRAIT_SAFE_LEFT if portrait else 0.05 * self.output_width
            safe_right = PORTRAIT_SAFE_RIGHT if portrait else 0.95 * self.output_width
            safe_top = 0.05 * self.output_height
            safe_bottom = 0.95 * self.output_height
            limit = [requested]
            for edge_distance, output_room, base_size, output_size in (
                (center_x - x, self.output_width / 2 - safe_left,
                 self.base_width, self.output_width),
                (x + box_w - center_x, safe_right - self.output_width / 2,
                 self.base_width, self.output_width),
                (center_y - y, self.output_height / 2 - safe_top,
                 self.base_height, self.output_height),
                (y + box_h - center_y, safe_bottom - self.output_height / 2,
                 self.base_height, self.output_height),
            ):
                if edge_distance > 0:
                    limit.append(output_room * base_size / (output_size * edge_distance))
            scale = min(limit)
            if not self.options.allow_padding or (portrait and not self.options.center_person):
                # No black padding: default source output (#23) and
                # target-following portrait output (PNL-01).
                scale = max(1.0, scale)
            self._missing_frames = 0
        else:
            self._missing_frames += 1
            if self._last_crop is not None and self._missing_frames < 30:
                # Hold frames reuse the final rendered crop rectangle (#63).
                return FrameTransform(
                    self._last_crop, self.output_width, self.output_height
                )
            center_x = self.source_width / 2
            center_y = self.source_height / 2
            scale = 1.0

        crop_w = self.base_width / scale
        crop_h = self.base_height / scale
        x1 = center_x - crop_w / 2
        y1 = center_y - crop_h / 2
        if not self.options.center_person:
            if crop_w <= self.source_width:
                x1 = max(0.0, min(x1, self.source_width - crop_w))
            else:
                x1 = (self.source_width - crop_w) / 2
            if crop_h <= self.source_height:
                y1 = max(0.0, min(y1, self.source_height - crop_h))
            else:
                y1 = (self.source_height - crop_h) / 2
        crop = (x1, y1, x1 + crop_w, y1 + crop_h)
        if bbox is not None:
            self._last_crop = crop
        return FrameTransform(crop, self.output_width, self.output_height)
