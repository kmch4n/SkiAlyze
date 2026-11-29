"""Zoom tracking module for SkiSense.

Handles center tracking and zoom functionality to keep the skier
centered in the output video.
"""
import numpy as np
import cv2
from typing import Hashable, Optional, Tuple, List

from .target_selection import StickyLargestTargetSelector


class ZoomTracker:
    """Tracks a selected target with immediate bbox-based zoom and centering.

    Legacy scale/smoothing/padding arguments are accepted but unused in the
    current dynamic-zoom algorithm. They do not change output frames.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        zoom_scale: float = 2.0,
        smoothing: float = 0.15,
        padding: float = 1.5,
        target_area_ratio: float = 0.5,
        max_scale: float = 5.0,
    ):
        """Initialize the ZoomTracker.

        Args:
            frame_width: Width of the input frame
            frame_height: Height of the input frame
            zoom_scale: Legacy compatibility parameter, currently unused
            smoothing: Legacy compatibility parameter; no EMA is applied
            padding: Legacy compatibility parameter, currently unused
            target_area_ratio: Target bbox area ratio in the output frame
            max_scale: Maximum dynamic zoom magnification
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.zoom_scale = zoom_scale
        self.smoothing = smoothing
        self.padding = padding
        self.target_area_ratio = target_area_ratio
        self.max_scale = max_scale

        # State variables retaining the historical smooth_* names (updated immediately)
        self.smooth_center_x: Optional[float] = None
        self.smooth_center_y: Optional[float] = None
        self.smooth_scale: Optional[float] = None

        # Track selection state for the legacy ``process_frame`` path. The
        # main pipeline owns its own selector independently of zoom (#15).
        self._target_selector = StickyLargestTargetSelector(frame_width, frame_height)

        # Detection timeout settings
        self.detection_timeout = 30  # Frames (~1 second at 30fps)
        self.frames_since_detection = 0
        self.last_valid_target: Optional[Tuple[float, float, float]] = None  # (cx, cy, scale)

    @property
    def main_track_id(self) -> Optional[Hashable]:
        """Track ID chosen by the legacy ``select_main_target`` path."""
        return self._target_selector.track_id

    def select_main_target(
        self,
        tracks: List,
        rects: List[Tuple[int, int, int, int]]
    ) -> Optional[Tuple[int, int, int, int]]:
        """Select the main target with the sticky ``largest`` rule.

        Kept for the legacy ``process_frame`` path; delegates to
        ``StickyLargestTargetSelector``. ``rects`` is ignored.

        Returns:
            Selected bounding box (x, y, w, h) or None
        """
        return self._target_selector.select(tracks)

    def _scale_for_bbox(self, bbox: Tuple[int, int, int, int]) -> float:
        """Calculate zoom so the target bbox fills the configured area ratio."""
        _x, _y, w, h = bbox
        bbox_area = max(1.0, float(w * h))
        target_area = self.frame_width * self.frame_height * self.target_area_ratio
        target_scale = np.sqrt(target_area / bbox_area)
        return float(np.clip(target_scale, 1.0, self.max_scale))

    def _state_for_detection(
        self,
        bbox: Optional[Tuple[int, int, int, int]],
        target_center: Optional[Tuple[float, float]],
    ) -> Tuple[float, float, float]:
        """Return immediate zoom target state for a detected or missing bbox."""
        if bbox is not None:
            self.frames_since_detection = 0

            x, y, w, h = bbox
            if target_center is not None:
                target_cx, target_cy = target_center
            else:
                target_cx = x + w / 2
                target_cy = y + h / 2
            target_scale = self._scale_for_bbox(bbox)
            self.last_valid_target = (target_cx, target_cy, target_scale)
            return target_cx, target_cy, target_scale

        self.frames_since_detection += 1
        if self.frames_since_detection < self.detection_timeout and self.last_valid_target:
            return self.last_valid_target
        return self.frame_width / 2, self.frame_height / 2, 1.0

    def _set_zoom_state(self, center_x: float, center_y: float, scale: float) -> None:
        """Apply target zoom state without smoothing."""
        self.smooth_center_x = center_x
        self.smooth_center_y = center_y
        self.smooth_scale = scale

    def apply_zoom(
        self,
        frame: np.ndarray,
        center_x: float,
        center_y: float,
        scale: float
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """Apply zoom transformation to frame.

        Args:
            frame: Input frame (BGR)
            center_x: Zoom center X coordinate
            center_y: Zoom center Y coordinate
            scale: Zoom scale factor

        Returns:
            Tuple of (zoomed_frame, crop_region)
            crop_region: (x1, y1, x2, y2) in original frame coordinates
        """
        h, w = frame.shape[:2]

        # Calculate crop region
        crop_w = w / scale
        crop_h = h / scale

        # Calculate crop boundaries (centered on target)
        x1 = center_x - crop_w / 2
        y1 = center_y - crop_h / 2
        x2 = x1 + crop_w
        y2 = y1 + crop_h

        # Keep the crop inside the real source frame. Padding with replicated
        # edge pixels creates obvious horizontal/vertical bands when the skier
        # is close to the frame boundary.
        if crop_w >= w:
            x1 = 0.0
            x2 = float(w)
        else:
            x1 = float(np.clip(x1, 0.0, w - crop_w))
            x2 = x1 + crop_w

        if crop_h >= h:
            y1 = 0.0
            y2 = float(h)
        else:
            y1 = float(np.clip(y1, 0.0, h - crop_h))
            y2 = y1 + crop_h

        x1_i = max(0, int(np.floor(x1)))
        y1_i = max(0, int(np.floor(y1)))
        x2_i = min(w, int(np.ceil(x2)))
        y2_i = min(h, int(np.ceil(y2)))

        cropped = frame[y1_i:y2_i, x1_i:x2_i]
        if cropped.size == 0:
            return frame.copy(), (0, 0, w, h)

        zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

        return zoomed, (float(x1_i), float(y1_i), float(x2_i), float(y2_i))

    def process_frame(
        self,
        frame: np.ndarray,
        tracks: List,
        rects: List[Tuple[int, int, int, int]],
        target_center: Optional[Tuple[float, float]] = None
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """Process a single frame with zoom tracking.

        Args:
            frame: Input frame (without overlays)
            tracks: Deep SORT track objects
            rects: Bounding boxes from YOLO detection
            target_center: Target center in ROI coordinates (optional)

        Returns:
            Tuple of (zoomed_frame, zoom_info)
            zoom_info: dict with 'center', 'scale', 'crop' keys, or None if no zoom
        """
        # Select main target
        bbox = self.select_main_target(tracks, rects)

        if bbox is not None and target_center is not None:
            x, y, _w, _h = bbox
            target_center = (x + target_center[0], y + target_center[1])

        target_cx, target_cy, target_scale = self._state_for_detection(
            bbox,
            target_center,
        )
        self._set_zoom_state(target_cx, target_cy, target_scale)

        # Apply zoom
        zoomed_frame, crop_region = self.apply_zoom(
            frame, self.smooth_center_x, self.smooth_center_y, self.smooth_scale
        )

        zoom_info = {
            'center': (self.smooth_center_x, self.smooth_center_y),
            'scale': self.smooth_scale,
            'crop': crop_region
        }

        return zoomed_frame, zoom_info

    def process_bbox(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
        target_center: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """Process a frame using a direct bbox instead of Deep SORT tracks.

        Args:
            frame: Input frame without overlays.
            bbox: Target bbox in full-frame coordinates, or None.
            target_center: Optional target center in full-frame coordinates.

        Returns:
            Tuple of (zoomed_frame, zoom_info).
        """
        target_cx, target_cy, target_scale = self._state_for_detection(
            bbox,
            target_center,
        )
        self._set_zoom_state(target_cx, target_cy, target_scale)

        zoomed_frame, crop_region = self.apply_zoom(
            frame, self.smooth_center_x, self.smooth_center_y, self.smooth_scale
        )

        zoom_info = {
            'center': (self.smooth_center_x, self.smooth_center_y),
            'scale': self.smooth_scale,
            'crop': crop_region
        }

        return zoomed_frame, zoom_info

    def reset(self):
        """Reset tracker state."""
        self.smooth_center_x = None
        self.smooth_center_y = None
        self.smooth_scale = None
        self._target_selector.reset()
