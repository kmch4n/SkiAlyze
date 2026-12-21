"""SkiAlyze - Ski Pose Analysis Tool

Analyzes ski videos to detect and evaluate skiing posture.
"""
# =============================================================================
# Configuration + shared stderr suppression (must come before heavy imports)
# =============================================================================
from .config import (
    CONFIG_WARNINGS, SHOW_GUI, DEVICE_PREFERENCE,
    MODEL_DIR, INPUT_DIR, OUTPUT_DIR,
    YOLO_MODEL,
    TARGET_SELECTION_MODE, LONGEST_MIN_HEIGHT_RATIO, TARGET_COAST_FRAMES,
    ZOOM_ENABLED,
    ZOOM_TARGET_AREA_RATIO, ZOOM_MAX_SCALE,
    STABILIZE_CENTER_SEC, STABILIZE_ZOOM_SEC, STABILIZE_MAX_EXTRA_ZOOM,
    SKI_SEG_MODEL, SKI_SEG_CONFIDENCE, SKI_SMOOTH_SEC,
    YOLO_CONFIDENCE, DEEPSORT_MAX_AGE, DEEPSORT_N_INIT,
    POSE_VISIBILITY_THRESHOLD, POSE_VISIBILITY_THRESHOLD_LEGS,
)
from ._logging import DEBUG, SuppressStderr
from .backends import env_backend_error, get_backend
from .image_io import write_image
from .output_paths import create_run_output_dir, source_copy_name
from .errors import (
    ConfigurationError,
    InputError,
    OutputError,
    ProcessingInterrupted,
    SkiAlyzeError,
    UnsupportedModeError,
    VideoOutputError,
)
from .camera_motion import CameraMotionTracker, segment_lengths
from .pose_topology import MHR_BODY, PoseTopology
from .lean_history import LeanHistory
from .portrait_panel import draw_portrait_info_panel
from .ski_tracking import SkiObserver, entry_ankles, load_ski_segmenter
from .stabilized_framing import FramingInput, StabilizeSettings, stabilized_crops
from .two_pass import (
    FrameRecord,
    PanoramaBuilder,
    SkiLayer,
    SkiTracks,
    coverage_summary,
    overlay_thickness,
    ski_trajectory_document,
    slim_entry,
    write_json,
)
from .target_selection import StickyLargestTargetSelector, usable_box
from .video_render import (
    FrameTransform,
    VideoRenderOptions,
    VideoRenderer,
    clip_bbox_to_source,
)

import inspect
import math
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

with SuppressStderr():
    import cv2
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO
    from .pose_analyzer import COLORS


def log_message(message: str):
    """Print timestamped log message."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


def open_video_input(video_path: str) -> Tuple["cv2.VideoCapture", float, int, int, int]:
    """Open and validate an input video before any model is loaded.

    Returns ``(capture, fps, width, height, total_frames)``. Raises
    ``InputError`` (after releasing the capture) when the file is missing,
    cannot be opened, or has non-finite/non-positive FPS or a non-positive
    size (docs/spec/output-and-failure-semantics.md §3.2).
    """
    if not os.path.isfile(video_path):
        log_message(f"Error: input video not found: {video_path}")
        raise InputError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        log_message(f"Error: Could not open video: {video_path}")
        raise InputError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    invalid_fields = []
    if not fps or not math.isfinite(fps) or fps <= 0:
        invalid_fields.append(f"fps={fps}")
    if width <= 0:
        invalid_fields.append(f"width={width}")
    if height <= 0:
        invalid_fields.append(f"height={height}")
    if invalid_fields:
        cap.release()
        log_message(
            "Error: invalid video metadata "
            f"({', '.join(invalid_fields)}) for {video_path}"
        )
        raise InputError(f"Invalid video metadata ({', '.join(invalid_fields)}): {video_path}")

    return cap, fps, width, height, total_frames


# Module-level alias for callers that import the active skeleton edges.
POSE_CONNECTIONS = MHR_BODY.connections
BBox = Tuple[int, int, int, int]


@dataclass
class TrackStats:
    """Aggregated visibility stats for one Deep SORT track."""

    track_id: int
    frames_seen: int = 0
    frames_matched: int = 0
    first_frame: Optional[int] = None
    last_frame: Optional[int] = None
    area_sum: float = 0.0
    center_distance_sum: float = 0.0
    matched_heights: List[int] = field(default_factory=list)

    def update(
        self,
        frame_number: int,
        bbox: BBox,
        frame_width: int,
        frame_height: int,
        matched: bool = True,
    ) -> None:
        """Record one confirmed frame for this track.

        ``matched`` is False when Deep SORT only predicted the box (the
        track was not matched to a detection in this frame).
        """
        x, y, w, h = bbox
        center_x = x + w / 2
        center_y = y + h / 2
        frame_center_x = frame_width / 2
        frame_center_y = frame_height / 2

        self.frames_seen += 1
        if matched:
            self.frames_matched += 1
            self.matched_heights.append(max(0, int(h)))
        self.first_frame = frame_number if self.first_frame is None else self.first_frame
        self.last_frame = frame_number
        self.area_sum += max(0, w) * max(0, h)
        self.center_distance_sum += float(
            np.hypot(center_x - frame_center_x, center_y - frame_center_y)
        )

    @property
    def average_area(self) -> float:
        """Return the average bbox area for tie-breaking."""
        if self.frames_seen == 0:
            return 0.0
        return self.area_sum / self.frames_seen

    @property
    def average_center_distance(self) -> float:
        """Return average distance from the frame center."""
        if self.frames_seen == 0:
            return float("inf")
        return self.center_distance_sum / self.frames_seen

    @property
    def median_matched_height(self) -> float:
        """Return the median bbox height over matched frames (0 if none)."""
        if not self.matched_heights:
            return 0.0
        return float(np.median(self.matched_heights))


@dataclass
class TargetTrackPlan:
    """Frame-by-frame bboxes for the selected main skier track."""

    track_id: int
    stats: TrackStats
    frame_bboxes: Dict[int, BBox] = field(default_factory=dict)
    # Planned frames where the track matched a detection; the rest are
    # predictions. None treats every planned frame as matched.
    matched_frames: Optional[Set[int]] = None

    def bbox_for_frame(self, frame_number: int) -> Optional[BBox]:
        """Return the selected track bbox for one frame if visible."""
        return self.frame_bboxes.get(frame_number)

    def is_matched(self, frame_number: int) -> bool:
        """Return whether the planned box of a frame is a matched detection."""
        if frame_number not in self.frame_bboxes:
            return False
        return self.matched_frames is None or frame_number in self.matched_frames


def resolve_device(preference: str):
    """Resolve device preference to actual device.

    Returns:
        tuple: (torch.device, bool, str)
            - device: PyTorch device object
            - use_gpu: True if GPU (CUDA/MPS) is available
            - device_str: "cuda" | "mps" | "cpu"
    """
    preference = preference.lower().strip()

    if preference == "cpu":
        return torch.device("cpu"), False, "cpu"

    if preference == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda:0"), True, "cuda"
        log_message("Warning: CUDA forced but not available. Falling back to CPU.")
        return torch.device("cpu"), False, "cpu"

    if preference == "mps":
        if not hasattr(torch.backends, 'mps'):
            log_message("Warning: MPS not supported in this PyTorch version. Falling back to CPU.")
            return torch.device("cpu"), False, "cpu"

        if torch.backends.mps.is_available():
            try:
                device = torch.device("mps")
                _ = torch.zeros(1, device=device)
                return device, True, "mps"
            except Exception as e:
                log_message(f"Warning: MPS device creation failed: {e}. Falling back to CPU.")
                return torch.device("cpu"), False, "cpu"

        log_message("Warning: MPS forced but not available. Falling back to CPU.")
        return torch.device("cpu"), False, "cpu"

    # Auto: MPS > CUDA > CPU
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        try:
            device = torch.device("mps")
            _ = torch.zeros(1, device=device)
            return device, True, "mps"
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda:0"), True, "cuda"

    return torch.device("cpu"), False, "cpu"


def transform_point_to_zoom(point, bbox, zoom_info):
    """Transform a point from ROI coordinates to zoomed frame coordinates.

    Args:
        point: (x, y) in ROI coordinates
        bbox: (x, y, w, h) bounding box in original frame
        zoom_info: dict with 'crop' key containing (x1, y1, x2, y2)

    Returns:
        (x, y) in zoomed frame coordinates, or None if outside zoom region
    """
    if zoom_info is None:
        x, y, w, h = bbox
        return (point[0] + x, point[1] + y)

    bx, by, bw, bh = bbox
    frame_x = bx + point[0]
    frame_y = by + point[1]

    x1, y1, x2, y2 = zoom_info['crop']
    crop_w = x2 - x1
    crop_h = y2 - y1

    if crop_w == 0 or crop_h == 0:
        return None

    zoom_x = (frame_x - x1) / crop_w
    zoom_y = (frame_y - y1) / crop_h

    if zoom_x < 0 or zoom_x > 1 or zoom_y < 0 or zoom_y > 1:
        return None
    return (zoom_x, zoom_y)


def draw_landmarks_on_zoomed_frame(frame, landmarks, bbox, zoom_info, topology: PoseTopology = MHR_BODY):
    """Draw pose landmarks on a (possibly zoomed) frame.

    Args:
        frame: Zoomed frame (will be modified in-place).
        landmarks: List of landmark objects (``.x``, ``.y``, ``.visibility``).
        bbox: (x, y, w, h) padded ROI bbox in original frame coordinates.
        zoom_info: Dict with zoom crop info.
        topology: Pose topology describing skeleton edges and leg indices.
    """
    h, w = frame.shape[:2]
    bx, by, bw, bh = bbox

    def _threshold_for(idx: int) -> float:
        if idx in topology.leg_indices:
            return POSE_VISIBILITY_THRESHOLD_LEGS
        return POSE_VISIBILITY_THRESHOLD

    for start_idx, end_idx in topology.connections:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        start_lm = landmarks[start_idx]
        end_lm = landmarks[end_idx]

        if (start_lm.visibility < _threshold_for(start_idx)
                or end_lm.visibility < _threshold_for(end_idx)):
            continue

        start_roi = (start_lm.x * bw, start_lm.y * bh)
        end_roi = (end_lm.x * bw, end_lm.y * bh)

        start_zoom = transform_point_to_zoom(start_roi, bbox, zoom_info)
        end_zoom = transform_point_to_zoom(end_roi, bbox, zoom_info)

        if start_zoom and end_zoom:
            start_point = (int(start_zoom[0] * w), int(start_zoom[1] * h))
            end_point = (int(end_zoom[0] * w), int(end_zoom[1] * h))
            cv2.line(frame, start_point, end_point, (0, 255, 0), 2)

    for idx, landmark in enumerate(landmarks):
        if landmark.visibility < _threshold_for(idx):
            continue

        roi_point = (landmark.x * bw, landmark.y * bh)
        zoom_point = transform_point_to_zoom(roi_point, bbox, zoom_info)

        if zoom_point:
            px = int(zoom_point[0] * w)
            py = int(zoom_point[1] * h)
            cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)


def draw_bbox_on_zoomed_frame(frame, bbox, zoom_info):
    """Draw bounding box on zoomed frame.

    Args:
        frame: Zoomed frame (will be modified in-place)
        bbox: (x, y, w, h) bounding box in original frame
        zoom_info: dict with zoom information
    """
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox

    tl = transform_point_to_zoom((0, 0), bbox, zoom_info)
    br = transform_point_to_zoom((bw, bh), bbox, zoom_info)

    if tl and br:
        pt1 = (int(tl[0] * w), int(tl[1] * h))
        pt2 = (int(br[0] * w), int(br[1] * h))
        cv2.rectangle(frame, pt1, pt2, (255, 0, 0), 2)


@dataclass(frozen=True)
class OverlayOptions:
    """Which target overlays are drawn (zoom-and-rendering.md §10, OVL-01)."""

    box: bool = True
    skeleton: bool = True
    info_panel: bool = True


DEFAULT_OVERLAY = OverlayOptions()


def draw_target_overlay(frame, target_bbox, target_entry, zoom_info,
                        overlay: OverlayOptions = DEFAULT_OVERLAY):
    """Draw only the selected skier overlay on the output frame."""
    if target_entry is not None:
        overlay_bbox = target_entry.get("detection_bbox", target_entry["bbox"])
    else:
        overlay_bbox = target_bbox

    if overlay_bbox is not None and overlay.box:
        draw_bbox_on_zoomed_frame(frame, overlay_bbox, zoom_info)

    if target_entry is not None and overlay.skeleton:
        draw_landmarks_on_zoomed_frame(
            frame,
            target_entry["landmarks"],
            target_entry["bbox"],
            zoom_info,
            topology=target_entry.get("topology", MHR_BODY),
        )


def draw_target_overlay_with_transform(
    frame, target_bbox, target_entry, transform: FrameTransform,
    source_width: int, source_height: int,
    overlay: OverlayOptions = DEFAULT_OVERLAY,
):
    """Draw the selected target with the image's source-to-output mapping."""
    if target_entry is not None:
        overlay_bbox = target_entry.get("detection_bbox", target_entry["bbox"])
    else:
        overlay_bbox = target_bbox
    visible = clip_bbox_to_source(overlay_bbox, source_width, source_height)
    if visible is not None and overlay.box:
        x, y, box_w, box_h = visible
        left, top = transform.map_point(x, y)
        right, bottom = transform.map_point(x + box_w, y + box_h)
        width, height = transform.output_width, transform.output_height
        if right >= 0 and bottom >= 0 and left < width and top < height:
            pt1 = (max(0, int(left)), max(0, int(top)))
            pt2 = (min(width - 1, int(right)), min(height - 1, int(bottom)))
            cv2.rectangle(frame, pt1, pt2, (255, 0, 0), 2)

    if target_entry is None or not overlay.skeleton:
        return
    landmarks = target_entry["landmarks"]
    bx, by, bw, bh = target_entry["bbox"]
    topology = target_entry.get("topology", MHR_BODY)

    def visible_point(index):
        if index >= len(landmarks):
            return None
        landmark = landmarks[index]
        threshold = (
            POSE_VISIBILITY_THRESHOLD_LEGS if index in topology.leg_indices
            else POSE_VISIBILITY_THRESHOLD
        )
        if landmark.visibility < threshold:
            return None
        sx = bx + landmark.x * bw
        sy = by + landmark.y * bh
        if not (0 <= sx < source_width and 0 <= sy < source_height):
            return None
        ox, oy = transform.map_point(sx, sy)
        if not (0 <= ox < transform.output_width and 0 <= oy < transform.output_height):
            return None
        return int(ox), int(oy)

    points = [visible_point(index) for index in range(len(landmarks))]
    for start, end in topology.connections:
        if start < len(points) and end < len(points):
            if points[start] is not None and points[end] is not None:
                cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        if point is not None:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)


def _format_edge(value) -> str:
    """Whole-degree magnitude of one edge-angle indicator (edge-angle.md §3)."""
    return "N/A" if value is None else f"{abs(value):.0f}"


def draw_info_panel(frame, analysis, portrait=False, history: Optional[LeanHistory] = None):
    """Draw the pose analysis panel: top-left on source-size frames, two side
    columns on portrait frames (zoom-and-rendering.md §11).

    On portrait frames ``history`` is first updated with ``analysis``, also
    when it is None (edge-angle.md §5).
    """
    if portrait and history is not None:
        history.update(analysis)
    if analysis is None:
        return
    if portrait:
        draw_portrait_info_panel(frame, analysis, history)
        return

    angles = analysis['angles']
    evals = analysis['evaluations']
    score = analysis['score']

    h, w = frame.shape[:2]

    scale_factor = w / 1280.0

    panel_x = int(10 * scale_factor)
    panel_y = int(10 * scale_factor)
    line_height = int(25 * scale_factor)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6 * scale_factor
    thickness = max(1, int(2 * scale_factor))

    panel_height = line_height * 10 + int(20 * scale_factor)
    panel_width = int(280 * scale_factor)
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_width, panel_y + panel_height),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    text_padding = int(10 * scale_factor)
    column2_offset = int(150 * scale_factor)

    def _format_metric(label: str, key: str, fmt: str) -> str:
        evaluation = evals[key]
        if evaluation['status'] == 'info' or evaluation['label'] == 'N/A':
            return f"{label}: N/A"
        return f"{label}: {angles[key]:{fmt}}"

    y_pos = panel_y + line_height
    cv2.putText(frame, "Pose Analysis", (panel_x + text_padding, y_pos),
                font, 0.7 * scale_factor, (255, 255, 255), thickness)

    y_pos += line_height
    color = COLORS[evals['left_knee']['status']]
    cv2.putText(frame, _format_metric("L Knee", "left_knee", ".0f"),
                (panel_x + text_padding, y_pos), font, font_scale, color, thickness)
    color = COLORS[evals['right_knee']['status']]
    cv2.putText(frame, _format_metric("R Knee", "right_knee", ".0f"),
                (panel_x + column2_offset, y_pos), font, font_scale, color, thickness)

    y_pos += line_height
    color = COLORS[evals['left_hip']['status']]
    cv2.putText(frame, _format_metric("L Hip", "left_hip", ".0f"),
                (panel_x + text_padding, y_pos), font, font_scale, color, thickness)
    color = COLORS[evals['right_hip']['status']]
    cv2.putText(frame, _format_metric("R Hip", "right_hip", ".0f"),
                (panel_x + column2_offset, y_pos), font, font_scale, color, thickness)

    y_pos += line_height
    color = COLORS[evals['shoulder_tilt']['status']]
    cv2.putText(frame, _format_metric("Shoulder Tilt", "shoulder_tilt", ".1f"),
                (panel_x + text_padding, y_pos), font, font_scale, color, thickness)

    y_pos += line_height
    color = COLORS[evals['left_ankle']['status']]
    cv2.putText(frame, _format_metric("L Ankle", "left_ankle", ".0f"),
                (panel_x + text_padding, y_pos), font, font_scale, color, thickness)
    color = COLORS[evals['right_ankle']['status']]
    cv2.putText(frame, _format_metric("R Ankle", "right_ankle", ".0f"),
                (panel_x + column2_offset, y_pos), font, font_scale, color, thickness)

    y_pos += line_height
    edge = analysis.get('edge') or {}
    cv2.putText(frame, f"L Edge: {_format_edge(edge.get('left'))}",
                (panel_x + text_padding, y_pos), font, font_scale, COLORS['info'], thickness)
    cv2.putText(frame, f"R Edge: {_format_edge(edge.get('right'))}",
                (panel_x + column2_offset, y_pos), font, font_scale, COLORS['info'], thickness)

    y_pos += line_height + text_padding
    score_color = COLORS['good'] if score >= 70 else (COLORS['warning'] if score >= 40 else COLORS['bad'])
    cv2.putText(frame, f"Score: {score}/100",
                (panel_x + text_padding, y_pos), font, 0.8 * scale_factor, score_color, thickness)


def load_yolo_model(device, use_gpu: bool):
    """Load YOLO weights for person detection and move to the target device."""
    yolo_model_path = os.path.join(MODEL_DIR, YOLO_MODEL)

    with SuppressStderr():
        yolo_model = YOLO(yolo_model_path)
        if use_gpu:
            yolo_model.to(device)
    return yolo_model


def create_deepsort_tracker(device_str: str) -> DeepSort:
    """Create a Deep SORT tracker with the project defaults."""
    tracker_kwargs = {
        "max_age": DEEPSORT_MAX_AGE,
        "n_init": DEEPSORT_N_INIT,
        "nms_max_overlap": 1.0,
        "embedder": "mobilenet",
        "half": (device_str == "cuda"),
        "bgr": True,
    }
    if "embedder_gpu" in inspect.signature(DeepSort).parameters:
        tracker_kwargs["embedder_gpu"] = (device_str == "cuda")
    return DeepSort(**tracker_kwargs)


def run_yolo_detection(yolo_model, frame, yolo_device, yolo_half: bool) -> list[BBox]:
    """Run YOLO person detection on a frame.

    Returns:
        List of (x, y, w, h) bboxes in absolute frame coordinates.
    """
    # ``quantize=16`` is FP16; the deprecated ``half`` warns on every call
    # (cli-and-configuration.md §5.1).
    with SuppressStderr():
        results = yolo_model(
            frame, classes=[0], conf=YOLO_CONFIDENCE,
            verbose=DEBUG, device=yolo_device,
            quantize=16 if yolo_half else None,
        )

    rects = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            rects.append((int(x1), int(y1), int(w), int(h)))
    return rects


@dataclass
class ScanProgress:
    """Decoded-frame counter shared with the caller for failure logs (#68)."""

    frames_decoded: int = 0


def _log_failure(message: Callable[[], str]) -> None:
    """Report a failure without replacing the exception already being handled."""
    try:
        log_message(message())
    except BaseException:
        # Even a secondary interrupt or exception from formatting must not
        # replace the primary failure or abort the remaining releases.
        pass


def run_cleanup_steps(
    steps: List[Tuple[str, Callable[[], object]]],
    primary_error: Optional[BaseException],
) -> None:
    """Attempt every cleanup step even if an earlier one raises (#68).

    Failure diagnostics are best-effort. The primary error, when present, is
    left to propagate unchanged; otherwise the first cleanup failure is
    raised after every step was attempted.
    """
    first_error = None
    for name, step in steps:
        try:
            step()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
            _log_failure(
                lambda: f"Error: cleanup failed: {name} ({type(exc).__name__}: {exc})"
            )
    if primary_error is None and first_error is not None:
        raise first_error


def choose_longest_track(
    stats_by_id: Dict[int, TrackStats],
    frame_height: int,
    min_height_ratio: float,
) -> Optional[TrackStats]:
    """Choose the main skier among tracks tall enough to analyze (Issue #36).

    A track is eligible when its median matched-frame bbox height reaches
    ``min_height_ratio * frame_height`` (0 disables the filter). Eligible
    tracks rank by ``(frames_matched, average_area, -average_center_distance)``.
    Returns None when no track is eligible.
    """
    min_height = min_height_ratio * frame_height
    eligible = [
        stats for stats in stats_by_id.values()
        if stats.frames_matched > 0 and stats.median_matched_height >= min_height
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda stats: (
            stats.frames_matched,
            stats.average_area,
            -stats.average_center_distance,
        ),
    )


def build_longest_track_plan(
    video_path: str,
    width: int,
    height: int,
    total_frames: int,
    yolo_model,
    yolo_device,
    yolo_half: bool,
    device_str: str,
    progress: Optional[ScanProgress] = None,
) -> Optional[TargetTrackPlan]:
    """Pre-scan the video and lock onto the longest visible person track.

    ``total_frames`` is the container metadata and only sizes the progress
    bar. ``progress``, when given, receives the number of decoded frames so
    the caller can name the failed frame.
    """
    cap = cv2.VideoCapture(video_path)
    pbar = None
    processing_error = None
    try:
        if not cap.isOpened():
            log_message(f"Warning: could not open video for target selection: {video_path}")
            return None

        tracker = create_deepsort_tracker(device_str)
        stats_by_id: Dict[int, TrackStats] = {}
        bboxes_by_track: Dict[int, Dict[int, BBox]] = {}
        matched_by_track: Dict[int, Set[int]] = {}
        frame_number = 0

        pbar = tqdm(total=total_frames, desc="Selecting target", unit="frame")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1
            if progress is not None:
                progress.frames_decoded = frame_number
            pbar.update(1)

            rects = run_yolo_detection(yolo_model, frame, yolo_device, yolo_half)
            detections = [([x, y, w, h], 1.0, 'person') for (x, y, w, h) in rects]
            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                # Only usable frames are recorded: matched, or coasting
                # within the grace with the predicted centre in frame (#37).
                bbox = usable_box(track, width, height, TARGET_COAST_FRAMES)
                if bbox is None:
                    continue

                track_id = int(track.track_id)
                stats = stats_by_id.setdefault(track_id, TrackStats(track_id=track_id))
                matched = getattr(track, "time_since_update", 0) == 0
                stats.update(frame_number, bbox, width, height, matched=matched)
                bboxes_by_track.setdefault(track_id, {})[frame_number] = bbox
                if matched:
                    matched_by_track.setdefault(track_id, set()).add(frame_number)

    except BaseException as exc:
        processing_error = exc
        raise
    finally:
        cleanup_error = None
        if pbar is not None:
            try:
                pbar.close()
            except BaseException as exc:
                cleanup_error = exc
        try:
            cap.release()
        except BaseException as exc:
            if cleanup_error is None:
                cleanup_error = exc
        if processing_error is None and cleanup_error is not None:
            raise cleanup_error

    if not stats_by_id:
        log_message("Warning: no confirmed tracks found; falling back to largest-person target.")
        return None

    selected_stats = choose_longest_track(stats_by_id, height, LONGEST_MIN_HEIGHT_RATIO)
    if selected_stats is None:
        tallest = max(stats_by_id.values(), key=lambda s: s.median_matched_height)
        log_message(
            "Warning: no track reaches the minimum median height "
            f"{LONGEST_MIN_HEIGHT_RATIO:.0%} of the frame "
            f"(tallest: id={tallest.track_id}, "
            f"{tallest.median_matched_height / max(1, height):.1%}); "
            "falling back to largest-person target."
        )
        return None

    # Decoded frames, not CAP_PROP_FRAME_COUNT, which may be approximate (#68).
    coverage = selected_stats.frames_matched / max(1, frame_number) * 100
    log_message(
        "Target track selected: "
        f"id={selected_stats.track_id}, "
        f"matched={selected_stats.frames_matched}/{frame_number} decoded frames "
        f"({coverage:.1f}%), "
        f"median height={selected_stats.median_matched_height / max(1, height):.1%} of frame"
    )
    return TargetTrackPlan(
        track_id=selected_stats.track_id,
        stats=selected_stats,
        frame_bboxes=bboxes_by_track.get(selected_stats.track_id, {}),
        matched_frames=matched_by_track.get(selected_stats.track_id, set()),
    )


def identity_zoom_info(width: int, height: int) -> dict:
    """Return zoom metadata that maps frame coordinates directly."""
    return {
        'center': (width / 2, height / 2),
        'scale': 1.0,
        'crop': (0, 0, width, height),
    }


def bbox_area(bbox) -> int:
    """Return bbox area for target selection."""
    if bbox is None:
        return 0
    return max(0, int(bbox[2])) * max(0, int(bbox[3]))


# Fast-mode association thresholds (video-processing.md §3.4, #71).
FULL_FRAME_MIN_IOU = 0.5
FULL_FRAME_MIN_MARGIN = 0.3


def _clip_box(bbox, width: Optional[int], height: Optional[int]):
    """Clip a box to the frame; without a frame size, return it unchanged."""
    if bbox is None or width is None or height is None:
        return bbox
    return clip_bbox_to_source(bbox, width, height)


def pose_for_selected_detection(
    pose_results: list[tuple[dict, dict]],
    bbox: Optional[BBox],
    width: int,
    height: int,
) -> Optional[tuple[dict, dict]]:
    """Return the pose estimated for the selected detection itself.

    The selected box is the clipped matched detection (§3.3), so the pose's
    clipped ``detection_bbox`` must equal it. There is no IoU fallback: a
    detection without a pose has no analysis (§3.4, #71).
    """
    target = _clip_box(bbox, width, height)
    if target is None:
        return None
    for result in pose_results:
        if _clip_box(result[0].get("detection_bbox"), width, height) == target:
            return result
    return None


def pose_for_planned_box(
    pose_results: list[tuple[dict, dict]],
    bbox: Optional[BBox],
    width: int,
    height: int,
) -> Optional[tuple[dict, dict]]:
    """Return the full-frame pose that unambiguously matches a planned box.

    The best pose needs IoU >= ``FULL_FRAME_MIN_IOU`` with the clipped plan
    box and a lead of at least ``FULL_FRAME_MIN_MARGIN`` over the second-best
    pose; otherwise the match is uncertain (§3.4, #71).
    """
    target = _clip_box(bbox, width, height)
    if target is None or not pose_results:
        return None
    scored = sorted(
        (
            (bbox_iou(_clip_box(result[0].get("detection_bbox"), width, height), target),
             index)
            for index, result in enumerate(pose_results)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    best_iou, best_index = scored[0]
    second_iou = scored[1][0] if len(scored) > 1 else 0.0
    # Rounded so that exact boundary values are not lost to float error.
    if round(best_iou, 9) < FULL_FRAME_MIN_IOU:
        return None
    if round(best_iou - second_iou, 9) < FULL_FRAME_MIN_MARGIN:
        return None
    return pose_results[best_index]


def select_primary_fast_pose(
    pose_results: list[tuple[dict, dict]],
    target_bbox: Optional[BBox] = None,
    require_target: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
    target_matched: bool = True,
) -> Optional[tuple[dict, dict]]:
    """Select the target pose result from full-frame pose results.

    With ``require_target`` (an active ``longest`` plan), a frame without a
    planned bbox, or whose planned bbox is a prediction
    (``target_matched=False``), has no target; another person is never
    substituted. A planned bbox uses :func:`pose_for_planned_box`.
    """
    if not pose_results:
        return None
    if target_bbox is not None:
        if not target_matched:
            return None
        return pose_for_planned_box(pose_results, target_bbox, width, height)
    if require_target:
        return None
    return max(
        pose_results,
        key=lambda item: bbox_area(item[0].get("detection_bbox")),
    )


def frame_center_from_entry(entry, key: str = "torso_center"):
    """Return a pose center converted into full-frame coordinates."""
    center = entry.get(key) or entry.get("torso_center") or entry.get("shoulder_center")
    if center is None:
        return None
    x, y, _w, _h = entry["bbox"]
    return (x + center[0], y + center[1])


def bbox_iou(a, b) -> float:
    """Return intersection-over-union for two xywh bboxes."""
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_w = max(0, min(ax2, bx2) - max(ax, bx))
    inter_h = max(0, min(ay2, by2) - max(ay, by))
    inter_area = inter_w * inter_h
    union_area = aw * ah + bw * bh - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def process_fast_frame(
    frame,
    pose_backend,
    zoom_tracker,
    width: int,
    height: int,
    target_bbox: Optional[BBox] = None,
    require_target: bool = False,
    video_renderer: Optional[VideoRenderer] = None,
    target_matched: bool = True,
    overlay: OverlayOptions = DEFAULT_OVERLAY,
):
    """Process one frame with full-frame pose inference only.

    This skips the separate YOLOv8 detector, Deep SORT, and ROI pose
    calls; the backend's own full-frame path handles person localisation.
    """
    pose_results = pose_backend.estimate_full_frame(frame)
    primary = select_primary_fast_pose(
        pose_results, target_bbox, require_target, width, height, target_matched,
    )
    primary_entry = primary[0] if primary is not None else None
    current_analysis = primary[1] if primary is not None else None

    zoom_bbox = target_bbox
    if video_renderer is not None:
        if zoom_bbox is None and primary_entry is not None:
            zoom_bbox = primary_entry.get("detection_bbox")
        zoom_bbox = clip_bbox_to_source(zoom_bbox, width, height)
        if zoom_bbox is None:
            primary_entry = None
            current_analysis = None
        target_center = (
            frame_center_from_entry(primary_entry)
            if primary_entry is not None else None
        )
        transform = video_renderer.next_transform(zoom_bbox, target_center)
        output_frame = transform.render(frame)
        draw_target_overlay_with_transform(
            output_frame, zoom_bbox, primary_entry, transform, width, height, overlay,
        )
        if overlay.info_panel:
            draw_info_panel(
                output_frame, current_analysis,
                portrait=video_renderer.options.format == "portrait",
                history=video_renderer.lean_history,
            )
        return output_frame, current_analysis
    if zoom_tracker is not None:
        if zoom_bbox is None and primary_entry is not None:
            zoom_bbox = primary_entry.get("detection_bbox")
        target_center = (
            frame_center_from_entry(primary_entry)
            if primary_entry is not None else None
        )
        output_frame, zoom_info = zoom_tracker.process_bbox(
            frame,
            zoom_bbox,
            target_center,
        )
    else:
        output_frame = frame.copy()
        zoom_info = identity_zoom_info(width, height)

    draw_target_overlay(output_frame, zoom_bbox, primary_entry, zoom_info, overlay)
    if overlay.info_panel:
        draw_info_panel(output_frame, current_analysis)
    return output_frame, current_analysis


def select_normal_target(
    pose_results: list[tuple[dict, dict]],
    width: int,
    height: int,
    target_bbox: Optional[BBox],
    target_matched: bool = True,
) -> Tuple[Optional[dict], Optional[dict]]:
    """Return ``(entry, analysis)`` of the selected target's own pose.

    A coasting target (``target_matched=False``) has no pose (§3.4, #71).
    """
    target_result = (
        pose_for_selected_detection(pose_results, target_bbox, width, height)
        if target_matched else None
    )
    if target_result is None:
        return None, None
    return target_result[0], target_result[1]


def transform_mapper(transform: Optional[FrameTransform]) -> Callable[[np.ndarray], np.ndarray]:
    """Vectorised source-to-output point mapping; the identity without a transform."""
    if transform is None:
        return lambda points: np.asarray(points, float)
    x1, y1, x2, y2 = transform.crop_xyxy
    scale = np.array([transform.output_width / (x2 - x1), transform.output_height / (y2 - y1)])
    offset = np.array([x1, y1])
    return lambda points: (np.asarray(points, float) - offset) * scale


def render_normal_frame(
    frame,
    zoom_tracker,
    width: int,
    height: int,
    target_bbox: Optional[BBox],
    target_entry: Optional[dict],
    analysis: Optional[dict],
    video_renderer: Optional[VideoRenderer] = None,
    overlay: OverlayOptions = DEFAULT_OVERLAY,
    transform: Optional[FrameTransform] = None,
    ski_layer=None,
):
    """Render one normal-mode frame for an already selected target and pose.

    ``transform`` replaces the renderer's own crop (stabilized framing,
    zoom-and-rendering.md §9). ``ski_layer`` draws the ski trails under the
    body overlay and the ski lines and points over it (ski-trajectory.md §5).
    """
    if video_renderer is not None:
        target_bbox = clip_bbox_to_source(target_bbox, width, height)
        if target_bbox is None:
            target_entry = None
            analysis = None
        if transform is None:
            target_center = (
                frame_center_from_entry(target_entry)
                if target_entry is not None else None
            )
            transform = video_renderer.next_transform(target_bbox, target_center)
        output_frame = transform.render(frame)
        mapper = transform_mapper(transform)
        if ski_layer is not None:
            ski_layer.draw_under(output_frame, mapper)
        draw_target_overlay_with_transform(
            output_frame, target_bbox, target_entry, transform, width, height, overlay,
        )
        if ski_layer is not None:
            ski_layer.draw_over(output_frame, mapper)
        if overlay.info_panel:
            draw_info_panel(
                output_frame, analysis,
                portrait=video_renderer.options.format == "portrait",
                history=video_renderer.lean_history,
            )
        return output_frame, analysis
    if zoom_tracker is not None:
        target_center = (
            frame_center_from_entry(target_entry)
            if target_entry is not None else None
        )
        output_frame, zoom_info = zoom_tracker.process_bbox(
            frame,
            target_bbox,
            target_center,
        )
    else:
        output_frame = frame.copy()
        zoom_info = identity_zoom_info(width, height)
        if ski_layer is not None:
            ski_layer.draw_under(output_frame, transform_mapper(None))

    draw_target_overlay(output_frame, target_bbox, target_entry, zoom_info, overlay)
    if ski_layer is not None and zoom_tracker is None:
        ski_layer.draw_over(output_frame, transform_mapper(None))
    if overlay.info_panel:
        draw_info_panel(output_frame, analysis)
    return output_frame, analysis


def process_normal_frame(
    frame,
    pose_results: list[tuple[dict, dict]],
    zoom_tracker,
    width: int,
    height: int,
    target_bbox: Optional[BBox],
    video_renderer: Optional[VideoRenderer] = None,
    target_matched: bool = True,
    overlay: OverlayOptions = DEFAULT_OVERLAY,
):
    """Render one normal-mode frame for an already selected target bbox.

    The target is chosen before this call and independently of zoom, so the
    panel, bbox and skeleton always describe the same matched pose. Zoom
    only changes the crop. A coasting target (``target_matched=False``) has
    no pose; its predicted box is still drawn (§3.4, #71).
    """
    target_entry, analysis = select_normal_target(
        pose_results, width, height, target_bbox, target_matched,
    )
    return render_normal_frame(
        frame, zoom_tracker, width, height, target_bbox, target_entry, analysis,
        video_renderer, overlay,
    )


def analyze_normal_frame(
    frame,
    current_frame: int,
    fps: float,
    yolo_model,
    yolo_device,
    yolo_half: bool,
    tracker,
    pose_backend,
    target_plan: Optional[TargetTrackPlan],
    active_target_mode: str,
    target_selector: StickyLargestTargetSelector,
):
    """Detection, tracking, pose and target selection of one frame (§4 steps 1-4).

    Returns ``(detections, pose_results, target_bbox, target_matched,
    identity)``; ``identity`` is the planned (``longest``) or sticky
    (``largest``) track id as a string, or None without a target.
    """
    rects = run_yolo_detection(yolo_model, frame, yolo_device, yolo_half)

    tracks = []
    if tracker is not None:
        detections = [([x, y, w, h], 1.0, 'person') for (x, y, w, h) in rects]
        tracks = tracker.update_tracks(detections, frame=frame)

    # Step 1: Pose estimation through the selected backend.
    pose_results = []
    timestamp_ms = int(current_frame * 1000 / fps)
    for bbox in rects:
        entry, analysis = pose_backend.estimate(
            frame, bbox, timestamp_ms=timestamp_ms
        )
        if entry is not None and analysis is not None:
            pose_results.append((entry, analysis))

    # Step 2: Select the target independently of zoom (Issue #15).
    if active_target_mode == "longest" and target_plan is not None:
        target_bbox = target_plan.bbox_for_frame(current_frame)
        target_matched = target_plan.is_matched(current_frame)
        track_id = target_plan.track_id
    else:
        target_bbox = target_selector.select(tracks)
        target_matched = target_selector.matched
        track_id = target_selector.track_id
    identity = str(track_id) if target_bbox is not None and track_id is not None else None
    return rects, pose_results, target_bbox, target_matched, identity


def _check_two_pass_options(
    fast_mode: bool, center_person: bool, stabilize: bool, ski_trajectory: bool,
    ski_trails: bool, ski_lines: bool, ski_panorama: bool,
    zoom_ratio: Optional[float], zoom_max_scale: Optional[float],
) -> None:
    """Reject option combinations that ``run.py`` refuses (exit 2) for API callers."""
    if stabilize and (fast_mode or center_person):
        raise ValueError("stabilize cannot be combined with fast_mode or center_person")
    if ski_trajectory and fast_mode:
        raise ValueError("ski_trajectory cannot be combined with fast_mode")
    if not ski_trajectory and not (ski_trails and ski_lines and ski_panorama):
        raise ValueError("ski_trails/ski_lines/ski_panorama require ski_trajectory")
    if zoom_ratio is not None and not (
            math.isfinite(zoom_ratio) and 0.05 <= zoom_ratio <= 0.95):
        raise ValueError("zoom_ratio must be within [0.05, 0.95]")
    if zoom_max_scale is not None and not (
            math.isfinite(zoom_max_scale) and 1.0 <= zoom_max_scale <= 20.0):
        raise ValueError("zoom_max_scale must be within [1, 20]")


def process_video(
    video_file: str = None,
    high_precision: bool = False,
    fast_mode: bool = False,
    target_mode: Optional[str] = None,
    pose_backend_name: Optional[str] = None,
    video_format: str = "source",
    center_person: bool = False,
    zoom_ratio: Optional[float] = None,
    zoom_max_scale: Optional[float] = None,
    stabilize: Optional[bool] = None,
    overlay: OverlayOptions = DEFAULT_OVERLAY,
    ski_trajectory: bool = False,
    ski_trails: bool = True,
    ski_lines: bool = True,
    ski_panorama: bool = True,
):
    """Main processing function for video input.

    Args:
        video_file: Video filename in input/ directory. Defaults to "video.mp4".
        high_precision: Deprecated; has no effect and only logs a warning
            (Issue #4, cli-and-configuration.md §1.1).
        fast_mode: If True, run full-frame pose estimation without Deep SORT.
        target_mode: "longest" follows the longest visible track; "largest"
            follows the sticky tracked (normal) or largest (fast) person.
            Independent of zoom.
        pose_backend_name: "yolo26", "sam3d", or "yolo11". Overrides
            ``SKIALYZE_POSE_BACKEND`` when given.
        video_format: "source" or "portrait" (720x1280 output).
        center_person: Keep the selected visible bbox midpoint at canvas center.
        zoom_ratio / zoom_max_scale: Override ``SKIALYZE_ZOOM_TARGET_AREA_RATIO``
            and ``SKIALYZE_ZOOM_MAX_SCALE`` for this run (CLI-03).
        stabilize: Two-pass stabilized framing (zoom-and-rendering.md §9).
            None (the default) stabilizes portrait video without fast mode
            and center_person (STAB-02); True and False are explicit.
        overlay: Which target overlays are drawn (OVL-01).
        ski_trajectory: Two-pass per-ski trails, JSON sidecar and panoramas
            (ski-trajectory.md); ``ski_trails`` / ``ski_lines`` /
            ``ski_panorama`` switch its parts off.
    """
    # Invalid .env values fell back to defaults at import (spec CFG-01).
    for warning in CONFIG_WARNINGS:
        log_message(f"Warning: {warning}")
    # An invalid SKIALYZE_POSE_BACKEND is an error only if it would be used.
    backend_error = env_backend_error(pose_backend_name)
    if backend_error:
        log_message(f"Error: {backend_error}")
        raise ConfigurationError(backend_error)
    if video_file is None:
        video_file = "video.mp4"
    if target_mode is None:
        target_mode = TARGET_SELECTION_MODE
    target_mode = target_mode.lower().strip()
    if target_mode not in ("longest", "largest"):
        raise ValueError(f"Unsupported target_mode: {target_mode}")
    _check_two_pass_options(
        fast_mode, center_person, stabilize, ski_trajectory,
        ski_trails, ski_lines, ski_panorama, zoom_ratio, zoom_max_scale,
    )
    effective_zoom_ratio = ZOOM_TARGET_AREA_RATIO if zoom_ratio is None else zoom_ratio
    effective_zoom_max_scale = ZOOM_MAX_SCALE if zoom_max_scale is None else zoom_max_scale
    render_options = VideoRenderOptions(
        video_format, center_person, ZOOM_ENABLED,
        effective_zoom_ratio, effective_zoom_max_scale,
    )

    # Validate the input before loading any model (Issue #24).
    video_path = os.path.join(INPUT_DIR, video_file)
    cap, fps, width, height, total_frames = open_video_input(video_path)
    if video_format != "source" or center_person:
        video_renderer = VideoRenderer(render_options, width, height)
    elif ZOOM_ENABLED:
        # Default zoomed output: per-axis fit without padding (#23,
        # zoom-and-rendering.md §8). Zoom-off output stays the identity.
        video_renderer = VideoRenderer(
            replace(render_options, allow_padding=False), width, height,
        )
    else:
        video_renderer = None
    if video_renderer is not None and video_format == "portrait":
        video_renderer.lean_history = LeanHistory(fps)
    output_width = video_renderer.output_width if video_renderer else width
    output_height = video_renderer.output_height if video_renderer else height
    if stabilize is None:
        stabilize = video_format == "portrait" and not fast_mode and not center_person
        if video_format == "portrait" and not stabilize:
            log_message(
                "Stabilized framing is off: it is not available with "
                + ("--fast" if fast_mode else "--center-person")
            )
    if stabilize and video_renderer is None:
        log_message(
            "Warning: --stabilize has no effect without a renderer "
            "(source format with SKIALYZE_ZOOM_ENABLED=false)"
        )
        stabilize = False
    two_pass = ski_trajectory or stabilize

    pose_backend = None
    out = None
    render_cap = None
    ski_observer = None
    records: List[FrameRecord] = []
    ski_tracks = None
    panorama = None
    render_started = False
    output_dir = None
    interrupted = False
    processing_error = None
    stage = "setup"
    scan_progress = ScanProgress()
    current_frame = 0
    frames_written = 0
    write_attempted = False
    best_score = -1
    best_frame = None
    best_frame_number = 0
    start_time = time.time()
    try:
        DEVICE, USE_CUDA, DEVICE_STR = resolve_device(DEVICE_PREFERENCE)

        if DEVICE_STR == "cuda":
            torch.backends.cudnn.benchmark = True

        log_message(f"Using device: {DEVICE_STR.upper()}")
        if USE_CUDA:
            log_message(f"GPU acceleration: enabled ({DEVICE})")

        pose_backend = get_backend(
            running_mode="video",
            device=DEVICE,
            use_gpu=USE_CUDA,
            device_str=DEVICE_STR,
            backend=pose_backend_name,
        )

        log_message("=" * 40)
        log_message("Component configuration:")

        if DEVICE_STR == "cuda":
            log_message("  - YOLO: CUDA GPU (half=True)")
        elif DEVICE_STR == "mps":
            log_message("  - YOLO: MPS GPU (half=False)")
        else:
            log_message("  - YOLO: CPU")

        if fast_mode and target_mode == "longest":
            log_message("  - Deep SORT: first-pass target selection")
        elif fast_mode:
            log_message("  - Deep SORT: disabled (fast mode)")
        elif DEVICE_STR == "cuda":
            log_message("  - Deep SORT: CUDA GPU")
        else:
            log_message("  - Deep SORT: CPU" + (" (MPS not supported)" if DEVICE_STR == "mps" else ""))
        if fast_mode:
            log_message("  - Fast mode: full-frame pose, per-frame ROI step skipped")
            # Strategy label (video-processing.md §5.1, Issue #16).
            strategy = getattr(pose_backend, "full_frame_strategy", "unspecified")
            log_message(f"  - Full-frame strategy: {strategy}")

        log_message(f"  - Pose: {pose_backend.display_name}")
        log_message(f"  - Target selection: {target_mode}")
        log_message(f"  - Device preference: {DEVICE_PREFERENCE}")
        log_message(f"  - Zoom: {'enabled' if ZOOM_ENABLED else 'disabled'}")
        log_message(
            f"  - Zoom target ratio: {effective_zoom_ratio:g}, "
            f"max scale: {effective_zoom_max_scale:g}"
        )
        if stabilize:
            log_message(
                f"  - Stabilized framing: center {STABILIZE_CENTER_SEC:g}s, "
                f"zoom {STABILIZE_ZOOM_SEC:g}s, max extra zoom {STABILIZE_MAX_EXTRA_ZOOM:g}"
            )
        if ski_trajectory:
            log_message(
                f"  - Ski trajectory: enabled (segmentation {SKI_SEG_MODEL}, "
                f"confidence {SKI_SEG_CONFIDENCE:g}, smoothing {SKI_SMOOTH_SEC:g}s)"
            )
        if two_pass:
            log_message("  - Two-pass run: analysis, then rendering")
        log_message("=" * 40)

        if fast_mode and not hasattr(pose_backend, "estimate_full_frame"):
            log_message(
                f"Error: {pose_backend.display_name} does not support fast mode; "
                "run without --fast or choose another --pose-backend."
            )
            raise UnsupportedModeError("Selected pose backend does not support fast mode")
        if fast_mode and not getattr(pose_backend, "full_frame_multi_person", True):
            log_message(
                f"Warning: {pose_backend.display_name} fast mode estimates one person "
                "from the whole image; multi-person scenes are unsupported. Run "
                "without --fast for per-person detection (Issue #16)."
            )

        output_dir = create_run_output_dir(OUTPUT_DIR)

        output_video_name = "video_pose_fast.mp4" if fast_mode else "video_pose.mp4"
        if video_format == "portrait":
            output_video_name = output_video_name.replace(".mp4", "_portrait.mp4")
        output_video_path = os.path.join(output_dir, output_video_name)
        best_shot_path = os.path.join(output_dir, "best_shot.jpg")
        input_copy_path = os.path.join(
            output_dir, source_copy_name("video", video_path)
        )

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_video_path, fourcc, fps, (output_width, output_height)
        )
        if not out.isOpened():
            log_message(
                "Error: could not open video writer "
                f"(path={output_video_path}, codec=mp4v, fps={fps}, "
                f"size={output_width}x{output_height}). Check that this OpenCV build supports "
                "mp4v and that the output directory is writable."
            )
            try:
                if not os.listdir(output_dir):
                    os.rmdir(output_dir)
            except OSError as exc:
                # Cleanup is best effort; never hide the writer failure.
                log_message(f"Warning: could not remove {output_dir}: {exc}")
            raise VideoOutputError(f"Could not open video writer: {output_video_path}")

        try:
            shutil.copy2(video_path, input_copy_path)
        except OSError as exc:
            log_message(f"Error: could not copy the input to {input_copy_path}: {exc}")
            raise OutputError(f"Could not copy the input video: {input_copy_path}") from exc

        if DEVICE_STR == "cuda":
            yolo_device, yolo_half = 0, True
        elif DEVICE_STR == "mps":
            yolo_device, yolo_half = "mps", False
        else:
            yolo_device, yolo_half = "cpu", False

        yolo_model = None
        if not fast_mode or target_mode == "longest":
            yolo_model = load_yolo_model(DEVICE, USE_CUDA)
        if ski_trajectory:
            ski_observer = SkiObserver(
                load_ski_segmenter(SKI_SEG_MODEL, USE_CUDA, DEVICE),
                yolo_device, 16 if yolo_half else None, SKI_SEG_CONFIDENCE,
            )

        start_time = time.time()
        target_plan = None
        active_target_mode = target_mode
        # The pre-scan defines ``longest`` regardless of zoom (Issue #15).
        if target_mode == "longest":
            log_message("主対象選択: 最長出演 track を事前解析しています")
            stage = "longest pre-scan"
            target_plan = build_longest_track_plan(
                video_path,
                width,
                height,
                total_frames,
                yolo_model,
                yolo_device,
                yolo_half,
                DEVICE_STR,
                progress=scan_progress,
            )
            stage = "setup"
            if target_plan is None:
                active_target_mode = "largest"

        tracker = None
        if not fast_mode and active_target_mode == "largest":
            tracker = create_deepsort_tracker(DEVICE_STR)
        target_selector = StickyLargestTargetSelector(
            frame_width=width, frame_height=height, coast_frames=TARGET_COAST_FRAMES,
        )

        latest_pose_analysis = None

        log_message("処理を開始します")
        log_message(
            f"Video render: format={video_format}, center_person={center_person}, "
            f"size={output_width}x{output_height}, fps={fps:.3f}, audio=none"
        )
        if high_precision:
            log_message(
                "Warning: --high (high_precision) is deprecated and has no effect; "
                "high-precision processing is not implemented (Issue #4)"
            )
        if fast_mode and active_target_mode == "longest":
            log_message(
                f"高速モード: {pose_backend.display_name} の全画面推論と"
                "事前選択した主対象bboxを使用"
            )
        elif fast_mode:
            log_message(
                "高速モード: YOLOv8検出と Deep SORT を省略し "
                f"{pose_backend.display_name} 単体で実行"
            )
        log_message("処理中...")

        def analyze(frame, frame_number):
            return analyze_normal_frame(
                frame, frame_number, fps, yolo_model, yolo_device, yolo_half,
                tracker, pose_backend, target_plan, active_target_mode, target_selector,
            )

        def keep_best(analysis, output_frame, frame_number):
            nonlocal best_score, best_frame, best_frame_number
            if analysis and analysis['score'] > best_score:
                best_score = analysis['score']
                best_frame = output_frame.copy()
                best_frame_number = frame_number

        def prepare_render_pass():
            """Smooth ski tracks, plan panoramas and stabilized crops (VID-09)."""
            nonlocal ski_tracks, panorama
            if ski_trajectory:
                ski_tracks = SkiTracks(records, fps, SKI_SMOOTH_SEC)
                if ski_panorama:
                    panorama = PanoramaBuilder(records, width, height, ski_tracks, output_dir)
            if not stabilize:
                return None
            framing = []
            for record in records:
                visible = clip_bbox_to_source(record.target_bbox, width, height)
                entry = record.entry if visible is not None else None
                chest = frame_center_from_entry(entry) if entry is not None else None
                product = video_renderer.next_transform(visible, chest)
                framing.append(FramingInput(
                    product.crop_xyxy, chest,
                    None if visible is None else visible[1] + visible[3],
                    record.h_to_ref, record.segment, record.identity,
                ))
            return stabilized_crops(
                framing, width, height, output_width, output_height,
                video_renderer.base_width, fps,
                StabilizeSettings(
                    STABILIZE_CENTER_SEC, STABILIZE_ZOOM_SEC, STABILIZE_MAX_EXTRA_ZOOM,
                ),
            )

        if two_pass:
            # Pass 1: analysis only (video-processing.md §8).
            stage = "analysis pass"
            camera = CameraMotionTracker(width, height)
            pbar = tqdm(total=total_frames, desc="Analyzing", unit="frame")
            loop_error = None
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    current_frame += 1
                    pbar.update(1)
                    rects, pose_results, target_bbox, target_matched, identity = analyze(
                        frame, current_frame)
                    entry, analysis = select_normal_target(
                        pose_results, width, height, target_bbox, target_matched,
                    )
                    step = camera.step(frame, rects)
                    record = FrameRecord(
                        current_frame, target_bbox, target_matched, identity,
                        slim_entry(entry), analysis,
                        step.segment, step.camera_ok, step.h_to_ref,
                    )
                    visible = clip_bbox_to_source(target_bbox, width, height)
                    if ski_observer is not None and entry is not None and visible is not None:
                        left_ankle, right_ankle = entry_ankles(entry)
                        record.ski = ski_observer.observe(
                            frame, visible, identity, left_ankle, right_ankle,
                        )
                    records.append(record)
            except KeyboardInterrupt:
                interrupted = True
            except BaseException as exc:
                loop_error = exc
                raise
            finally:
                run_cleanup_steps([("progress bar", pbar.close)], loop_error)

        if two_pass and not interrupted:
            # Between the passes: smooth the ski tracks and the framing. An
            # interrupt here ends the run like one in pass 1 (VID-09).
            stage = "between passes"
            try:
                crops = prepare_render_pass()
            except KeyboardInterrupt:
                interrupted = True

        if two_pass and not interrupted:
            thickness = overlay_thickness(output_width, video_format == "portrait")

            # Pass 2: render frame n from record n.
            stage = "render pass"
            render_started = True
            current_frame = 0
            render_cap = cv2.VideoCapture(video_path)
            pbar = tqdm(total=len(records), desc="Rendering", unit="frame")
            loop_error = None
            try:
                for index, record in enumerate(records):
                    current_frame = record.frame
                    ret, frame = render_cap.read()
                    if not ret:
                        break
                    pbar.update(1)
                    ski_layer = None
                    if ski_tracks is not None:
                        ski_layer = SkiLayer.for_record(
                            ski_tracks, record, thickness, ski_trails, ski_lines,
                        )
                    transform = (
                        FrameTransform(crops[index], output_width, output_height)
                        if crops is not None else None
                    )
                    output_frame, latest_pose_analysis = render_normal_frame(
                        frame, None, width, height, record.target_bbox,
                        record.entry, record.analysis, video_renderer, overlay,
                        transform=transform, ski_layer=ski_layer,
                    )
                    keep_best(latest_pose_analysis, output_frame, record.frame)
                    write_attempted = True
                    out.write(output_frame)
                    frames_written += 1
                    if panorama is not None:
                        panorama.add(index, record, frame)

                    if SHOW_GUI:
                        cv2.imshow("Ski Video - Pose & Tracking", output_frame)
                        if cv2.waitKey(25) & 0xFF == ord('q'):
                            interrupted = True
                            break
                if not interrupted and frames_written < len(records):
                    log_message(
                        f"Warning: the render pass decoded {frames_written} of "
                        f"{len(records)} analysed frames; the video ends early"
                    )
            except KeyboardInterrupt:
                interrupted = True
            except BaseException as exc:
                loop_error = exc
                raise
            finally:
                run_cleanup_steps([("progress bar", pbar.close)], loop_error)

        if not two_pass:
            stage = "render loop"
            pbar = tqdm(total=total_frames, desc="Processing", unit="frame")
            loop_error = None
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    current_frame += 1
                    pbar.update(1)

                    if fast_mode:
                        planned = target_plan is not None and active_target_mode == "longest"
                        target_bbox = (
                            target_plan.bbox_for_frame(current_frame) if planned else None
                        )
                        target_matched = planned and target_plan.is_matched(current_frame)
                        output_frame, latest_pose_analysis = process_fast_frame(
                            frame,
                            pose_backend,
                            None,  # zoom is drawn by video_renderer (#23)
                            width,
                            height,
                            target_bbox,
                            require_target=planned,
                            video_renderer=video_renderer,
                            target_matched=target_matched,
                            overlay=overlay,
                        )
                    else:
                        _rects, pose_results, target_bbox, target_matched, _identity = analyze(
                            frame, current_frame)
                        output_frame, latest_pose_analysis = process_normal_frame(
                            frame,
                            pose_results,
                            None,  # zoom is drawn by video_renderer (#23)
                            width,
                            height,
                            target_bbox,
                            video_renderer=video_renderer,
                            target_matched=target_matched,
                            overlay=overlay,
                        )

                    keep_best(latest_pose_analysis, output_frame, current_frame)

                    write_attempted = True
                    out.write(output_frame)
                    frames_written += 1

                    if SHOW_GUI:
                        cv2.imshow("Ski Video - Pose & Tracking", output_frame)
                        if cv2.waitKey(25) & 0xFF == ord('q'):
                            interrupted = True
                            break
            except KeyboardInterrupt:
                interrupted = True
            except BaseException as exc:
                loop_error = exc
                raise
            finally:
                run_cleanup_steps([("progress bar", pbar.close)], loop_error)
    except BaseException as exc:
        processing_error = exc
        if (isinstance(exc, Exception) and not isinstance(exc, SkiAlyzeError)
                and output_dir is not None):
            if stage == "longest pre-scan":
                where = f"in the longest pre-scan at frame {scan_progress.frames_decoded}"
            elif stage in ("render loop", "analysis pass", "render pass"):
                where = f"in the {stage} at frame {current_frame}"
            elif stage == "between passes":
                where = "between the analysis and render passes"
            else:
                where = "during setup"
            _log_failure(
                lambda: f"Error: processing failed {where} "
                f"({type(exc).__name__}: {exc}); partial outputs kept in {output_dir}"
            )
        raise
    finally:
        # Release everything exactly once on every path (Issue #24); every
        # step runs and the processing error stays primary (Issue #68).
        cleanup_steps = [("capture release", cap.release)]
        if render_cap is not None:
            cleanup_steps.append(("render capture release", render_cap.release))
        if ski_observer is not None:
            cleanup_steps.append(("ski segmenter release", ski_observer.release))
        if out is not None:
            cleanup_steps.append(("writer release", out.release))
        if pose_backend is not None:
            cleanup_steps.append(("pose backend close", pose_backend.close))
        if SHOW_GUI:
            cleanup_steps.append(("GUI window close", cv2.destroyAllWindows))
        run_cleanup_steps(cleanup_steps, processing_error)

    # The ski sidecar is written whether or not the best shot can be (SKI-05).
    ski_failures = (
        write_ski_outputs(output_dir, records, ski_tracks, panorama, fps, width, height)
        if ski_trajectory and render_started else []
    )

    if best_frame is not None and best_score > 0:
        if not write_image(best_shot_path, best_frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            log_message(f"Error: could not write the best shot: {best_shot_path}")
            if interrupted:
                # The output failure is the outcome; still record the interrupt.
                log_message(
                    f"処理が中断されました ({frames_written} フレームまで出力): {output_dir}"
                )
            raise OutputError(f"Could not write the best shot: {best_shot_path}")
        log_message(f"ベストショット: フレーム {best_frame_number} (スコア: {best_score}/100)")
    else:
        log_message("スコアが記録されませんでした")

    if ski_failures:
        if interrupted:
            log_message(f"処理が中断されました ({frames_written} フレームまで出力): {output_dir}")
        raise OutputError(f"Could not write ski trajectory outputs: {', '.join(ski_failures)}")

    if interrupted:
        log_message(
            f"処理が中断されました ({frames_written} フレームまで出力): {output_dir}"
        )

    # An early interrupt may legitimately leave no video. Once a write was
    # attempted (even if it did not return), check the released writer's output.
    if not interrupted or write_attempted:
        output_size = (
            os.path.getsize(output_video_path)
            if os.path.isfile(output_video_path) else 0
        )
        if output_size == 0 or (not interrupted and frames_written == 0):
            log_message(
                "Error: annotated video was not produced "
                f"(frames_written={frames_written}, file_bytes={output_size}, "
                f"path={output_video_path})"
            )
            raise VideoOutputError(f"Annotated video was not produced: {output_video_path}")

    if interrupted:
        raise ProcessingInterrupted(
            f"Interrupted after {frames_written} frames; partial outputs in {output_dir}"
        )

    end_time = time.time()
    elapsed_seconds = int(end_time - start_time)
    minutes = elapsed_seconds // 60
    seconds = elapsed_seconds % 60
    elapsed_str = f"{minutes}分{seconds}秒" if minutes > 0 else f"{seconds}秒"

    log_message(f"出力先: {output_dir}")
    log_message(f"処理が完了しました ({elapsed_str})")


def write_ski_outputs(
    output_dir: str,
    records: List[FrameRecord],
    ski_tracks: SkiTracks,
    panorama: Optional[PanoramaBuilder],
    fps: float,
    width: int,
    height: int,
) -> List[str]:
    """Write ``ski_trajectory.json`` and report coverage (ski-trajectory.md §6-§7).

    Returns the paths that could not be written (the sidecar or panoramas);
    the caller raises ``OutputError`` for them after the best shot.
    """
    document = ski_trajectory_document(
        records, ski_tracks, fps, (width, height),
        {"smooth_sec": SKI_SMOOTH_SEC, "seg_model": SKI_SEG_MODEL,
         "seg_confidence": SKI_SEG_CONFIDENCE, "motion_model": "similarity"},
    )
    json_path = os.path.join(output_dir, "ski_trajectory.json")
    failed = [] if write_json(json_path, document) else [json_path]
    if panorama is not None:
        failed.extend(panorama.failed)
    coverage = coverage_summary(records)
    segments = len(segment_lengths([r.segment for r in records]))
    log_message(
        f"Ski trajectory: {segments} camera segment(s); of "
        f"{int(coverage['analysed'])} analysed frames {coverage['separated']:.0%} "
        f"separated lines, {coverage['shared']:.0%} shared line, "
        f"{coverage['left']:.0%} left point, {coverage['right']:.0%} right point"
    )
    if panorama is not None and panorama.written:
        log_message(f"Ski panoramas: {len(panorama.written)}")
    for path in failed:
        log_message(f"Error: could not write {path}")
    return failed


# Backward-compatible alias
main = process_video


if __name__ == "__main__":
    process_video()
