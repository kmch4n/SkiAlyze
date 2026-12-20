"""SkiAlyze configuration settings."""
import math
import os
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from dotenv import load_dotenv

# =============================================================================
# Path Settings
# =============================================================================
# Resolve the repository root from this file's location so paths stay stable
# regardless of the caller's current working directory.
# config.py lives at <repo>/src/skialyze/config.py, so parents[2] is the repo.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
INPUT_DIR = os.path.join(PROJECT_ROOT, "input")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# =============================================================================
# Load environment variables from .env file
# =============================================================================
env_path = Path(PROJECT_ROOT) / ".env"
load_dotenv(dotenv_path=env_path, verbose=False)


# =============================================================================
# Helper Functions for Type Conversion
# =============================================================================
# Parsing contract: docs/spec/cli-and-configuration.md §3.1 (Issue #26).
# Unset or blank values use the default silently; invalid, non-finite or
# out-of-range values use the default and append a message here. Import never
# raises or prints; run entry points log these messages at start-up.
CONFIG_WARNINGS: List[str] = []

_TRUE_VALUES = ("true", "1", "yes", "on")
_FALSE_VALUES = ("false", "0", "no", "off")


def _raw_value(key: str) -> tuple[str, Optional[str]]:
    """Resolve the primary key, then its deprecated old-name equivalent."""
    value = os.getenv(key)
    if value is not None and value.strip():
        return key, value
    if key.startswith("SKIALYZE_"):
        old_key = "SKISENSE_" + key[len("SKIALYZE_"):]
        old_value = os.getenv(old_key)
        if old_value is not None and old_value.strip():
            CONFIG_WARNINGS.append(f"{old_key} is deprecated; use {key}")
            return old_key, old_value
    return key, None


def _format_default(default: Any) -> str:
    """Render a default the way it would be written in ``.env``."""
    if isinstance(default, bool):
        return "true" if default else "false"
    return str(default)


def _warn(key: str, raw: str, problem: str, default: Any) -> None:
    """Record an invalid value that was replaced by its default."""
    CONFIG_WARNINGS.append(
        f"{key}={raw!r} {problem}; using default {_format_default(default)}"
    )


def _describe_range(min_val: Optional[float], max_val: Optional[float]) -> str:
    """Describe the inclusive allowed range, e.g. ``[0.0, 1.0]`` or ``>= 1``."""
    if min_val is not None and max_val is not None:
        return f"[{min_val}, {max_val}]"
    if min_val is not None:
        return f">= {min_val}"
    if max_val is not None:
        return f"<= {max_val}"
    return "any value"


def _get_bool(key: str, default: bool) -> bool:
    """Get a boolean; accepts true/1/yes/on and false/0/no/off in any case."""
    source_key, raw = _raw_value(key)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    _warn(source_key, raw, "is not a boolean (expected true/1/yes/on or "
          "false/0/no/off)", default)
    return default


def _get_number(key: str, default: Union[int, float], kind: type,
                min_val: Optional[float], max_val: Optional[float]):
    """Parse an int or float; fall back to ``default`` (no clamping) on error."""
    source_key, raw = _raw_value(key)
    if raw is None:
        return default
    allowed = f"allowed range: {_describe_range(min_val, max_val)}"
    try:
        result = kind(raw.strip())
    except ValueError:
        noun = "an integer" if kind is int else "a number"
        _warn(source_key, raw, f"is not {noun} ({allowed})", default)
        return default
    if not math.isfinite(result):
        _warn(source_key, raw, f"is not a finite number ({allowed})", default)
        return default
    if ((min_val is not None and result < min_val)
            or (max_val is not None and result > max_val)):
        _warn(source_key, raw, f"is out of range ({allowed})", default)
        return default
    return result


def _get_int(key: str, default: int, min_val: Optional[int] = None,
             max_val: Optional[int] = None) -> int:
    """Get an integer within the inclusive range ``[min_val, max_val]``."""
    return _get_number(key, default, int, min_val, max_val)


def _get_float(key: str, default: float, min_val: Optional[float] = None,
               max_val: Optional[float] = None) -> float:
    """Get a finite float within the inclusive range ``[min_val, max_val]``."""
    return _get_number(key, default, float, min_val, max_val)


def _get_str(key: str, default: str,
             valid_options: Optional[Sequence[str]] = None) -> str:
    """Get a string setting.

    Args:
        key: Environment variable name.
        default: Value used when unset, blank or invalid.
        valid_options: Allowed values. When given, the value is trimmed and
            matched case-insensitively, and the canonical option is returned
            (``CUDA`` -> ``cuda``); anything else uses ``default`` and is
            recorded in ``CONFIG_WARNINGS``. Without options the value is a
            free-form string (for example a model filename) and is returned
            unchanged.
    """
    source_key, raw = _raw_value(key)
    if raw is None:
        return default
    if not valid_options:
        return raw
    folded = raw.strip().casefold()
    for option in valid_options:
        if option.casefold() == folded:
            return option
    _warn(source_key, raw, f"is not one of {', '.join(valid_options)}", default)
    return default

# =============================================================================
# Processing Settings
# =============================================================================
DEBUG = _get_bool('SKIALYZE_DEBUG', False)           # True: show all logs, False: suppress logs
SHOW_GUI = _get_bool('SKIALYZE_SHOW_GUI', False)     # True: show preview window, False: headless mode
# Device preference for PyTorch inference
# - "auto": Auto-detect (priority: MPS > CUDA > CPU)
# - "mps": Force Apple Silicon GPU (macOS only)
# - "cuda": Force NVIDIA GPU (CUDA required)
# - "cpu": Force CPU (no GPU acceleration)
DEVICE_PREFERENCE = _get_str('SKIALYZE_DEVICE', 'auto',
                              valid_options=['auto', 'mps', 'cuda', 'cpu'])  # "auto" | "mps" | "cuda" | "cpu"

# =============================================================================
# Detection & Tracking Settings
# =============================================================================
YOLO_CONFIDENCE = _get_float('SKIALYZE_YOLO_CONFIDENCE', 0.3, min_val=0.0, max_val=1.0)         # YOLO detection confidence threshold (0.0-1.0)
DEEPSORT_MAX_AGE = _get_int('SKIALYZE_DEEPSORT_MAX_AGE', 30, min_val=1)         # Frames to keep track without detection
DEEPSORT_N_INIT = _get_int('SKIALYZE_DEEPSORT_N_INIT', 1, min_val=1)           # Confirmed on matched frame max(2, n) (#69)
TARGET_SELECTION_MODE = _get_str('SKIALYZE_TARGET_SELECTION_MODE', 'longest',
                                  valid_options=['longest', 'largest'])  # "longest" | "largest"
TARGET_COAST_FRAMES = _get_int('SKIALYZE_TARGET_COAST_FRAMES', 5, min_val=0)  # Frames a coasting Deep SORT track stays usable as a target (#37)
LONGEST_MIN_HEIGHT_RATIO = _get_float('SKIALYZE_LONGEST_MIN_HEIGHT_RATIO', 0.05, min_val=0.0, max_val=1.0)  # Min median bbox height of a `longest` candidate / frame height (#36)
POSE_VISIBILITY_THRESHOLD = _get_float('SKIALYZE_POSE_VISIBILITY_THRESHOLD', 0.5, min_val=0.0, max_val=1.0)  # Minimum landmark visibility for upper-body joints
POSE_VISIBILITY_THRESHOLD_LEGS = _get_float('SKIALYZE_POSE_VISIBILITY_THRESHOLD_LEGS', 0.3, min_val=0.0, max_val=1.0)  # Looser threshold for leg joints (often occluded in ski poses)
ROI_PADDING_RATIO = _get_float('SKIALYZE_ROI_PADDING', 0.3, min_val=0.0, max_val=1.0)  # ROI bbox expansion ratio for better pose accuracy

# =============================================================================
# Model Settings
# =============================================================================
YOLO_MODEL = "yolov8x.pt"           # YOLOv8 model file (person detection)

# Pose backend selection:
#   - "yolo26": YOLO26-Pose (2D COCO-17, CPU/MPS/CUDA).
#   - "sam3d":  SAM 3D Body (3D MHR-21, CUDA required).
#   - "yolo11": YOLO11-Pose (2D COCO-17, legacy output reproduction).
# Single source of truth for the accepted names; re-exported as
# ``backends.AVAILABLE_BACKENDS`` and used by ``run.py --pose-backend``,
# which overrides this value for a single run.
AVAILABLE_POSE_BACKENDS = ("yolo26", "sam3d", "yolo11")
_pose_backend_warnings_before = len(CONFIG_WARNINGS)
POSE_BACKEND = _get_str('SKIALYZE_POSE_BACKEND', 'yolo26',
                        valid_options=AVAILABLE_POSE_BACKENDS)
# Set when SKIALYZE_POSE_BACKEND was given but matches no backend. POSE_BACKEND
# then holds the default so import stays safe; backend resolution raises
# ConfigurationError with this message when the env value would be used
# (cli-and-configuration.md §3.1). Import itself never raises or prints.
# The "; using default" tail of the warning is dropped: no default is used.
POSE_BACKEND_ERROR: Optional[str] = (
    next((warning.split("; using default", 1)[0]
          for warning in CONFIG_WARNINGS[_pose_backend_warnings_before:]
          if "; using default" in warning), None)
)

# --- SAM 3D Body settings (used when POSE_BACKEND == "sam3d") ---------------
# Weights are gated on HuggingFace; request access on
# https://huggingface.co/facebook/sam-3d-body-dinov3 and authenticate
# locally with ``hf auth login`` before first run.
SAM3D_HF_REPO = _get_str(
    'SKIALYZE_SAM3D_HF_REPO', 'facebook/sam-3d-body-dinov3',
    valid_options=['facebook/sam-3d-body-dinov3', 'facebook/sam-3d-body-vith'],
)
# Toggle the hand-refinement decoder. SkiAlyze does not evaluate hand
# joints, so the cheaper body-only inference path is the default.
SAM3D_USE_HAND_REFINE = _get_bool('SKIALYZE_SAM3D_USE_HAND_REFINE', False)

# --- Ultralytics YOLO-Pose settings (yolo26 and yolo11) --------------------
# YOLO_POSE_CONFIDENCE is passed as model(conf=...) for person/instance
# detection; joint visibility filtering uses POSE_VISIBILITY_THRESHOLD(_LEGS).
# Ultralytics auto-downloads the weights on first run; SkiAlyze caches
# them under models/.
YOLO_POSE_MODEL = _get_str('SKIALYZE_YOLO_POSE_MODEL', 'yolo11x-pose.pt')
YOLO26_POSE_MODEL = _get_str('SKIALYZE_YOLO26_POSE_MODEL', 'yolo26x-pose.pt')
YOLO_POSE_CONFIDENCE = _get_float('SKIALYZE_YOLO_POSE_CONFIDENCE', 0.25,
                                   min_val=0.0, max_val=1.0)
# Apply CLAHE to the ROI before pose estimation (opt-in; can amplify snow noise).
CLAHE_ENABLED = _get_bool('SKIALYZE_CLAHE_ENABLED', False)
# Run pose estimation on the horizontal flip too and keep best-visibility
# landmarks (doubles inference cost).
FLIP_TTA_ENABLED = _get_bool('SKIALYZE_FLIP_TTA_ENABLED', False)

# =============================================================================
# Zoom Settings (Center Tracking)
# =============================================================================
ZOOM_ENABLED = _get_bool('SKIALYZE_ZOOM_ENABLED', True)           # True: enable center zoom, False: disable
ZOOM_SCALE = _get_float('SKIALYZE_ZOOM_SCALE', 1.2, min_val=1.0, max_val=5.0)              # Stored for compatibility; unused by current zoom logic
ZOOM_SMOOTHING = _get_float('SKIALYZE_ZOOM_SMOOTHING', 0.08, min_val=0.0, max_val=1.0)         # Stored for compatibility; no EMA is applied
ZOOM_PADDING = _get_float('SKIALYZE_ZOOM_PADDING', 1.0, min_val=0.5, max_val=5.0)            # Stored for compatibility; unused by current zoom logic
ZOOM_TARGET_AREA_RATIO = _get_float('SKIALYZE_ZOOM_TARGET_AREA_RATIO', 0.35, min_val=0.05, max_val=0.95)  # Target skier bbox area ratio in the output frame
ZOOM_MAX_SCALE = _get_float('SKIALYZE_ZOOM_MAX_SCALE', 5.0, min_val=1.0, max_val=20.0)  # Maximum dynamic zoom magnification

# =============================================================================
# Stabilized framing (--stabilize, docs/spec/zoom-and-rendering.md §9)
# =============================================================================
STABILIZE_CENTER_SEC = _get_float('SKIALYZE_STABILIZE_CENTER_SEC', 0.07, min_val=0.0, max_val=1.0)  # Chest smoothing time scale (s)
STABILIZE_ZOOM_SEC = _get_float('SKIALYZE_STABILIZE_ZOOM_SEC', 0.5, min_val=0.0, max_val=5.0)  # Zoom smoothing time scale (s); 0 disables
STABILIZE_MAX_EXTRA_ZOOM = _get_float('SKIALYZE_STABILIZE_MAX_EXTRA_ZOOM', 1.5, min_val=1.0, max_val=4.0)  # Extra zoom allowed to keep the chest centred

# =============================================================================
# Ski trajectory (--ski-trajectory, docs/spec/ski-trajectory.md §2)
# =============================================================================
SKI_SEG_MODEL = _get_str('SKIALYZE_SKI_SEG_MODEL', 'yolo26x-seg.pt')  # Ultralytics segmentation checkpoint under models/
SKI_SEG_CONFIDENCE = _get_float('SKIALYZE_SKI_SEG_CONFIDENCE', 0.15, min_val=0.0, max_val=1.0)  # Instance confidence for the COCO "skis" class
SKI_SMOOTH_SEC = _get_float('SKIALYZE_SKI_SMOOTH_SEC', 0.07, min_val=0.0, max_val=1.0)  # Trail smoothing time scale (s)
