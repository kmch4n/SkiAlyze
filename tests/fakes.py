"""Shared fakes and a pipeline harness for orchestration tests.

Not a test module: ``unittest`` discovery only collects ``test_*.py``. Use
``PipelineHarness`` to run ``process_video`` / ``process_image`` on CPU with
mocked capture, detector and pose backend, writing only to a temporary
directory (docs/spec/change-protocol.md test lifecycle, Issue #28).
"""
import importlib
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort

from src.skialyze.pose_topology import COCO_17

BBox = Tuple[int, int, int, int]

# The package attribute ``main`` is the submodule; load modules explicitly.
video_module = importlib.import_module("src.skialyze.main")
image_module = importlib.import_module("src.skialyze.image_processor")


class FakeLandmark:
    """Minimal landmark with normalized ROI ``x``/``y`` and ``visibility``."""

    def __init__(self, x: float, y: float, visibility: float = 1.0):
        self.x, self.y, self.visibility = x, y, visibility


def coco_pose(bbox: BBox,
              analysis: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return a backend ``(entry, analysis)`` pair with a vertical COCO-17 skeleton."""
    landmarks = [FakeLandmark(0.5, 0.05 + 0.05 * i) for i in range(COCO_17.num_landmarks)]
    entry = {"landmarks": landmarks, "bbox": tuple(bbox),
             "detection_bbox": tuple(bbox), "topology": COCO_17}
    return entry, analysis


class FakeTracker:
    """Deep SORT stub whose ``update_tracks`` returns fixed ``tracks``."""

    def __init__(self, tracks: Sequence[Any] = ()):
        self._tracks = list(tracks)
        self.update_calls = 0

    def update_tracks(self, detections, frame=None) -> List[Any]:
        self.update_calls += 1
        return list(self._tracks)


class EmbeddingFreeTracker:
    """The installed Deep SORT with fixed appearance embeddings.

    No embedder weights are loaded; confirmation, matching, Kalman prediction
    and ``to_ltrb(orig=...)`` are the library's own (#69, #70).
    """

    def __init__(self, n_init: int = 1, max_age: int = 30):
        self._tracker = DeepSort(max_age=max_age, n_init=n_init, embedder=None)

    def update_tracks(self, detections, frame=None):
        embeds = [np.ones(8, np.float32) for _ in detections]
        return self._tracker.update_tracks(detections, embeds=embeds)


class FakeTrack:
    """Deep SORT track stand-in whose detection and prediction can differ.

    ``to_ltrb()`` returns the Kalman box ``predicted`` (default ``detection``);
    ``to_ltrb(orig=True, orig_strict=True)`` returns ``detection`` on a matched
    frame and ``None`` while coasting, like ``deep_sort_realtime``.
    """

    def __init__(self, track_id, detection: Optional[BBox], predicted: Optional[BBox] = None,
                 coasting: int = 0, confirmed: bool = True):
        self.track_id = track_id
        self.detection = detection if coasting == 0 else None
        self.predicted = predicted or detection
        self.time_since_update = coasting
        self._confirmed = confirmed

    def is_confirmed(self) -> bool:
        return self._confirmed

    def to_ltrb(self, orig: bool = False, orig_strict: bool = False):
        box = self.predicted
        if orig:
            if self.detection is not None:
                box = self.detection
            elif orig_strict:
                return None
        x, y, w, h = box
        return (x, y, x + w, y + h)


class FakeCapture:
    """``cv2.VideoCapture`` replacement yielding ``frame_count`` black frames."""

    def __init__(self, frame_count: int, width: int = 64, height: int = 48,
                 fps: float = 10.0, opened: bool = True):
        self.width, self.height, self.fps = width, height, fps
        self._frames = [np.zeros((height, width, 3), np.uint8) for _ in range(frame_count)]
        self._count = frame_count
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop):
        cv2 = video_module.cv2
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FRAME_COUNT: self._count,
        }.get(prop, 0)

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def release(self) -> None:
        self.released = True


class FakeBackend:
    """Pose backend stub recording calls; returns no pose unless configured."""

    display_name = "Fake backend"

    def __init__(self,
                 estimate: Optional[Callable] = None,
                 estimate_full_frame: Optional[Callable] = None):
        self._estimate = estimate or (lambda frame, bbox: (None, None))
        self._full_frame = estimate_full_frame or (lambda frame: [])
        self.estimate_calls: List[BBox] = []
        self.full_frame_calls = 0
        self.closed = False

    def estimate(self, frame, bbox, timestamp_ms=None):
        self.estimate_calls.append(tuple(bbox))
        return self._estimate(frame, bbox)

    def estimate_full_frame(self, frame):
        self.full_frame_calls += 1
        return self._full_frame(frame)

    def close(self) -> None:
        self.closed = True


class PipelineHarness:
    """Temporary input/output roots plus patch sets for the two pipelines."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.input_dir = root / "input"
        self.output_dir = root / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()
        self.logs: List[str] = []
        self.captures: List[FakeCapture] = []

    def cleanup(self) -> None:
        self._tmp.cleanup()

    def run_dirs(self) -> List[Path]:
        """Return the per-run output directories created so far."""
        return sorted(p for p in self.output_dir.iterdir() if p.is_dir())

    def _common(self, stack: ExitStack, module, backend, detections) -> None:
        enter = stack.enter_context
        enter(patch.object(module, "INPUT_DIR", str(self.input_dir)))
        enter(patch.object(module, "OUTPUT_DIR", str(self.output_dir)))
        enter(patch.object(module, "resolve_device",
                           return_value=(torch.device("cpu"), False, "cpu")))
        enter(patch.object(module, "get_backend", return_value=backend))
        enter(patch.object(module, "log_message", side_effect=self.logs.append))
        enter(patch.object(module, "load_yolo_model", return_value=object()))
        enter(patch.object(module, "run_yolo_detection",
                           return_value=list(detections)))

    def _new_capture(self, frame_count: int, width: int, height: int,
                     fps: float, opened: bool = True) -> FakeCapture:
        capture = FakeCapture(frame_count, width=width, height=height, fps=fps,
                              opened=opened)
        self.captures.append(capture)
        return capture

    @contextmanager
    def video(self, backend: FakeBackend, frame_count: int = 3,
              detections: Sequence[BBox] = (), zoom: bool = False,
              width: int = 64, height: int = 48, fps: float = 10.0,
              capture_opened: bool = True,
              **overrides: Any) -> Iterator[ExitStack]:
        """Patch ``src.skialyze.main`` for one ``process_video`` call.

        Every ``cv2.VideoCapture`` call (including the ``longest`` pre-scan)
        gets a new ``FakeCapture`` appended to ``self.captures``. Deep SORT is
        replaced by an empty ``FakeTracker`` and ``TARGET_SELECTION_MODE`` is
        pinned to the documented default ``longest``, so a developer's ``.env``
        cannot change the path taken when ``target_mode`` is omitted.
        ``overrides`` replace these defaults or further module attributes (for
        example ``build_longest_track_plan`` or ``create_deepsort_tracker``).
        """
        attributes: Dict[str, Any] = {
            "create_deepsort_tracker": lambda _device: FakeTracker(),
            "TARGET_SELECTION_MODE": "longest",
        }
        attributes.update(overrides)
        with ExitStack() as stack:
            self._common(stack, video_module, backend, detections)
            enter = stack.enter_context
            enter(patch.object(video_module, "ZOOM_ENABLED", zoom))
            enter(patch.object(video_module, "SHOW_GUI", False))
            enter(patch.object(
                video_module.cv2, "VideoCapture",
                side_effect=lambda _path: self._new_capture(
                    frame_count, width, height, fps, capture_opened),
            ))
            for name, value in attributes.items():
                enter(patch.object(video_module, name, value))
            yield stack

    @contextmanager
    def image(self, backend: FakeBackend, detections: Sequence[BBox] = (),
              **overrides: Any) -> Iterator[ExitStack]:
        """Patch ``src.skialyze.image_processor`` for one ``process_image`` call.

        ``overrides`` replace further module attributes (for example
        ``draw_info_panel``).
        """
        with ExitStack() as stack:
            self._common(stack, image_module, backend, detections)
            for name, value in overrides.items():
                stack.enter_context(patch.object(image_module, name, value))
            yield stack

    def write_image(self, name: str, width: int = 160, height: int = 120) -> np.ndarray:
        """Write a gray test image into the input directory and return it."""
        image = np.full((height, width, 3), 128, np.uint8)
        path = self.input_dir / name
        if not video_module.cv2.imwrite(str(path), image):
            raise RuntimeError(f"could not write test image: {path}")
        return image

    def write_stub_video(self, name: str) -> Path:
        """Write placeholder bytes as an input video; frames come from ``FakeCapture``.

        ``process_video`` copies the input file, so it must exist on disk.
        """
        path = self.input_dir / name
        path.write_bytes(b"placeholder video bytes")
        return path
