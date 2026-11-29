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
from typing import Callable, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch

BBox = Tuple[int, int, int, int]

# The package attribute ``main`` is the submodule; load modules explicitly.
video_module = importlib.import_module("src.skisense.main")
image_module = importlib.import_module("src.skisense.image_processor")


class FakeCapture:
    """``cv2.VideoCapture`` replacement yielding ``frame_count`` black frames."""

    def __init__(self, frame_count: int, width: int = 64, height: int = 48,
                 fps: float = 10.0):
        self.width, self.height, self.fps = width, height, fps
        self._frames = [np.zeros((height, width, 3), np.uint8) for _ in range(frame_count)]
        self._count = frame_count
        self.released = False

    def isOpened(self) -> bool:
        return True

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

    @contextmanager
    def video(self, backend: FakeBackend, frame_count: int = 3,
              detections: Sequence[BBox] = (), zoom: bool = False,
              **overrides) -> Iterator[ExitStack]:
        """Patch ``src.skisense.main`` for one ``process_video`` call.

        ``overrides`` replace further module attributes (for example
        ``build_longest_track_plan`` or ``create_deepsort_tracker``).
        """
        with ExitStack() as stack:
            self._common(stack, video_module, backend, detections)
            enter = stack.enter_context
            enter(patch.object(video_module, "ZOOM_ENABLED", zoom))
            enter(patch.object(video_module, "SHOW_GUI", False))
            enter(patch.object(video_module.cv2, "VideoCapture",
                               side_effect=lambda _path: FakeCapture(frame_count)))
            for name, value in overrides.items():
                enter(patch.object(video_module, name, value))
            yield stack

    @contextmanager
    def image(self, backend: FakeBackend,
              detections: Sequence[BBox] = ()) -> Iterator[ExitStack]:
        """Patch ``src.skisense.image_processor`` for one ``process_image`` call."""
        with ExitStack() as stack:
            self._common(stack, image_module, backend, detections)
            yield stack

    def write_image(self, name: str, width: int = 160, height: int = 120) -> np.ndarray:
        """Write a gray test image into the input directory and return it."""
        image = np.full((height, width, 3), 128, np.uint8)
        assert video_module.cv2.imwrite(str(self.input_dir / name), image)
        return image
