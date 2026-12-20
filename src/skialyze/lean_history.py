"""Turn count, turn side and edge trace of portrait video (edge-angle.md §5, EDGE-04).

The history only reads the analyses that are already rendered, one update per
output frame, so it never changes detection, target selection or analysis.
"""
import math
from collections import deque
from typing import Deque, Optional

SMOOTHING_SECONDS = 0.1
GAP_RESET_SECONDS = 0.5
TURN_THRESHOLD = 10.0      # degrees of the smoothed lean signal
TRACE_SECONDS = 3.0


def lean_signal(analysis: Optional[dict]) -> Optional[float]:
    """Mean of the frame's available signed edge values, or None."""
    if analysis is None:
        return None
    edge = analysis.get("edge") or {}
    values = [value for value in (edge.get("left"), edge.get("right")) if value is not None]
    return sum(values) / len(values) if values else None


class LeanHistory:
    """Per-run state behind the portrait `Turn` row and edge trace."""

    def __init__(self, fps: float) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.fps = float(fps)
        self.alpha = 1.0 - math.exp(-1.0 / (SMOOTHING_SECONDS * self.fps))
        self.trace: Deque[Optional[float]] = deque(
            maxlen=max(2, round(TRACE_SECONDS * self.fps)))
        self.turn_count = 0
        self.side: Optional[str] = None
        self._average: Optional[float] = None
        self._gap_frames = 0

    def update(self, analysis: Optional[dict]) -> None:
        """Advance by one output frame."""
        value = lean_signal(analysis)
        self.trace.append(value)
        if value is None:
            self._gap_frames += 1
            if self._gap_frames / self.fps > GAP_RESET_SECONDS:
                self._average = None
            return
        self._gap_frames = 0
        if self._average is None:
            self._average = value
        else:
            self._average += self.alpha * (value - self._average)
        if self._average >= TURN_THRESHOLD:
            self._enter("right")
        elif self._average <= -TURN_THRESHOLD:
            self._enter("left")

    def _enter(self, side: str) -> None:
        if side != self.side:
            self.side = side
            self.turn_count += 1
