"""Stabilized crops for two-pass video output.

Contract: docs/spec/zoom-and-rendering.md §9 (STAB-01).

The one-pass renderer recomputes its crop every frame, so pose and
detection jitter shake the whole picture. With the whole clip known, the
crop centre follows the chest smoothed in the camera-compensated reference
frame and the crop width is smoothed over time.
"""
from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .camera_motion import project
from .trajectory_smoothing import smooth_trajectory, spline_smooth, value_at

Crop = Tuple[float, float, float, float]  # x1, y1, x2, y2 in source pixels
Point = Tuple[float, float]

#: The chest-centred crop keeps the feet in the upper 95 % of the output.
FEET_HALF_HEIGHT = 0.45
MIN_RUN_FRAMES = 6


@dataclass(frozen=True)
class StabilizeSettings:
    center_sec: float = 0.07
    zoom_sec: float = 0.5
    max_extra_zoom: float = 1.5


@dataclass
class FramingInput:
    """What one frame contributes to the stabilized crop."""

    product_crop: Crop
    chest: Optional[Point]      # torso centre in source pixels
    feet_y: Optional[float]     # bottom of the selected box
    h_to_ref: np.ndarray
    segment: int
    identity: Optional[Hashable]


def smoothed_chest(frames: Sequence[FramingInput], fps: float,
                   center_sec: float) -> List[Optional[Point]]:
    """Chest per frame, smoothed per (segment, identity) in reference space (rule 2)."""
    samples: Dict[Tuple[int, Hashable], list] = {}
    for index, f in enumerate(frames):
        if f.chest is not None and f.identity is not None:
            samples.setdefault((f.segment, f.identity), []).append(
                (index, *project(f.h_to_ref, f.chest)))
    pieces = {key: smooth_trajectory(v, fps, smooth_sec=center_sec)
              for key, v in samples.items()}
    out: List[Optional[Point]] = []
    for index, f in enumerate(frames):
        ref = value_at(pieces.get((f.segment, f.identity), []), index)
        out.append(project(np.linalg.inv(f.h_to_ref), ref) if ref is not None else None)
    return out


def stabilized_crops(frames: Sequence[FramingInput], source_width: int, source_height: int,
                     output_width: int, output_height: int, base_width: float, fps: float,
                     settings: StabilizeSettings = StabilizeSettings(),
                     portrait: bool = False) -> List[Crop]:
    """Per-frame crops of the output aspect, inside the source (rules 1-5)."""
    if not frames:
        return []
    aspect = output_width / output_height
    raw = np.array([f.product_crop for f in frames], float)
    chest = smoothed_chest(frames, fps, settings.center_sec)
    cx = np.array([c[0] if c else (q[0] + q[2]) / 2 for c, q in zip(chest, raw)])
    cy = np.array([c[1] if c else (q[1] + q[3]) / 2 for c, q in zip(chest, raw)])
    sw, sh = float(source_width), float(source_height)
    # Rule 3: widest chest-centred crop inside the source, and the feet limit.
    fit_w = np.minimum.reduce([2 * cx, 2 * (sw - cx), 2 * cy * aspect, 2 * (sh - cy) * aspect])
    want_w = np.minimum(raw[:, 2] - raw[:, 0], base_width)
    feet_y = np.array([f.feet_y if f.feet_y is not None else -np.inf for f in frames])
    feet_w = np.maximum(feet_y - cy, 0.0) / FEET_HALF_HEIGHT * aspect
    floor_w = np.maximum(want_w / settings.max_extra_zoom, feet_w)
    logw = np.log(np.maximum(np.minimum(want_w, np.maximum(fit_w, floor_w)), 1.0))
    # Rule 4: smooth log width per run of (segment, identity).
    keys, identity = [], None
    for f in frames:
        if f.identity is not None:
            identity = f.identity
        keys.append((f.segment, identity))
    start = 0
    for i in range(1, len(frames) + 1):
        if i < len(frames) and keys[i] == keys[start]:
            continue
        if settings.zoom_sec > 0 and i - start >= MIN_RUN_FRAMES:
            logw[start:i] = spline_smooth(logw[start:i], fps, settings.zoom_sec)
        start = i
    # Rule 5: the feet win over smoothing; never wider than the base, clamped.
    cw = np.minimum(np.maximum(np.exp(logw), feet_w), min(base_width, sw, sh * aspect))
    ch = cw / aspect
    x1 = np.clip(cx - cw / 2, 0.0, sw - cw)
    y1 = np.clip(cy - ch / 2, 0.0, sh - ch)
    crops = [tuple(map(float, c)) for c in np.stack([x1, y1, x1 + cw, y1 + ch], axis=1)]
    # The opening unselected frame can borrow the next crop without borrowing
    # that frame's target or pose (STAB-03).
    if (portrait and len(frames) > 1
            and frames[0].identity is None and frames[0].chest is None
            and frames[1].identity is not None and frames[1].chest is not None
            and frames[0].segment == frames[1].segment):
        crops[0] = crops[1]
    return crops
