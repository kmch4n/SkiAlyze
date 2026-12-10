"""Frame-to-frame camera motion and per-shot reference frames.

Contract: docs/spec/ski-trajectory.md §4 (SKI-03).

Handheld ski footage is mostly a camera that pans and zooms in place.
Background features are tracked with pyramidal Lucas-Kanade on a
CLAHE-enhanced, downscaled grey image with people masked out, and a 4-DOF
similarity maps each frame onto the previous one. Chaining these maps
every frame of a shot ("segment") into the shot's first frame. A full
homography is not used: chained over hundreds of frames its perspective
terms diverge.
"""
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._logging import SuppressStderr

with SuppressStderr():
    import cv2

BBox = Tuple[float, float, float, float]  # x, y, w, h in source pixels
Point = Tuple[float, float]

WORK_WIDTH = 960
MIN_INLIERS = 30
MAX_CORNERS = 1200
RANSAC_PX = 2.0
PERSON_DILATE = 0.4
PERSON_DILATE_BELOW = 0.3
MAX_SCALE_CHANGE = 1.25
MAX_SHIFT_RATIO = 0.25


@dataclass
class MotionResult:
    """Outcome of one frame-to-frame estimate."""

    ok: bool
    inliers: int
    # Maps current-frame source pixels to previous-frame source pixels.
    homography: Optional[np.ndarray]


def project(h: np.ndarray, pt: Point) -> Point:
    """Apply a 3x3 transform to one point."""
    v = h @ np.array([pt[0], pt[1], 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def project_many(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 transform to an ``(N, 2)`` array."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    v = np.c_[pts, np.ones(len(pts))] @ h.T
    return v[:, :2] / v[:, 2:3]


def plausible(h: np.ndarray, width: int, height: int) -> bool:
    """Reject an inter-frame transform that looks like a scene cut.

    The frame area may change by at most ``MAX_SCALE_CHANGE**2`` either way
    and the frame centre may move by at most ``MAX_SHIFT_RATIO * width``.
    """
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    moved = project_many(h, corners)
    if not np.all(np.isfinite(moved)):
        return False
    area = cv2.contourArea(moved.astype(np.float32))
    ratio = area / float(width * height)
    if area <= 0 or not (1 / MAX_SCALE_CHANGE ** 2 <= ratio <= MAX_SCALE_CHANGE ** 2):
        return False
    shift = np.linalg.norm(moved.mean(axis=0) - corners.mean(axis=0))
    return bool(shift <= MAX_SHIFT_RATIO * width)


class CameraMotionEstimator:
    """Estimates ``H_cur->prev`` between consecutive frames."""

    def __init__(self, work_width: int = WORK_WIDTH, min_inliers: int = MIN_INLIERS) -> None:
        self.work_width = work_width
        self.min_inliers = min_inliers
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self._scale = 1.0

    def _prepare(self, frame: np.ndarray, boxes: Iterable[BBox]):
        h, w = frame.shape[:2]
        self._scale = min(1.0, self.work_width / w)
        size = (max(1, int(w * self._scale)), max(1, int(h * self._scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = self._clahe.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        mask = np.full(gray.shape, 255, np.uint8)
        for x, y, bw, bh in boxes:
            # Extra room below the box covers skis and snow spray.
            p1 = (int((x - bw * PERSON_DILATE) * self._scale),
                  int((y - bh * PERSON_DILATE) * self._scale))
            p2 = (int((x + bw * (1 + PERSON_DILATE)) * self._scale),
                  int((y + bh * (1 + PERSON_DILATE + PERSON_DILATE_BELOW)) * self._scale))
            cv2.rectangle(mask, p1, p2, 0, -1)
        return gray, mask

    def update(self, frame: np.ndarray, exclude_boxes: Iterable[BBox]) -> MotionResult:
        """Estimate this frame's motion against the previous ``update`` frame."""
        gray, mask = self._prepare(frame, list(exclude_boxes))
        prev_gray, prev_mask = self._prev_gray, self._prev_mask
        self._prev_gray, self._prev_mask = gray, mask
        if prev_gray is None or prev_gray.shape != gray.shape:
            return MotionResult(False, 0, None)

        pts0 = cv2.goodFeaturesToTrack(prev_gray, MAX_CORNERS, 0.005, 7, mask=prev_mask)
        if pts0 is None or len(pts0) < self.min_inliers:
            return MotionResult(False, 0, None)
        lk = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts0, None, **lk)
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, pts1, None, **lk)
        fb_err = np.linalg.norm((pts0 - back).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.0)
        p0, p1 = pts0[good].reshape(-1, 2), pts1[good].reshape(-1, 2)
        # Drop points that land on a person in the current frame.
        inside = mask[np.clip(p1[:, 1].astype(int), 0, mask.shape[0] - 1),
                      np.clip(p1[:, 0].astype(int), 0, mask.shape[1] - 1)] > 0
        p0, p1 = p0[inside], p1[inside]
        if len(p0) < self.min_inliers:
            return MotionResult(False, 0, None)

        affine, inliers = cv2.estimateAffinePartial2D(
            p1, p0, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
        n_inliers = int(inliers.sum()) if inliers is not None else 0
        if affine is None or n_inliers < self.min_inliers:
            return MotionResult(False, n_inliers, None)
        h_small = np.vstack([affine, [0.0, 0.0, 1.0]])
        s = np.diag([self._scale, self._scale, 1.0])
        h_full = np.linalg.inv(s) @ h_small @ s
        return MotionResult(True, n_inliers, h_full / h_full[2, 2])


@dataclass
class CameraStep:
    """Per-frame camera state: segment and the map into its reference frame."""

    segment: int
    camera_ok: bool
    h_to_ref: np.ndarray
    inliers: int


class CameraMotionTracker:
    """Chains frame-to-frame estimates into per-segment reference frames."""

    def __init__(self, width: int, height: int,
                 estimator: Optional[CameraMotionEstimator] = None) -> None:
        self.width = width
        self.height = height
        self.estimator = estimator or CameraMotionEstimator()
        self._segment = -1
        self._h_to_ref = np.eye(3)

    def step(self, frame: np.ndarray, exclude_boxes: Sequence[BBox]) -> CameraStep:
        """Update with the next decoded frame."""
        result = self.estimator.update(frame, exclude_boxes)
        if (self._segment >= 0 and result.ok
                and plausible(result.homography, self.width, self.height)):
            self._h_to_ref = self._h_to_ref @ result.homography
            return CameraStep(self._segment, True, self._h_to_ref.copy(), result.inliers)
        self._segment += 1
        self._h_to_ref = np.eye(3)
        return CameraStep(self._segment, False, self._h_to_ref.copy(), result.inliers)


def segment_lengths(segments: Sequence[int]) -> List[int]:
    """Frame count per segment id (ids are consecutive from 0)."""
    counts: List[int] = []
    for seg in segments:
        while len(counts) <= seg:
            counts.append(0)
        counts[seg] += 1
    return counts
