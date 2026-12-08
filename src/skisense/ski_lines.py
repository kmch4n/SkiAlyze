"""Reduce ski segmentation pixels to one lengthwise line per ski.

Contract: docs/spec/ski-trajectory.md §3 (SKI-02).

COCO-trained segmentation usually returns *one* mask covering both skis.
This module tries to split that mask into two lines (a two-line k-means,
"k-lines") and labels them left/right, so each ski can be drawn tip to
tail and tracked on its own.

A split is accepted only when the mask is genuinely bimodal across the
ski direction: almost no pixels may lie in the middle third between the
two fitted lines. A single ski, or two skis touching in the image, fails
this test and is reported as one ``both`` line instead of being cut in
half lengthwise.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]

MIN_SHARE = 0.2          # each ski must own this share of the pixels
MIN_LENGTH_RATIO = 0.4   # each ski line vs. the whole mask length
MAX_ANGLE_DEG = 35.0     # skis are near-parallel (allows a wedge)
MAX_MIDDLE_SHARE = 0.05  # pixels allowed in the gap between the skis
MIN_ELONGATION = 3.0


@dataclass
class SkiLine:
    """One ski (or both, when inseparable) as a lengthwise segment."""

    side: str                 # "left", "right" or "both"
    p1: Point
    p2: Point
    center: Point
    axis_deg: float           # undirected image angle in [0, 180), y down
    length_px: float
    n_px: int
    # The boot projected onto this line: the ski's own tracked point.
    anchor: Optional[Point] = None


def fit_line(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return centre, unit axis, length, elongation and residual std.

    Centre is the midpoint of the 2nd-98th percentile extent along the axis.
    """
    c = pts.mean(axis=0)
    d = pts - c
    eigvals, eigvecs = np.linalg.eigh(np.cov(d.T))
    axis = eigvecs[:, 1]
    proj = d @ axis
    lo, hi = np.percentile(proj, [2, 98])
    center = c + axis * (lo + hi) / 2.0
    normal = np.array([-axis[1], axis[0]])
    resid = float(np.std(d @ normal))
    elong = float(np.sqrt(eigvals[1] / max(eigvals[0], 1e-6)))
    return center, axis, float(hi - lo), elong, resid


def _perp_dist(pts: np.ndarray, center: np.ndarray, axis: np.ndarray) -> np.ndarray:
    normal = np.array([-axis[1], axis[0]])
    return np.abs((pts - center) @ normal)


def split_two_skis(pts: np.ndarray, iters: int = 8) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Split mask pixels into two lengthwise ski clusters, or return None."""
    if len(pts) < 40:
        return None
    center, axis, length, _, _ = fit_line(pts)
    normal = np.array([-axis[1], axis[0]])
    t = (pts - center) @ normal
    labels = t >= np.median(t)
    for _ in range(iters):
        if labels.all() or (~labels).all():
            return None
        a, b = pts[~labels], pts[labels]
        ca, ua, *_ = fit_line(a)
        cb, ub, *_ = fit_line(b)
        new = _perp_dist(pts, cb, ub) < _perp_dist(pts, ca, ua)
        if np.array_equal(new, labels):
            break
        labels = new
    a, b = pts[~labels], pts[labels]
    if min(len(a), len(b)) < MIN_SHARE * len(pts):
        return None
    ca, ua, la, ea, _ = fit_line(a)
    cb, ub, lb, eb, _ = fit_line(b)
    if min(la, lb) < MIN_LENGTH_RATIO * length or min(ea, eb) < MIN_ELONGATION:
        return None
    angle = np.degrees(np.arccos(min(1.0, abs(float(ua @ ub)))))
    if angle > MAX_ANGLE_DEG:
        return None
    # Bimodality: share of pixels in the middle third between the two lines.
    da, db = _perp_dist(pts, ca, ua), _perp_dist(pts, cb, ub)
    sep = float(np.abs((cb - ca) @ np.array([-ua[1], ua[0]])))
    if sep < 2.0:
        return None
    middle = np.abs(da - db) < sep / 3.0
    if middle.mean() > MAX_MIDDLE_SHARE:
        return None
    return a, b


def _to_line(pts: np.ndarray, side: str) -> SkiLine:
    center, axis, length, _, _ = fit_line(pts)
    half = axis * length / 2.0
    return SkiLine(
        side=side,
        p1=(float(center[0] - half[0]), float(center[1] - half[1])),
        p2=(float(center[0] + half[0]), float(center[1] + half[1])),
        center=(float(center[0]), float(center[1])),
        axis_deg=float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0),
        length_px=length,
        n_px=int(len(pts)),
    )


def project_onto(line: SkiLine, pt: Point) -> Point:
    """Project a point onto the segment ``p1-p2`` (clipped to its ends)."""
    p1, p2 = np.array(line.p1), np.array(line.p2)
    d = p2 - p1
    s = float(np.clip((np.array(pt) - p1) @ d / max(d @ d, 1e-9), 0.0, 1.0))
    q = p1 + s * d
    return float(q[0]), float(q[1])


def _seg_dist(line: SkiLine, pt: Point) -> float:
    q = project_onto(line, pt)
    return float(np.hypot(q[0] - pt[0], q[1] - pt[1]))


def build_ski_lines(instances: Sequence[np.ndarray], left_ankle: Optional[Point],
                    right_ankle: Optional[Point],
                    prev: Dict[str, Point]) -> List[SkiLine]:
    """Turn mask pixel sets near the feet into labelled ski lines.

    Args:
        instances: pixel arrays (N x 2, frame coordinates), one per mask.
        left_ankle / right_ankle: the skier's ankles, when visible.
        prev: last tracked point per side in (roughly) this frame's pixels.
    """
    groups: List[np.ndarray] = []
    elongated = [p for p in instances if len(p) >= 15 and fit_line(p)[3] >= MIN_ELONGATION]
    if len(elongated) >= 2:
        # The model already separated the skis; keep the two largest.
        groups = sorted(elongated, key=len, reverse=True)[:2]
    elif instances:
        union = np.concatenate(list(instances))
        split = split_two_skis(union)
        groups = list(split) if split else [union]
    if not groups:
        return []

    if len(groups) == 1:
        line = _to_line(groups[0], "both")
        return [line]

    a, b = _to_line(groups[0], "?"), _to_line(groups[1], "?")
    a_left = _a_is_left(a, b, left_ankle, right_ankle, prev)
    a.side, b.side = ("left", "right") if a_left else ("right", "left")
    return [a, b]


def _a_is_left(a: SkiLine, b: SkiLine, la: Optional[Point], ra: Optional[Point],
               prev: Dict[str, Point]) -> bool:
    """Decide whether line ``a`` is the left ski.

    Ankles sit above the skis, so their distance to either line carries a
    common offset. Their *order* across the ski direction does not, and it
    must match the order of the two lines.
    """
    axis = np.radians(a.axis_deg)
    normal = np.array([-np.sin(axis), np.cos(axis)])
    oa, ob = float(np.array(a.center) @ normal), float(np.array(b.center) @ normal)
    if la is not None and ra is not None:
        sl, sr = float(np.array(la) @ normal), float(np.array(ra) @ normal)
        if abs(sl - sr) > 0.5 * abs(oa - ob):
            return (sl - sr) * (oa - ob) > 0
    if "left" in prev and "right" in prev:
        keep = _seg_dist(a, prev["left"]) + _seg_dist(b, prev["right"])
        swap = _seg_dist(a, prev["right"]) + _seg_dist(b, prev["left"])
        return keep <= swap
    if la is not None or ra is not None:
        ankle, is_left = (la, True) if la is not None else (ra, False)
        nearer_a = _seg_dist(a, ankle) <= _seg_dist(b, ankle)
        return nearer_a == is_left
    return a.center[0] <= b.center[0]


def side_points(lines: List[SkiLine], left_ankle: Optional[Point],
                right_ankle: Optional[Point]) -> Dict[str, Point]:
    """Tracked point per ski: its boot projected onto its own line.

    When the skis are inseparable (one ``both`` line) each ankle is
    projected onto that shared line. There is a single definition: a side
    without a visible ankle yields no point, rather than switching to the
    line midpoint (the midpoint jumps along the ski as tips and tails
    appear and disappear, which made the track jagged).
    """
    out: Dict[str, Point] = {}
    ankles = {"left": left_ankle, "right": right_ankle}
    for line in lines:
        if line.side == "both":
            for side, ankle in ankles.items():
                if ankle is not None:
                    out[side] = project_onto(line, ankle)
        elif ankles[line.side] is not None:
            out[line.side] = project_onto(line, ankles[line.side])
            line.anchor = out[line.side]
    return out
