import math

import numpy as np

from typing import Dict, Optional

from .pose_topology import MHR_BODY, PoseTopology

# Scoring semantics revision (docs/spec/pose-scoring.md §7). Revision 3
# makes degenerate and non-finite geometry N/A (Issue #25).
SCORE_VERSION = 3

# Landmarks commonly occluded in ski poses; re-exported for callers that
# import this constant directly.
LEG_LANDMARK_INDICES = MHR_BODY.leg_indices

# Color definitions (BGR format)
COLORS = {
    'good': (0, 255, 0),      # Green
    'warning': (0, 255, 255), # Yellow
    'bad': (0, 0, 255),       # Red
    'info': (255, 255, 255)   # White
}


def _finite_point(point) -> Optional[np.ndarray]:
    """Return ``point`` as a float array, or None if missing or non-finite."""
    if point is None:
        return None
    array = np.asarray(point, dtype=float)
    if not np.all(np.isfinite(array)):
        return None
    return array


def calculate_angle(a, b, c) -> Optional[float]:
    """Return the angle at vertex ``b`` of ``a-b-c`` in degrees, or None.

    Works for 2D and 3D points. Returns None (an ``N/A`` metric) when a
    point is missing or non-finite, or a vector has zero length
    (docs/spec/pose-scoring.md §2.1, Issue #25).
    """
    points = [_finite_point(p) for p in (a, b, c)]
    if any(p is None for p in points):
        return None
    a, b, c = points

    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return None

    cosine_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine_angle)))


def calculate_horizontal_angle(p1, p2):
    """Return the signed tilt of the undirected line p1-p2 from horizontal.

    The magnitude does not depend on which point lies on the image left,
    so a level shoulder line reads 0 degrees in frontal and back views
    alike (Issue #12).

    Parameters:
        p1: Image point (x, y), the left shoulder for shoulder tilt
        p2: Image point (x, y), the right shoulder for shoulder tilt

    Returns:
        Angle in degrees within [-90, 90]; positive when p2 is higher on
        screen (smaller image y) than p1. None when a point is missing or
        non-finite, or the points coincide.
    """
    p1, p2 = _finite_point(p1), _finite_point(p2)
    if p1 is None or p2 is None:
        return None
    dx = p2[0] - p1[0]
    dy = p1[1] - p2[1]
    if dx == 0 and dy == 0:
        # Coincident points have no direction (revision 3, Issue #25).
        return None
    return math.degrees(math.atan2(dy, abs(dx)))


def get_landmark_point(landmarks, index, width, height):
    """Return ROI-pixel ``(x, y)`` coordinates for a landmark.

    Landmarks expose ``x`` and ``y`` normalised to the padded bbox, so
    callers multiply by the bbox dimensions to recover pixel coordinates
    suitable for drawing or 2D image-plane measurements such as shoulder
    tilt. Returns None for a non-finite coordinate.
    """
    landmark = landmarks[index]
    x, y = landmark.x * width, landmark.y * height
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (int(x), int(y))


def get_landmark_point_3d(landmarks, index):
    """Return ``(x3d, y3d, z3d)`` in the backend's 3D frame.

    SAM 3D Body emits keypoints in MHR camera-space metres. The exact
    units do not matter for angle calculations because ``calculate_angle``
    works on direction vectors. Returns ``None`` when the landmark lacks
    3D coordinates (e.g. a legacy 2D backend).
    """
    landmark = landmarks[index]
    if not hasattr(landmark, "x3d"):
        return None
    return (landmark.x3d, landmark.y3d, landmark.z3d)


def _midpoint(p1, p2):
    """Return the midpoint of two 2D points, or None if either is missing."""
    if p1 is None or p2 is None:
        return None
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def is_landmark_visible(landmarks, index: int, threshold: float) -> bool:
    """Check if a landmark meets the visibility threshold."""
    return landmarks[index].visibility >= threshold


# Profile-view gate of the edge-angle indicator: hip width over leg length
# below this ratio hides both legs (docs/spec/edge-angle.md §2).
EDGE_MIN_HIP_RATIO = 0.175


def _point_2d(landmarks, index, width, height) -> Optional[np.ndarray]:
    """Float ROI-pixel ``(x, y)`` of a landmark, or None if non-finite."""
    landmark = landmarks[index]
    return _finite_point((landmark.x * width, landmark.y * height))


def tilt(start, end) -> Optional[float]:
    """Signed angle of start->end from the image's up direction, in degrees.

    Positive when ``end`` is to the right of ``start`` on screen. None when a
    point is missing, the vector has zero length, or ``end`` is below
    ``start`` (more than 90 degrees from up).
    """
    start, end = _finite_point(start), _finite_point(end)
    if start is None or end is None:
        return None
    dx, dy = end[0] - start[0], end[1] - start[1]
    if dx == 0 and dy == 0:
        return None
    angle = math.degrees(math.atan2(dx, -dy))
    return angle if abs(angle) <= 90.0 else None


def shin_tilt(ankle, knee) -> Optional[float]:
    """Signed lean of ankle->knee from the image vertical (edge-angle.md §2)."""
    return tilt(ankle, knee)


def _visible_points(landmarks, width, height, topology: PoseTopology,
                    thresholds: Dict[str, float]) -> Dict[str, Optional[np.ndarray]]:
    """2D ROI-pixel points of the named landmarks that reach their threshold."""
    idx = topology.indices
    points = {}
    for name, threshold in thresholds.items():
        i = idx[name]
        visible = is_landmark_visible(landmarks, i, threshold)
        points[name] = _point_2d(landmarks, i, width, height) if visible else None
    return points


def _profile_view(points: Dict[str, Optional[np.ndarray]]) -> bool:
    """Hip width over mean leg length below EDGE_MIN_HIP_RATIO (edge-angle.md §2)."""
    legs = [float(np.linalg.norm(points[f"{s}_hip"] - points[f"{s}_ankle"]))
            for s in ("left", "right")
            if points[f"{s}_hip"] is not None and points[f"{s}_ankle"] is not None]
    if points["left_hip"] is None or points["right_hip"] is None or not legs:
        return False
    leg_length = sum(legs) / len(legs)
    hip_width = float(np.linalg.norm(points["left_hip"] - points["right_hip"]))
    return leg_length > 0 and hip_width / leg_length < EDGE_MIN_HIP_RATIO


LEG_POINTS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")


def edge_angles(landmarks, width, height, topology: PoseTopology,
                visibility_threshold_legs: float) -> dict:
    """Per-leg signed edge-angle indicator (docs/spec/edge-angle.md §2).

    Always 2D, also for 3D topologies, so values stay comparable across
    backends. Not graded: it never affects the score.
    """
    points = _visible_points(landmarks, width, height, topology,
                             {name: visibility_threshold_legs for name in LEG_POINTS})
    if _profile_view(points):
        return {"left": None, "right": None}
    return {side: shin_tilt(points[f"{side}_ankle"], points[f"{side}_knee"])
            for side in ("left", "right")}


def _pair_midpoint(points, joint: str) -> Optional[np.ndarray]:
    left, right = points[f"left_{joint}"], points[f"right_{joint}"]
    if left is None or right is None:
        return None
    return (left + right) / 2


def body_lean(landmarks, width, height, topology: PoseTopology,
              visibility_threshold: float, visibility_threshold_legs: float) -> dict:
    """Signed whole-body inclination and angulation (docs/spec/edge-angle.md §4).

    2D like the edge indicator and not graded.
    """
    thresholds = {name: visibility_threshold_legs for name in LEG_POINTS}
    thresholds.update(left_shoulder=visibility_threshold, right_shoulder=visibility_threshold)
    points = _visible_points(landmarks, width, height, topology, thresholds)
    if _profile_view(points):
        return {"inclination": None, "angulation": None}
    ankle, hip, shoulder = (_pair_midpoint(points, joint) for joint in ("ankle", "hip", "shoulder"))
    inclination = tilt(ankle, shoulder) if ankle is not None and shoulder is not None else None
    angulation = None
    if ankle is not None and hip is not None and shoulder is not None:
        leg, torso = tilt(ankle, hip), tilt(hip, shoulder)
        if leg is not None and torso is not None:
            angulation = (leg - torso) * (1.0 if leg >= 0 else -1.0)
    return {"inclination": inclination, "angulation": angulation}


def evaluate_knee_angle(angle):
    """
    Evaluate knee bend angle

    Good skiing posture: 90-120 degrees
    """
    if 90 <= angle <= 120:
        return 'good', "Good"
    elif 80 <= angle < 90 or 120 < angle <= 140:
        return 'warning', "Caution"
    else:
        return 'bad', "Fix"


def evaluate_hip_angle(angle):
    """
    Evaluate hip angle (forward lean)

    Good skiing posture: 100-130 degrees
    """
    if 100 <= angle <= 130:
        return 'good', "Good"
    elif 90 <= angle < 100 or 130 < angle <= 150:
        return 'warning', "Caution"
    else:
        return 'bad', "Fix"


def evaluate_shoulder_tilt(angle):
    """
    Evaluate shoulder tilt

    Good balance: 0-10 degrees
    """
    abs_angle = abs(angle)
    if abs_angle <= 10:
        return 'good', "Good"
    elif abs_angle <= 20:
        return 'warning', "Tilted"
    else:
        return 'bad', "Over-tilt"


def evaluate_ankle_angle(angle):
    """
    Evaluate ankle angle (forward pressure on boots)

    Good skiing posture: 70-90 degrees
    """
    if 70 <= angle <= 90:
        return 'good', "Good"
    elif 90 < angle <= 110:
        return 'warning', "Caution"
    else:
        return 'bad', "Fix"


def analyze_ski_pose(
    landmarks,
    width,
    height,
    visibility_threshold: float = 0.5,
    visibility_threshold_legs: float = None,
    topology: PoseTopology = MHR_BODY,
):
    """
    Analyze ski posture and return angle measurements.

    Parameters:
        landmarks: List of pose landmarks from a backend
        width: ROI width
        height: ROI height
        visibility_threshold: Minimum visibility for upper-body landmarks
        visibility_threshold_legs: Minimum visibility for leg landmarks.
            Falls back to ``visibility_threshold`` when None.
        topology: Pose topology describing the landmark layout. Determines
            which indices to sample and whether ankle angle evaluation is
            possible (requires ``topology.has_foot``).

    Returns:
        dict with angles / evaluations / score / shoulder_center and the
        ungraded per-leg ``edge`` indicator and body ``lean``
    """
    if len(landmarks) < topology.num_landmarks:
        return None

    if visibility_threshold_legs is None:
        visibility_threshold_legs = visibility_threshold

    idx = topology.indices
    leg_indices = topology.leg_indices

    results = {
        'angles': {},
        'evaluations': {},
        'score': 0,
    }

    # 2D image-plane points: used for shoulder tilt, zoom targets, and
    # backends that do not provide 3D coordinates.
    left_shoulder = get_landmark_point(landmarks, idx["left_shoulder"], width, height)
    right_shoulder = get_landmark_point(landmarks, idx["right_shoulder"], width, height)
    left_hip = get_landmark_point(landmarks, idx["left_hip"], width, height)
    right_hip = get_landmark_point(landmarks, idx["right_hip"], width, height)

    def _angle_point(index: int):
        """Pick 3D coords for true joint angles when the topology is 3D."""
        if topology.is_3d:
            point = get_landmark_point_3d(landmarks, index)
            if point is not None:
                return point
        return get_landmark_point(landmarks, index, width, height)

    ls_a = _angle_point(idx["left_shoulder"])
    rs_a = _angle_point(idx["right_shoulder"])
    lh_a = _angle_point(idx["left_hip"])
    rh_a = _angle_point(idx["right_hip"])
    lk_a = _angle_point(idx["left_knee"])
    rk_a = _angle_point(idx["right_knee"])
    la_a = _angle_point(idx["left_ankle"])
    ra_a = _angle_point(idx["right_ankle"])

    if topology.has_foot:
        lf_a = _angle_point(idx["left_foot"])
        rf_a = _angle_point(idx["right_foot"])
    else:
        lf_a = None
        rf_a = None

    def _visible(*indices: int) -> bool:
        for i in indices:
            threshold = (
                visibility_threshold_legs if i in leg_indices
                else visibility_threshold
            )
            if not is_landmark_visible(landmarks, i, threshold):
                return False
        return True

    left_knee_angle = (
        calculate_angle(lh_a, lk_a, la_a)
        if _visible(idx["left_hip"], idx["left_knee"], idx["left_ankle"]) else None
    )
    right_knee_angle = (
        calculate_angle(rh_a, rk_a, ra_a)
        if _visible(idx["right_hip"], idx["right_knee"], idx["right_ankle"]) else None
    )
    left_hip_angle = (
        calculate_angle(ls_a, lh_a, lk_a)
        if _visible(idx["left_shoulder"], idx["left_hip"], idx["left_knee"]) else None
    )
    right_hip_angle = (
        calculate_angle(rs_a, rh_a, rk_a)
        if _visible(idx["right_shoulder"], idx["right_hip"], idx["right_knee"]) else None
    )
    # Shoulder tilt is intentionally evaluated in the 2D image plane:
    # it expresses the camera-perceived horizon tilt that the viewer
    # sees in the output frame.
    shoulder_tilt = (
        calculate_horizontal_angle(left_shoulder, right_shoulder)
        if _visible(idx["left_shoulder"], idx["right_shoulder"]) else None
    )

    if topology.has_foot:
        left_ankle_angle = (
            calculate_angle(lk_a, la_a, lf_a)
            if _visible(idx["left_knee"], idx["left_ankle"], idx["left_foot"]) else None
        )
        right_ankle_angle = (
            calculate_angle(rk_a, ra_a, rf_a)
            if _visible(idx["right_knee"], idx["right_ankle"], idx["right_foot"]) else None
        )
    else:
        # Topology has no foot landmark; ankle-angle scoring is unavailable.
        left_ankle_angle = None
        right_ankle_angle = None

    results['angles'] = {
        'left_knee': left_knee_angle if left_knee_angle is not None else 0.0,
        'right_knee': right_knee_angle if right_knee_angle is not None else 0.0,
        'left_hip': left_hip_angle if left_hip_angle is not None else 0.0,
        'right_hip': right_hip_angle if right_hip_angle is not None else 0.0,
        'shoulder_tilt': shoulder_tilt if shoulder_tilt is not None else 0.0,
        'left_ankle': left_ankle_angle if left_ankle_angle is not None else 0.0,
        'right_ankle': right_ankle_angle if right_ankle_angle is not None else 0.0,
    }

    evaluations = {}
    score_total = 0
    score_count = 0

    def _grade(angle_value, evaluator_fn, key):
        nonlocal score_total, score_count
        if angle_value is not None:
            status, label = evaluator_fn(angle_value)
            evaluations[key] = {'status': status, 'label': label}
            score_total += 100 if status == 'good' else (50 if status == 'warning' else 0)
            score_count += 1
        else:
            evaluations[key] = {'status': 'info', 'label': 'N/A'}

    _grade(left_knee_angle, evaluate_knee_angle, 'left_knee')
    _grade(right_knee_angle, evaluate_knee_angle, 'right_knee')
    _grade(left_hip_angle, evaluate_hip_angle, 'left_hip')
    _grade(right_hip_angle, evaluate_hip_angle, 'right_hip')
    _grade(shoulder_tilt, evaluate_shoulder_tilt, 'shoulder_tilt')
    _grade(left_ankle_angle, evaluate_ankle_angle, 'left_ankle')
    _grade(right_ankle_angle, evaluate_ankle_angle, 'right_ankle')

    shoulder_center = _midpoint(left_shoulder, right_shoulder)
    hip_center = _midpoint(left_hip, right_hip)
    if (shoulder_center is not None and hip_center is not None
            and _visible(idx["left_shoulder"], idx["right_shoulder"],
                         idx["left_hip"], idx["right_hip"])):
        torso_center = _midpoint(shoulder_center, hip_center)
    elif hip_center is not None and _visible(idx["left_hip"], idx["right_hip"]):
        torso_center = hip_center
    elif shoulder_center is not None:
        torso_center = shoulder_center
    else:
        torso_center = hip_center

    results['evaluations'] = evaluations
    results['score'] = int(score_total / score_count) if score_count > 0 else 0
    results['score_version'] = SCORE_VERSION
    results['shoulder_center'] = shoulder_center
    results['hip_center'] = hip_center
    results['torso_center'] = torso_center
    results['edge'] = edge_angles(landmarks, width, height, topology, visibility_threshold_legs)
    results['lean'] = body_lean(landmarks, width, height, topology,
                                visibility_threshold, visibility_threshold_legs)

    return results
