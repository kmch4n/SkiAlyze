"""Score paired SkiAlyze ROI/full-frame pilot predictions against local labels."""
import argparse
import json
import math
import statistics
from pathlib import Path

MODES = ("roi", "full_frame")
STATES = {"correct", "wrong", "ambiguous", "missing"}


def pair(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in value)):
        raise ValueError("A pixel point must contain two finite numbers")
    return value


def score(records):
    """Evaluate pre-adjudicated identities and COCO-17 pixel points."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty list of paired frame records")
    counts = {mode: dict.fromkeys(sorted(STATES), 0) for mode in MODES}
    errors = {mode: [] for mode in MODES}
    paired = {mode: [] for mode in MODES}
    seen = set()
    eligible = 0
    for record in records:
        frame_id = record["frame_id"]
        if not isinstance(frame_id, str) or not frame_id or frame_id in seen:
            raise ValueError("Frame IDs must be non-empty and unique")
        seen.add(frame_id)
        scale = record["target_bbox_diagonal_px"]
        if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Target box diagonal must be finite and positive")
        truth = record["visible_joints"]
        if not isinstance(truth, list) or len(truth) != 17:
            raise ValueError("Expected 17 COCO ground-truth slots")
        for point in truth:
            if point is not None:
                pair(point)
        visible = {i for i, point in enumerate(truth) if point is not None}
        eligible += len(visible)
        frame_errors = {}
        for mode in MODES:
            reading = record[mode]
            state, points = reading["state"], reading.get("joints")
            if state not in STATES:
                raise ValueError("Unknown target state")
            counts[mode][state] += 1
            if state != "correct":
                if points is not None:
                    raise ValueError("Only correct-target rows may include metric joints")
                frame_errors[mode] = {}
                continue
            if not isinstance(points, list) or len(points) != 17:
                raise ValueError("Expected 17 predicted COCO slots")
            for point in points:
                if point is not None:
                    pair(point)
            frame_errors[mode] = {
                i: math.dist(truth[i], points[i]) / scale
                for i in visible if points[i] is not None
            }
            errors[mode].extend(frame_errors[mode].values())
        common = sorted(set(frame_errors["roi"]) & set(frame_errors["full_frame"]))
        for mode in MODES:
            paired[mode].extend(frame_errors[mode][i] for i in common)
    return {
        "frames": len(seen),
        "eligible_visible_joints": eligible,
        "paired_visible_joints": len(paired["roi"]),
        "median_paired_delta_roi_minus_full_frame": statistics.median(
            roi - full for roi, full in zip(paired["roi"], paired["full_frame"])
        ) if paired["roi"] else None,
        "modes": {
            mode: {
                "target_outcomes": counts[mode],
                "visible_joint_coverage": len(errors[mode]) / eligible if eligible else None,
                "median_normalized_error": statistics.median(errors[mode]) if errors[mode] else None,
                "paired_median_normalized_error": statistics.median(paired[mode]) if paired[mode] else None,
            }
            for mode in MODES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.manifest.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
