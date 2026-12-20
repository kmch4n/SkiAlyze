#!/usr/bin/env python
"""SkiAlyze - Ski Pose Analysis Tool

Usage:
    python run.py [options] [input_file]

Options:
    --high     Deprecated; accepted for compatibility, has no effect (Issue #4)
    --fast     Enable fast full-frame pose mode (video only; single-person
               whole-image mode under sam3d, Issue #16)
    --target-mode {longest,largest}
               Select the main-target strategy, independent of zoom
               (video only)
    --pose-backend {yolo26,sam3d,yolo11}
               Select the pose engine, overriding SKIALYZE_POSE_BACKEND.
               "yolo26" is the 2D default; "sam3d" adds 3D and ankle angles;
               "yolo11" reproduces the older 2D engine.
    --video-format {source,portrait}
               Write source-size or 720x1280 portrait annotated video
               (portrait by default).
    --center-person
               Keep the selected visible person centered; pad frame edges.
    --zoom-ratio R, --zoom-max-scale S
               How large the skier appears in zoomed or portrait output:
               the target share of the output area [0.05-0.95] and the
               maximum magnification [1-20] (override .env for this run).
    --stabilize, --no-stabilize
               Two-pass, smoothed framing that keeps the chest centred;
               on by default for portrait video (not with --fast or
               --center-person), off otherwise.
    --no-box, --no-skeleton, --no-info-panel
               Hide the target box, the skeleton or the information panel.
    --ski-trajectory
               Two-pass per-ski trails, ski_trajectory.json and panoramas;
               --no-ski-trails, --no-ski-lines and --no-ski-panorama switch
               its parts off.
    --image    Process a single image instead of a video

Examples:
    python run.py                          # Video: default input/video.mp4
    python run.py --fast                   # Video: fast mode
    python run.py --target-mode largest    # Video: largest-person target
    python run.py --pose-backend sam3d     # Video: 3D pose engine
    python run.py video.mp4 --video-format portrait --center-person
    python run.py video.mp4 --video-format portrait --zoom-ratio 0.2
    python run.py video.mp4 --ski-trajectory --video-format portrait --no-box
    python run.py my_ski_video.mp4         # Video: specific file
    python run.py skier.jpg --image        # Image: input/skier.jpg

Configuration:
    Edit .env (see .env.example) to change settings.
"""
import argparse
import math
import sys

from src.skialyze import process_image, process_video
from src.skialyze.backends import AVAILABLE_BACKENDS
from src.skialyze.errors import SkiAlyzeError
from src.skialyze.main import OverlayOptions


def _bounded_float(low: float, high: float):
    """argparse type: a finite float within ``[low, high]`` (CLI-03)."""
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if not math.isfinite(value) or not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be within [{low:g}, {high:g}]: {text}")
        return value
    return parse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SkiAlyze - Ski Pose Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input_file", nargs="?", default=None,
        help="Video or image file: a name in input/ or an absolute path",
    )
    parser.add_argument(
        "--high", action="store_true",
        help="Deprecated: accepted for compatibility but has no effect (video only, Issue #4)",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help=(
            "Use fast full-frame pose mode (video only). Under --pose-backend "
            "sam3d it is a single-person whole-image mode without a person "
            "detector; use single-person clips (Issue #16)"
        ),
    )
    parser.add_argument(
        "--target-mode",
        choices=["longest", "largest"],
        default=None,
        help="Main-target selection strategy, independent of zoom (video only)",
    )
    parser.add_argument(
        "--pose-backend",
        choices=list(AVAILABLE_BACKENDS),
        default=None,
        help=(
            "Pose engine to use, overriding SKIALYZE_POSE_BACKEND. "
            "'yolo26' is the 2D default; 'sam3d' needs CUDA and gated weights; "
            "'yolo11' reproduces the older 2D engine."
        ),
    )
    parser.add_argument(
        "--image", action="store_true",
        help="Process a single image instead of a video",
    )
    parser.add_argument(
        "--video-format", choices=["source", "portrait"], default=None,
        help="Annotated video format: source dimensions or 720x1280 portrait (default; video only)",
    )
    parser.add_argument(
        "--sns-export", action="store_true",
        help="Also write an H.264/AAC SNS copy of portrait video (video only)",
    )
    parser.add_argument(
        "--center-person", action="store_true",
        help="Keep the selected visible person centered, padding at frame edges (video only)",
    )

    parser.add_argument(
        "--zoom-ratio", type=_bounded_float(0.05, 0.95), default=None, metavar="R",
        help=(
            "Share of the output area the selected skier should fill, 0.05-0.95; "
            "overrides SKIALYZE_ZOOM_TARGET_AREA_RATIO (video only)"
        ),
    )
    parser.add_argument(
        "--zoom-max-scale", type=_bounded_float(1.0, 20.0), default=None, metavar="S",
        help="Maximum zoom magnification, 1-20; overrides SKIALYZE_ZOOM_MAX_SCALE (video only)",
    )
    stabilize = parser.add_mutually_exclusive_group()
    stabilize.add_argument(
        "--stabilize", dest="stabilize", action="store_const", const=True, default=None,
        help=(
            "Two-pass smoothed framing that keeps the chest centred and zooms in "
            "rather than padding; the default for portrait video (video only; "
            "not with --fast or --center-person)"
        ),
    )
    stabilize.add_argument(
        "--no-stabilize", dest="stabilize", action="store_const", const=False,
        help="Keep the one-pass per-frame framing of portrait video (video only)",
    )
    parser.add_argument(
        "--no-box", action="store_true", help="Do not draw the target box (video only)",
    )
    parser.add_argument(
        "--no-skeleton", action="store_true", help="Do not draw the skeleton (video only)",
    )
    parser.add_argument(
        "--no-info-panel", action="store_true",
        help="Do not draw the pose information panel (video only)",
    )
    parser.add_argument(
        "--ski-trajectory", action="store_true",
        help=(
            "Track each ski: two-pass trails, ski_trajectory.json and panoramas "
            "(video only; not with --fast)"
        ),
    )
    parser.add_argument(
        "--no-ski-trails", action="store_true",
        help="With --ski-trajectory: do not draw the trails and ski points",
    )
    parser.add_argument(
        "--no-ski-lines", action="store_true",
        help="With --ski-trajectory: do not draw the ski lines",
    )
    parser.add_argument(
        "--no-ski-panorama", action="store_true",
        help="With --ski-trajectory: do not write ski_panorama_segNN.jpg",
    )

    args = parser.parse_args()
    video_only = {
        "--zoom-ratio": args.zoom_ratio is not None,
        "--zoom-max-scale": args.zoom_max_scale is not None,
        "--stabilize": args.stabilize is True,
        "--no-stabilize": args.stabilize is False,
        "--no-box": args.no_box,
        "--no-skeleton": args.no_skeleton,
        "--no-info-panel": args.no_info_panel,
        "--ski-trajectory": args.ski_trajectory,
        "--no-ski-trails": args.no_ski_trails,
        "--no-ski-lines": args.no_ski_lines,
        "--no-ski-panorama": args.no_ski_panorama,
        "--sns-export": args.sns_export,
    }

    if args.image:
        if args.high:
            parser.error("--image cannot be combined with --high")
        if args.fast:
            parser.error("--image cannot be combined with --fast")
        if args.target_mode is not None:
            parser.error("--image cannot be combined with --target-mode")
        if args.video_format is not None:
            parser.error("--image cannot be combined with --video-format")
        if args.center_person:
            parser.error("--image cannot be combined with --center-person")
        for flag, given in video_only.items():
            if given:
                parser.error(f"--image cannot be combined with {flag}")
    elif args.high and args.fast:
        parser.error("--high cannot be combined with --fast")
    if args.sns_export and args.video_format == "source":
        parser.error("--sns-export requires portrait video")
    if args.stabilize is True and args.fast:
        parser.error("--stabilize cannot be combined with --fast")
    if args.stabilize is True and args.center_person:
        parser.error("--stabilize cannot be combined with --center-person")
    if args.ski_trajectory and args.fast:
        parser.error("--ski-trajectory cannot be combined with --fast")
    for flag in ("--no-ski-trails", "--no-ski-lines", "--no-ski-panorama"):
        if video_only[flag] and not args.ski_trajectory:
            parser.error(f"{flag} requires --ski-trajectory")

    # Exit codes: docs/spec/output-and-failure-semantics.md §3.2 (Issue #24).
    try:
        if args.image:
            process_image(
                image_file=args.input_file,
                pose_backend_name=args.pose_backend,
            )
        else:
            process_video(
                video_file=args.input_file,
                high_precision=args.high,
                fast_mode=args.fast,
                target_mode=args.target_mode,
                pose_backend_name=args.pose_backend,
                video_format=args.video_format or "portrait",
                sns_export=args.sns_export,
                center_person=args.center_person,
                zoom_ratio=args.zoom_ratio,
                zoom_max_scale=args.zoom_max_scale,
                stabilize=args.stabilize,
                overlay=OverlayOptions(
                    box=not args.no_box,
                    skeleton=not args.no_skeleton,
                    info_panel=not args.no_info_panel,
                ),
                ski_trajectory=args.ski_trajectory,
                ski_trails=not args.no_ski_trails,
                ski_lines=not args.no_ski_lines,
                ski_panorama=not args.no_ski_panorama,
            )
    except SkiAlyzeError as exc:
        # The cause is already logged by the pipeline.
        sys.exit(exc.exit_code)
    except KeyboardInterrupt:
        sys.exit(130)
