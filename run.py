#!/usr/bin/env python
"""SkiSense - Ski Pose Analysis Tool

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
               Select the pose engine, overriding SKISENSE_POSE_BACKEND.
               "yolo26" is the 2D default; "sam3d" adds 3D and ankle angles;
               "yolo11" reproduces the older 2D engine.
    --video-format {source,portrait}
               Write source-size or 720x1280 portrait annotated video.
    --center-person
               Keep the selected visible person centered; pad frame edges.
    --image    Process a single image instead of a video

Examples:
    python run.py                          # Video: default input/video.mp4
    python run.py --fast                   # Video: fast mode
    python run.py --target-mode largest    # Video: largest-person target
    python run.py --pose-backend sam3d     # Video: 3D pose engine
    python run.py video.mp4 --video-format portrait --center-person
    python run.py my_ski_video.mp4         # Video: specific file
    python run.py skier.jpg --image        # Image: input/skier.jpg

Configuration:
    Edit .env (see .env.example) to change settings.
"""
import argparse
import sys

from src.skisense import process_image, process_video
from src.skisense.backends import AVAILABLE_BACKENDS
from src.skisense.errors import SkiSenseError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SkiSense - Ski Pose Analysis Tool",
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
            "Pose engine to use, overriding SKISENSE_POSE_BACKEND. "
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
        help="Annotated video format: source dimensions or 720x1280 portrait (video only)",
    )
    parser.add_argument(
        "--center-person", action="store_true",
        help="Keep the selected visible person centered, padding at frame edges (video only)",
    )

    args = parser.parse_args()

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
    elif args.high and args.fast:
        parser.error("--high cannot be combined with --fast")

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
                video_format=args.video_format or "source",
                center_person=args.center_person,
            )
    except SkiSenseError as exc:
        # The cause is already logged by the pipeline.
        sys.exit(exc.exit_code)
    except KeyboardInterrupt:
        sys.exit(130)
