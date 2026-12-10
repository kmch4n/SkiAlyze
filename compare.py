"""Generate a side-by-side pose-model comparison from a ski image or video.

Examples:
    python compare.py video.mp4 --frames 30,90
    python compare.py skier.jpg --models sam3d,yolo11,yolo26,rtmw3d
"""

import argparse
import sys

from src.skialyze import pose_comparison
from src.skialyze.errors import SkiAlyzeError
from src.skialyze.pose_comparison import AVAILABLE_MODELS


def parse_models(value: str) -> list[str]:
    """Return a nonempty list of unique, known model names."""
    names = [item.strip() for item in value.split(",")]
    if not any(names):
        raise argparse.ArgumentTypeError("at least one model is required")
    if "" in names:
        raise argparse.ArgumentTypeError("empty model name")
    unknown = [name for name in names if name not in AVAILABLE_MODELS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown model {', '.join(unknown)}; choose from {', '.join(AVAILABLE_MODELS)}")
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("each model may be listed once")
    return names


def parse_frames(value: str) -> list[int]:
    """Return zero-based frame numbers; empty tokens are ignored."""
    frames = []
    for item in (token.strip() for token in value.split(",")):
        if not item:
            continue
        if not (item.isascii() and item.isdigit()):
            raise argparse.ArgumentTypeError(
                f"frame numbers must be non-negative integers, got {item!r}")
        frames.append(int(item))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", help="File in input/, or an absolute path")
    parser.add_argument("--models", type=parse_models, default=",".join(AVAILABLE_MODELS),
                        help="Comma-separated model names")
    parser.add_argument("--frames", type=parse_frames, default="",
                        help="Comma-separated zero-based video frame numbers; default: 3 evenly spaced frames")
    args = parser.parse_args()
    # Outcomes and exit codes: docs/spec/cli-and-configuration.md §2.1 (#73).
    try:
        result = pose_comparison.compare(args.input_file, args.models,
                                         indices=args.frames)
    except SkiAlyzeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(exc.exit_code)
    except KeyboardInterrupt:
        print("Comparison interrupted", file=sys.stderr)
        sys.exit(130)
    print(f"Comparison saved to: {result}")


if __name__ == "__main__":
    main()
