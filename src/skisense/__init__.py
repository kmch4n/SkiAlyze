"""SkiSense - Ski Pose Analysis Tool

A tool for analyzing skiing posture from video or still images using
computer vision and pose estimation.

Public names resolve lazily (PEP 562), so importing the package or a
dependency-light submodule such as ``pose_analyzer`` does not load torch,
OpenCV, Deep SORT or Ultralytics. ``src.skisense.main`` is the video
pipeline submodule; its ``main`` function alias remains available there.
"""
import importlib

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "process_video": "main",
    "process_image": "image_processor",
    "analyze_ski_pose": "pose_analyzer",
    "COLORS": "pose_analyzer",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    """Import the submodule that owns ``name`` on first access."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
