"""SkiSense - Ski Pose Analysis Tool

A tool for analyzing skiing posture from video or still images using
computer vision and pose estimation.

Public names resolve lazily (PEP 562), so importing the package or a
dependency-light submodule such as ``pose_analyzer`` does not load torch,
OpenCV, Deep SORT or Ultralytics. ``src.skisense.main`` is the video
pipeline submodule, imported lazily on first access; its ``main`` function
alias remains available there.
"""
import importlib as _importlib
import typing as _typing

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "process_video": "main",
    "process_image": "image_processor",
    "analyze_ski_pose": "pose_analyzer",
    "COLORS": "pose_analyzer",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> _typing.Any:
    """Import the submodule that owns ``name`` on first access."""
    if name == "main":
        # Importing the submodule also binds it as the package attribute.
        return _importlib.import_module(".main", __name__)
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_importlib.import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> _typing.List[str]:
    """List public names and dunders, hiding private helpers."""
    public = {
        name for name in globals()
        if not name.startswith("_") or name.startswith("__")
    }
    return sorted(public | set(__all__))
