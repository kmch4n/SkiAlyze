"""Unique run-directory and source-copy naming (Issue #27).

Contract: docs/spec/output-and-failure-semantics.md §1.1.
"""
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, "os.PathLike[str]"]


def create_run_output_dir(
    parent: PathLike,
    prefix: str = "",
    now: Optional[datetime] = None,
) -> str:
    """Create and return a fresh ``<parent>/<prefix>YYYYMMDD_HHMMSS[_N]`` directory.

    The unsuffixed name is tried first, then ``_2``, ``_3`` and so on. Each
    attempt uses ``os.makedirs(..., exist_ok=False)``, so concurrent runs can
    never share a directory and an existing directory is never reused.
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    base = os.path.join(os.fspath(parent), f"{prefix}{stamp}")
    suffix = 1
    while True:
        candidate = base if suffix == 1 else f"{base}_{suffix}"
        try:
            os.makedirs(candidate, exist_ok=False)
        except FileExistsError:
            suffix += 1
            continue
        return candidate


def source_copy_name(stem: str, source_path: PathLike) -> str:
    """Return ``stem`` plus the source's lower-cased extension (none if absent)."""
    return stem + Path(os.fspath(source_path)).suffix.lower()
