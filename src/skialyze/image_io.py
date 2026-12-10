"""Image file I/O that works for any path (Issue #59).

OpenCV's ``cv2.imread`` / ``cv2.imwrite`` take a path. On Windows they fail
for paths with non-ASCII characters, and ``imwrite`` can even report success
while writing a mojibake-named file elsewhere. These helpers encode and
decode in memory and use Python file I/O for the bytes instead
(docs/spec/output-and-failure-semantics.md §1.2).
"""
import os
from typing import Optional, Sequence, Union

import cv2
import numpy as np

PathLike = Union[str, "os.PathLike[str]"]


def read_image(path: PathLike) -> Optional[np.ndarray]:
    """Read a colour image, or return ``None`` if it cannot be read or decoded."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path: PathLike, image: np.ndarray, params: Sequence[int] = ()) -> bool:
    """Encode ``image`` by the path's extension and write it.

    Returns ``False`` when the extension is missing or unsupported, encoding
    fails or the file cannot be written.
    """
    extension = os.path.splitext(os.fspath(path))[1]
    if not extension:
        return False
    try:
        encoded, buffer = cv2.imencode(extension, image, list(params))
    except cv2.error:
        return False
    if not encoded:
        return False
    try:
        with open(path, "wb") as handle:
            handle.write(buffer.tobytes())
    except OSError:
        return False
    return True
