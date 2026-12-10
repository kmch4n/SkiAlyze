"""Main-target selection rules shared by video processing and zoom.

Selection is independent of zoom: zoom only crops around whatever target
these rules choose (docs/spec/video-processing.md §3.1, Issue #15). Only
*usable* Deep SORT tracks are considered (§3.2, Issue #37).
"""
from typing import Hashable, Iterable, Optional, Tuple

BBox = Tuple[int, int, int, int]

DEFAULT_COAST_FRAMES = 5


def usable_box(
    track,
    frame_width: Optional[int],
    frame_height: Optional[int],
    coast_frames: int = DEFAULT_COAST_FRAMES,
) -> Optional[BBox]:
    """Return the track's frame-clipped ``(x, y, w, h)`` if usable, else None.

    A confirmed track is usable when it was matched this frame
    (``time_since_update == 0``), or when it is coasting for at most
    ``coast_frames`` frames with its predicted centre inside the frame.
    Without a frame size, boxes are neither clipped nor centre-checked.

    The box is the frame's original detection when matched and the Kalman
    prediction while coasting (§3.3, Issue #70).
    """
    if not track.is_confirmed():
        return None
    coasting = getattr(track, "time_since_update", 0)
    if coasting > coast_frames:
        return None

    ltrb = track.to_ltrb(orig=True, orig_strict=True) if coasting == 0 else track.to_ltrb()
    if ltrb is None:
        return None
    left, top, right, bottom = (float(v) for v in ltrb)
    if frame_width is not None and frame_height is not None:
        if coasting > 0:
            center_x, center_y = (left + right) / 2, (top + bottom) / 2
            if not (0 <= center_x < frame_width and 0 <= center_y < frame_height):
                return None
        left, right = max(0.0, left), min(float(frame_width), right)
        top, bottom = max(0.0, top), min(float(frame_height), bottom)

    bbox = (int(left), int(top), int(right - left), int(bottom - top))
    if bbox[2] <= 0 or bbox[3] <= 0:
        return None
    return bbox


class StickyLargestTargetSelector:
    """Keep following one Deep SORT track; switch to the largest when lost.

    While the previously selected track is usable it stays selected, even if
    another person becomes larger. Otherwise the largest track matched in
    this frame (by clipped area) is selected and remembered. A coasting
    track is never chosen as a new target.
    """

    def __init__(
        self,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        coast_frames: int = DEFAULT_COAST_FRAMES,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.coast_frames = coast_frames
        # deep_sort_realtime assigns string IDs; only equality is required.
        self.track_id: Optional[Hashable] = None
        # Whether the last selected box is this frame's matched detection
        # (False while coasting or without a target; §3.4, #71).
        self.matched = False

    def select(self, tracks: Iterable) -> Optional[BBox]:
        """Return the selected track's clipped bbox, or None without a target."""
        self.matched = False
        usable = []
        for track in tracks:
            box = usable_box(track, self.frame_width, self.frame_height, self.coast_frames)
            if box is not None:
                usable.append((track, box))

        if self.track_id is not None:
            for track, box in usable:
                if track.track_id == self.track_id:
                    self.matched = getattr(track, "time_since_update", 0) == 0
                    return box

        best = None
        best_area = 0
        for track, box in usable:
            if getattr(track, "time_since_update", 0) != 0:
                continue
            area = box[2] * box[3]
            if area > best_area:
                best_area = area
                best = (track, box)

        if best is None:
            return None
        self.track_id = best[0].track_id
        self.matched = True
        return best[1]

    def reset(self) -> None:
        """Forget the selected track."""
        self.track_id = None
        self.matched = False
