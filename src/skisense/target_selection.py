"""Main-target selection rules shared by video processing and zoom.

Selection is independent of zoom: zoom only crops around whatever target
these rules choose (docs/spec/video-processing.md §3.1, Issue #15).
"""
from typing import Hashable, Iterable, Optional, Tuple

BBox = Tuple[int, int, int, int]


def _ltrb_to_xywh(ltrb) -> BBox:
    """Convert (left, top, right, bottom) to integer (x, y, w, h)."""
    left, top, right, bottom = ltrb
    return (int(left), int(top), int(right - left), int(bottom - top))


class StickyLargestTargetSelector:
    """Keep following one Deep SORT track; switch to the largest when lost.

    While the previously selected track is confirmed it stays selected,
    even if another person becomes larger. Otherwise the confirmed track
    with the largest bbox area is selected and remembered.
    """

    def __init__(self) -> None:
        # deep_sort_realtime assigns string IDs; only equality is required.
        self.track_id: Optional[Hashable] = None

    def select(self, tracks: Iterable) -> Optional[BBox]:
        """Return the selected track's bbox, or None without confirmed tracks."""
        confirmed = [track for track in tracks if track.is_confirmed()]
        if not confirmed:
            return None

        if self.track_id is not None:
            for track in confirmed:
                if track.track_id == self.track_id:
                    return _ltrb_to_xywh(track.to_ltrb())

        best_track = None
        best_area = 0
        for track in confirmed:
            left, top, right, bottom = track.to_ltrb()
            area = (right - left) * (bottom - top)
            if area > best_area:
                best_area = area
                best_track = track

        if best_track is None:
            return None
        self.track_id = best_track.track_id
        return _ltrb_to_xywh(best_track.to_ltrb())

    def reset(self) -> None:
        """Forget the selected track."""
        self.track_id = None
