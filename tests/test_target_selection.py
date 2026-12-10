"""Target selection is independent of zoom (Issue #15).

Specification: docs/spec/video-processing.md §3.1 "Target selection contract".

Contracts: VID-01, VID-03, VID-05
"""
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.skialyze.target_selection import StickyLargestTargetSelector
from src.skialyze.zoom_tracker import ZoomTracker
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, video_module as skialyze_main

WIDTH, HEIGHT = 320, 240
BBOX_SMALL = (20, 40, 40, 80)
BBOX_LARGE = (200, 60, 80, 160)
# Larger than BBOX_LARGE and disjoint from it, so IoU matching stays exact.
BBOX_GROWN = (10, 20, 150, 200)
LABELS = {BBOX_SMALL: "small", BBOX_LARGE: "large", BBOX_GROWN: "grown"}


class _Track:
    """Deep SORT track stand-in."""

    def __init__(self, track_id, ltrb, confirmed=True):
        self.track_id = track_id
        self._ltrb = ltrb
        self._confirmed = confirmed

    def is_confirmed(self):
        return self._confirmed

    def to_ltrb(self, orig=False, orig_strict=False):
        return self._ltrb


def _ltrb(bbox):
    x, y, w, h = bbox
    return (x, y, x + w, y + h)


def _pose(bbox, label):
    """Return an ``(entry, analysis)`` pair whose analysis is identifiable."""
    entry, analysis = coco_pose(bbox, {"label": label, "score": 50})
    entry["torso_center"] = (bbox[2] / 2, bbox[3] / 2)
    return entry, analysis


class StickyLargestTargetSelectorTest(unittest.TestCase):

    def test_none_without_confirmed_tracks(self):
        selector = StickyLargestTargetSelector()
        self.assertIsNone(selector.select([]))
        self.assertIsNone(selector.select([_Track(1, _ltrb(BBOX_LARGE), confirmed=False)]))
        self.assertIsNone(selector.track_id)

    def test_first_selection_is_the_largest_confirmed_track(self):
        selector = StickyLargestTargetSelector()
        tracks = [_Track(1, _ltrb(BBOX_SMALL)), _Track(2, _ltrb(BBOX_LARGE))]
        self.assertEqual(selector.select(tracks), BBOX_LARGE)
        self.assertEqual(selector.track_id, 2)

    def test_keeps_the_tracked_target_when_another_grows_larger(self):
        selector = StickyLargestTargetSelector()
        selector.select([_Track(1, _ltrb(BBOX_SMALL))])
        tracks = [_Track(1, _ltrb(BBOX_SMALL)), _Track(2, _ltrb(BBOX_LARGE))]
        self.assertEqual(selector.select(tracks), BBOX_SMALL)
        self.assertEqual(selector.track_id, 1)

    def test_switches_to_the_largest_when_the_target_is_lost(self):
        selector = StickyLargestTargetSelector()
        selector.select([_Track(1, _ltrb(BBOX_SMALL))])
        self.assertEqual(selector.select([_Track(2, _ltrb(BBOX_LARGE))]), BBOX_LARGE)
        self.assertEqual(selector.track_id, 2)

    def test_zoom_tracker_keeps_its_legacy_sticky_api(self):
        zoom = ZoomTracker(WIDTH, HEIGHT)
        zoom.select_main_target([_Track(1, _ltrb(BBOX_SMALL))], [])
        tracks = [_Track(1, _ltrb(BBOX_SMALL)), _Track(2, _ltrb(BBOX_LARGE))]
        self.assertEqual(zoom.select_main_target(tracks, []), BBOX_SMALL)
        self.assertEqual(zoom.main_track_id, 1)
        zoom.reset()
        self.assertIsNone(zoom.main_track_id)


class ProcessNormalFrameTest(unittest.TestCase):
    """Per-frame rendering and analysis choice in normal video mode."""

    def setUp(self):
        self.frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.poses = [_pose(BBOX_SMALL, "small"), _pose(BBOX_LARGE, "large")]
        self.panels = []

    def _process(self, zoom_tracker, target_bbox):
        with patch.object(skialyze_main, "draw_info_panel",
                          side_effect=lambda _f, a: self.panels.append(a)):
            return skialyze_main.process_normal_frame(
                self.frame, self.poses, zoom_tracker, WIDTH, HEIGHT, target_bbox,
            )

    def test_zoom_off_uses_and_draws_the_selected_target(self):
        output, analysis = self._process(None, BBOX_LARGE)
        self.assertEqual(analysis["label"], "large")
        self.assertEqual(self.panels, [analysis])
        x, y, w, h = BBOX_LARGE
        self.assertTrue(np.any(output[y, x:x + w]), "target bbox is not drawn")
        self.assertFalse(np.any(output[BBOX_SMALL[1], BBOX_SMALL[0]:BBOX_SMALL[0] + 10]))

    def test_missing_target_gives_no_analysis(self):
        output, analysis = self._process(None, None)
        self.assertIsNone(analysis)
        self.assertFalse(np.any(output), "nothing may be drawn without a target")


class FastTargetChoiceTest(unittest.TestCase):

    def test_planned_frame_without_target_has_no_primary_pose(self):
        poses = [_pose(BBOX_SMALL, "small"), _pose(BBOX_LARGE, "large")]
        self.assertIsNone(
            skialyze_main.select_primary_fast_pose(poses, None, require_target=True)
        )

    def test_largest_mode_picks_the_largest_pose(self):
        poses = [_pose(BBOX_SMALL, "small"), _pose(BBOX_LARGE, "large")]
        chosen = skialyze_main.select_primary_fast_pose(poses, None)
        self.assertEqual(chosen[1]["label"], "large")


def _backend():
    """Return a backend whose poses are labelled by their detection bbox."""
    return FakeBackend(
        estimate=lambda _frame, bbox: _pose(bbox, LABELS[bbox]),
        estimate_full_frame=lambda _frame: [
            _pose(BBOX_SMALL, "small"), _pose(BBOX_LARGE, "large"),
        ],
    )


class ProcessVideoTargetSelectionTest(unittest.TestCase):
    """``process_video`` follows the target-mode contract with zoom on or off."""

    FRAMES = 3

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")
        self.panels = []

    def _run(self, target_mode, plan=None, tracker=None, fast_mode=False,
             zoom=False, detections=None):
        """Run ``process_video`` and return the per-frame panel labels.

        ``detections`` is a per-frame list of YOLOv8x bboxes; by default every
        frame detects ``BBOX_SMALL`` and ``BBOX_LARGE``.
        """
        if detections is None:
            detections = [[BBOX_SMALL, BBOX_LARGE]] * self.FRAMES
        self.panels = []
        self.prescan = MagicMock(return_value=plan)
        self.create_tracker = MagicMock(return_value=tracker)
        # Per-frame detections replace the harness's static detection list.
        with self.harness.video(
            _backend(), frame_count=self.FRAMES, zoom=zoom, width=WIDTH, height=HEIGHT,
            run_yolo_detection=MagicMock(side_effect=list(detections)),
            build_longest_track_plan=self.prescan,
            create_deepsort_tracker=self.create_tracker,
            draw_info_panel=lambda _f, a, **_kw: self.panels.append(a),
        ):
            skialyze_main.process_video(
                video_file="clip.mp4", fast_mode=fast_mode, target_mode=target_mode,
            )
        return [a["label"] if a else None for a in self.panels]

    def _plan(self, bbox, frames):
        stats = skialyze_main.TrackStats(track_id=7)
        return skialyze_main.TargetTrackPlan(
            track_id=7, stats=stats, frame_bboxes={f: bbox for f in frames},
        )

    @staticmethod
    def _tracker(frames):
        """Return a Deep SORT stand-in yielding one track list per frame."""
        tracker = MagicMock()
        tracker.update_tracks.side_effect = list(frames)
        return tracker

    @staticmethod
    def _two_tracks():
        """Per-frame tracks for the default detections (string IDs)."""
        return [[_Track("1", _ltrb(BBOX_SMALL)), _Track("2", _ltrb(BBOX_LARGE))]] * 3

    def test_longest_runs_the_prescan_and_scores_the_planned_target(self):
        labels = self._run("longest", plan=self._plan(BBOX_SMALL, range(1, 4)))
        self.prescan.assert_called_once()
        self.assertEqual(labels, ["small"] * 3)

    def test_longest_frame_without_planned_target_has_no_analysis(self):
        labels = self._run("longest", plan=self._plan(BBOX_SMALL, [1, 3]))
        self.assertEqual(labels, ["small", None, "small"])

    def test_largest_keeps_the_sticky_target_when_another_grows_larger(self):
        # Track "1" outgrows the selected track "2" from frame 2 onwards while
        # "2" stays confirmed. deep_sort_realtime uses string track IDs.
        detections = [
            [BBOX_SMALL, BBOX_LARGE],
            [BBOX_GROWN, BBOX_LARGE],
            [BBOX_GROWN, BBOX_LARGE],
        ]
        tracks = [[_Track("1", _ltrb(a)), _Track("2", _ltrb(b))] for a, b in detections]
        for zoom in (False, True):
            with self.subTest(zoom=zoom):
                tracker = self._tracker(tracks)
                labels = self._run("largest", tracker=tracker, zoom=zoom,
                                   detections=detections)
                self.assertEqual(tracker.update_tracks.call_count, self.FRAMES)
                self.assertEqual(labels, ["large"] * 3)

    def test_zoom_on_and_off_select_the_same_targets(self):
        cases = {
            "longest": (lambda: {"plan": self._plan(BBOX_LARGE, [1, 3])},
                        ["large", None, "large"]),
            "largest": (lambda: {"tracker": self._tracker(self._two_tracks())},
                        ["large"] * 3),
        }
        for mode, (kwargs, expected) in cases.items():
            with self.subTest(mode=mode):
                off = self._run(mode, zoom=False, **kwargs())
                on = self._run(mode, zoom=True, **kwargs())
                self.assertEqual(off, expected)
                self.assertEqual(on, expected)

    def test_longest_without_confirmed_tracks_falls_back_to_sticky_largest(self):
        tracker = self._tracker(self._two_tracks())
        labels = self._run("longest", plan=None, tracker=tracker)
        self.prescan.assert_called_once()
        self.create_tracker.assert_called_once()
        self.assertEqual(tracker.update_tracks.call_count, self.FRAMES)
        self.assertEqual(labels, ["large"] * 3)

    def test_fast_longest_without_confirmed_tracks_uses_the_largest_pose(self):
        labels = self._run("longest", plan=None, fast_mode=True)
        self.prescan.assert_called_once()
        self.create_tracker.assert_not_called()
        self.assertEqual(labels, ["large"] * 3)

    def test_fast_longest_does_not_substitute_another_person(self):
        for zoom in (False, True):
            with self.subTest(zoom=zoom):
                labels = self._run("longest", plan=self._plan(BBOX_SMALL, [1, 3]),
                                   fast_mode=True, zoom=zoom)
                self.prescan.assert_called_once()
                self.assertEqual(labels, ["small", None, "small"])


if __name__ == "__main__":
    unittest.main()
