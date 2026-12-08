"""The selected box is the matched detection; the prediction only while coasting (#70).

Specification: docs/spec/video-processing.md §3.3 and
docs/spec/zoom-and-rendering.md §8 rule 2.

Contracts: VID-07
"""
import unittest
from unittest.mock import MagicMock, patch

from src.skisense.target_selection import StickyLargestTargetSelector, usable_box
from tests.fakes import (
    EmbeddingFreeTracker,
    FakeBackend,
    FakeTrack,
    PipelineHarness,
    coco_pose,
    video_module,
)

W, H = 1920, 1080


def _skier_detections():
    """An upright skier moving right, then crouching and widening abruptly."""
    upright = [(1380 + 5 * i, 300, 120, 380) for i in range(12)]
    crouched = [(1330 + 5 * i, 350, 220, 300) for i in range(6)]
    return upright + crouched


def _ltrb_to_xywh(ltrb):
    left, top, right, bottom = (float(v) for v in ltrb)
    return (left, top, right - left, bottom - top)


class UsableBoxTest(unittest.TestCase):

    def test_matched_frame_uses_the_detection(self):
        track = FakeTrack(1, detection=(10, 10, 50, 100), predicted=(20, 5, 40, 110))
        self.assertEqual(usable_box(track, W, H), (10, 10, 50, 100))

    def test_coasting_frame_uses_the_prediction(self):
        track = FakeTrack(1, detection=(10, 10, 50, 100), predicted=(20, 5, 40, 110),
                          coasting=1)
        self.assertEqual(usable_box(track, W, H), (20, 5, 40, 110))

    def test_matched_detection_is_clipped(self):
        track = FakeTrack(1, detection=(-20, 1000, 100, 200), predicted=(0, 900, 50, 50))
        self.assertEqual(usable_box(track, W, H), (0, 1000, 80, 80))

    def test_matched_track_without_a_detection_is_not_usable(self):
        track = FakeTrack(1, detection=None, predicted=(20, 5, 40, 110))
        self.assertIsNone(usable_box(track, W, H))

    def test_sticky_largest_compares_detection_areas(self):
        small_prediction = FakeTrack("a", detection=(0, 0, 100, 100), predicted=(0, 0, 50, 50))
        large_prediction = FakeTrack("b", detection=(500, 0, 80, 80), predicted=(500, 0, 120, 120))
        selector = StickyLargestTargetSelector(W, H)
        self.assertEqual(selector.select([small_prediction, large_prediction]), (0, 0, 100, 100))


class InstalledTrackerTest(unittest.TestCase):
    """deep_sort_realtime's own boxes on a crouching skier."""

    def test_matched_frames_return_the_detection_and_coasting_the_prediction(self):
        tracker = EmbeddingFreeTracker()
        max_kalman_deviation = 0.0
        for frame, detection in enumerate(_skier_detections(), start=1):
            tracks = tracker.update_tracks([(list(detection), 1.0, "person")])
            if frame == 1:
                continue
            (track,) = tracks
            self.assertEqual(usable_box(track, W, H), detection)
            kalman = _ltrb_to_xywh(track.to_ltrb())
            max_kalman_deviation = max(
                max_kalman_deviation,
                max(abs(a - b) for a, b in zip(kalman, detection)),
            )
        # The scenario is meaningful: the Kalman box departs from the detection.
        self.assertGreater(max_kalman_deviation, 20)

        (track,) = tracker.update_tracks([])
        self.assertEqual(track.time_since_update, 1)
        predicted = tuple(int(v) for v in _ltrb_to_xywh(track.to_ltrb()))
        box = usable_box(track, W, H)
        self.assertIsNotNone(box)
        self.assertEqual(box[:2], predicted[:2])


class PipelineFramingTest(unittest.TestCase):
    """process_video frames and draws the same detection box (zoom on)."""

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")

    def _run(self, target_mode):
        detections = _skier_detections()
        framed, drawn_inside = [], []
        renderer_cls = video_module.VideoRenderer
        real_next = renderer_cls.next_transform
        real_draw = video_module.draw_target_overlay_with_transform

        def next_transform(renderer, bbox, center=None):
            framed.append(bbox)
            return real_next(renderer, bbox, center)

        def draw(frame, target_bbox, entry, transform, width, height, *rest):
            if entry is not None:
                x, y, w, h = entry["detection_bbox"]
                left, top = transform.map_point(x, y)
                right, bottom = transform.map_point(x + w, y + h)
                drawn_inside.append(left >= 0 and top >= 0
                                    and right <= transform.output_width
                                    and bottom <= transform.output_height)
            return real_draw(frame, target_bbox, entry, transform, width, height, *rest)

        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(bbox, {"score": 50}))
        with self.harness.video(
            backend, frame_count=len(detections), zoom=True, width=W, height=H,
            run_yolo_detection=MagicMock(side_effect=[[d] for d in detections] * 2),
            create_deepsort_tracker=lambda _d: EmbeddingFreeTracker(),
            draw_target_overlay_with_transform=draw,
            draw_info_panel=lambda *_a, **_k: None,
        ), patch.object(renderer_cls, "next_transform", next_transform):
            video_module.process_video(video_file="clip.mp4", target_mode=target_mode)
        return detections, framed, drawn_inside

    def test_largest_frames_the_detection_and_keeps_it_in_the_output(self):
        detections, framed, drawn_inside = self._run("largest")
        self.assertEqual(framed[1:], detections[1:])
        self.assertEqual(len(drawn_inside), len(detections) - 1)
        self.assertTrue(all(drawn_inside))

    def test_longest_plan_records_the_detection(self):
        detections, framed, drawn_inside = self._run("longest")
        self.assertEqual(framed[1:], detections[1:])
        self.assertTrue(all(drawn_inside))


if __name__ == "__main__":
    unittest.main()
