"""Default zoom framing: per-axis fit, no padding, clipped overlays (#23).

Specification: docs/spec/zoom-and-rendering.md §8.

Contracts: ZOOM-01, ZOOM-02
"""
import unittest
from unittest.mock import patch

import numpy as np

from src.skialyze import video_render, zoom_tracker
from src.skialyze.video_render import VideoRenderOptions, VideoRenderer
from tests.fakes import FakeBackend, FakeTracker, PipelineHarness, coco_pose, video_module

W, H = 1920, 1080
SAFE = (0.05 * W, 0.05 * H, 0.95 * W, 0.95 * H)


def default_renderer(width=W, height=H, ratio=0.35, max_scale=5.0):
    return VideoRenderer(
        VideoRenderOptions("source", False, True, ratio, max_scale, allow_padding=False),
        width, height,
    )


def mapped_box(transform, bbox):
    x, y, w, h = bbox
    left, top = transform.map_point(x, y)
    right, bottom = transform.map_point(x + w, y + h)
    return left, top, right, bottom


def centre(bbox):
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


class DefaultZoomGeometryTest(unittest.TestCase):

    def assertInsideSource(self, transform, width=W, height=H):
        x1, y1, x2, y2 = transform.crop_xyxy
        self.assertGreaterEqual(x1, -1e-6)
        self.assertGreaterEqual(y1, -1e-6)
        self.assertLessEqual(x2, width + 1e-6)
        self.assertLessEqual(y2, height + 1e-6)

    def assertBoxInSafeRect(self, transform, bbox):
        left, top, right, bottom = mapped_box(transform, bbox)
        self.assertGreaterEqual(left, SAFE[0] - 1)
        self.assertGreaterEqual(top, SAFE[1] - 1)
        self.assertLessEqual(right, SAFE[2] + 1)
        self.assertLessEqual(bottom, SAFE[3] + 1)

    def test_issue_23_cases_now_fit_with_the_margin(self):
        # The four reproduction cases of #23: only 300x450 fitted before.
        for w, h in ((300, 450), (200, 400), (150, 400), (100, 250)):
            bbox = (800, 300, w, h)
            with self.subTest(bbox=bbox):
                transform = default_renderer().next_transform(bbox, centre(bbox))
                self.assertBoxInSafeRect(transform, bbox)
                self.assertInsideSource(transform)

    def test_short_wide_box_keeps_the_area_scale(self):
        bbox = (900, 500, 200, 100)          # area scale sqrt(W*H*0.35/20000) ~ 6.0 -> 5
        transform = default_renderer().next_transform(bbox, centre(bbox))
        x1, y1, x2, y2 = transform.crop_xyxy
        self.assertAlmostEqual(x2 - x1, W / 5.0)
        self.assertAlmostEqual(y2 - y1, H / 5.0)

    def test_aspect_extremes_fit_on_both_axes(self):
        for bbox in ((950, 100, 20, 900), (100, 530, 1700, 20)):
            with self.subTest(bbox=bbox):
                transform = default_renderer().next_transform(bbox, centre(bbox))
                self.assertBoxInSafeRect(transform, bbox)

    def test_scale_never_drops_below_one_and_never_pads(self):
        for bbox in ((10, 10, 1900, 1060), (100, 20, 300, 1060), (0, 0, W, H)):
            with self.subTest(bbox=bbox):
                transform = default_renderer().next_transform(bbox, centre(bbox))
                self.assertEqual(transform.crop_xyxy, (0.0, 0.0, float(W), float(H)))

    def test_frame_edge_target_shifts_inside_the_source_without_cutting_the_box(self):
        for bbox in ((0, 400, 100, 300), (1820, 0, 100, 300), (900, 780, 120, 300)):
            with self.subTest(bbox=bbox):
                transform = default_renderer().next_transform(bbox, centre(bbox))
                self.assertInsideSource(transform)
                left, top, right, bottom = mapped_box(transform, bbox)
                self.assertGreaterEqual(left, -1)
                self.assertGreaterEqual(top, -1)
                self.assertLessEqual(right, W + 1)
                self.assertLessEqual(bottom, H + 1)

    def test_offset_torso_centre_keeps_the_whole_box_in_the_safe_rectangle(self):
        bbox = (800, 200, 150, 400)
        transform = default_renderer().next_transform(bbox, (875.0, 300.0))
        self.assertBoxInSafeRect(transform, bbox)
        self.assertInsideSource(transform)

    def test_missing_target_holds_29_frames_then_resets_to_full_frame(self):
        stream = default_renderer()
        bbox = (800, 300, 150, 400)
        selected = stream.next_transform(bbox, centre(bbox))
        for missing in range(1, 30):
            self.assertEqual(stream.next_transform(None, None).crop_xyxy,
                             selected.crop_xyxy, missing)
        self.assertEqual(stream.next_transform(None, None).crop_xyxy,
                         (0.0, 0.0, float(W), float(H)))

    def test_no_padding_policy_is_only_valid_for_default_output(self):
        for fmt, center in (("portrait", False), ("source", True)):
            with self.subTest(format=fmt, center_person=center):
                with self.assertRaises(ValueError):
                    VideoRenderOptions(fmt, center, True, 0.35, 5.0, allow_padding=False)


class ClippedOverlayTest(unittest.TestCase):

    def test_partially_visible_rectangle_is_drawn_clipped(self):
        width, height = 200, 100
        frame = np.zeros((height, width, 3), np.uint8)
        transform = video_render.FrameTransform((50.0, 25.0, 150.0, 75.0), width, height)
        bbox = (60, 10, 60, 80)                # top and bottom fall outside the crop
        video_module.draw_target_overlay_with_transform(
            frame, bbox, None, transform, width, height,
        )
        left, _ = transform.map_point(60, 0)
        right, _ = transform.map_point(120, 0)
        column = frame[:, int(left)]
        self.assertTrue(np.any(column), "the visible left edge must be drawn")
        self.assertTrue(np.any(frame[:, min(width - 1, int(right))]))


class _Track:
    track_id = 1

    def __init__(self, bbox):
        self.bbox = bbox

    def is_confirmed(self):
        return True

    def to_ltrb(self, orig=False, orig_strict=False):
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)


class DefaultZoomPipelineTest(unittest.TestCase):
    """process_video routes default zoomed output through the renderer."""

    TARGET = (28, 8, 8, 32)

    def _run(self, zoom):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(
            bbox, {"angles": {}, "evaluations": {}, "score": 60}))
        created = []
        real = video_module.VideoRenderer

        def spy(options, width, height):
            created.append(options)
            return real(options, width, height)

        with harness.video(
            backend, frame_count=3, detections=[self.TARGET], zoom=zoom,
            create_deepsort_tracker=lambda _d: FakeTracker([_Track(self.TARGET)]),
            VideoRenderer=spy,
            draw_info_panel=lambda *_args, **_kwargs: None,
        ), patch.object(zoom_tracker.ZoomTracker, "process_bbox",
                        side_effect=AssertionError("ZoomTracker must not be used")):
            video_module.process_video(video_file="clip.mp4", target_mode="largest",
                                       video_format="source")
        runs = harness.run_dirs()
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / "video_pose.mp4").is_file())
        return created

    def test_zoom_on_uses_the_no_padding_source_renderer(self):
        created = self._run(zoom=True)
        self.assertEqual(len(created), 1)
        options = created[0]
        self.assertEqual((options.format, options.center_person,
                          options.zoom_enabled, options.allow_padding),
                         ("source", False, True, False))

    def test_zoom_off_keeps_the_identity_render(self):
        self.assertEqual(self._run(zoom=False), [])


if __name__ == "__main__":
    unittest.main()
