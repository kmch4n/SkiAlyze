"""Geometry for optional portrait and centered-person video output.

Contracts: MOB-02, MOB-03, PNL-01
"""

import unittest

import numpy as np

from src.skisense.video_render import (
    VideoRenderOptions,
    VideoRenderer,
    PORTRAIT_SAFE_LEFT,
    PORTRAIT_SAFE_RIGHT,
    clip_bbox_to_source,
)


def renderer(
    width=1920,
    height=1080,
    format="portrait",
    center_person=True,
    zoom_enabled=False,
):
    return VideoRenderer(
        VideoRenderOptions(format, center_person, zoom_enabled, 0.35, 5.0),
        width,
        height,
    )


class VideoRenderGeometryTest(unittest.TestCase):
    def test_portrait_base_rectangle_and_output_size(self):
        landscape = renderer().next_transform(None, None)
        self.assertEqual((landscape.output_width, landscape.output_height), (720, 1280))
        self.assertAlmostEqual(landscape.crop_xyxy[2] - landscape.crop_xyxy[0], 607.5)
        self.assertAlmostEqual(landscape.crop_xyxy[3] - landscape.crop_xyxy[1], 1080)

        tall = renderer(300, 1000).next_transform(None, None)
        self.assertAlmostEqual(tall.crop_xyxy[2] - tall.crop_xyxy[0], 300)
        self.assertAlmostEqual(tall.crop_xyxy[3] - tall.crop_xyxy[1], 300 * 16 / 9)

        source = renderer(320, 240, format="source").next_transform(None, None)
        self.assertEqual((source.output_width, source.output_height), (320, 240))
        self.assertEqual(source.crop_xyxy, (0.0, 0.0, 320.0, 240.0))

    def test_portrait_zoom_uses_three_quarters_of_requested_scale(self):
        # Narrow enough that the columns' safe bound (PNL-01) does not cap the scale.
        bbox = (900, 400, 80, 200)
        zoomed = renderer(1920, 1080, zoom_enabled=True).next_transform(bbox, None)
        base_width = 1080 * 9 / 16
        requested = np.sqrt(base_width * 1080 * 0.35 / (80 * 200))
        actual_scale = base_width / (zoomed.crop_xyxy[2] - zoomed.crop_xyxy[0])
        self.assertAlmostEqual(actual_scale, requested * 0.75, places=6)

        no_zoom = renderer(1920, 1080, zoom_enabled=False).next_transform(bbox, None)
        self.assertAlmostEqual(
            base_width / (no_zoom.crop_xyxy[2] - no_zoom.crop_xyxy[0]), 1.0,
        )

    def test_portrait_zoom_multiplier_cannot_zoom_out_by_itself(self):
        # Narrow enough that the column's safe bound (PNL-01) does not cap the scale.
        bbox = (230, 320, 260, 600)
        zoomed = renderer(720, 1280, zoom_enabled=True).next_transform(bbox, None)
        no_zoom = renderer(720, 1280, zoom_enabled=False).next_transform(bbox, None)
        zoomed_scale = 720 / (zoomed.crop_xyxy[2] - zoomed.crop_xyxy[0])
        no_zoom_scale = 720 / (no_zoom.crop_xyxy[2] - no_zoom.crop_xyxy[0])
        self.assertAlmostEqual(no_zoom_scale, 1.0)
        self.assertGreaterEqual(zoomed_scale, no_zoom_scale)

    def test_source_size_zoom_does_not_use_portrait_multiplier(self):
        bbox = (400, 350, 80, 120)
        zoomed = renderer(
            1920, 1080, format="source", zoom_enabled=True,
        ).next_transform(bbox, None)
        requested = np.sqrt(1920 * 1080 * 0.35 / (80 * 120))
        expected = min(requested, 5.0)
        actual = 1920 / (zoomed.crop_xyxy[2] - zoomed.crop_xyxy[0])
        self.assertAlmostEqual(actual, expected)

    def test_strict_center_at_all_edges_and_black_padding(self):
        frame = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)
        for bbox in ((0, 40, 10, 20), (190, 40, 10, 20),
                     (95, 0, 10, 20), (95, 80, 10, 20)):
            with self.subTest(bbox=bbox):
                transform = renderer(200, 100, format="source").next_transform(bbox, None)
                x, y, w, h = bbox
                mapped = transform.map_point(x + w / 2, y + h / 2)
                self.assertAlmostEqual(mapped[0], 100, delta=1)
                self.assertAlmostEqual(mapped[1], 50, delta=1)
                image = transform.render(frame)
                self.assertEqual(image.shape, (100, 200, 3))
                if x == 0:
                    self.assertEqual(tuple(image[50, 0]), (0, 0, 0))
                if x == 190:
                    self.assertEqual(tuple(image[50, -1]), (0, 0, 0))
                if y == 0:
                    self.assertEqual(tuple(image[0, 100]), (0, 0, 0))
                if y == 80:
                    self.assertEqual(tuple(image[-1, 100]), (0, 0, 0))

    def test_scale_keeps_visible_box_inside_five_percent_margin(self):
        for bbox in ((500, 50, 250, 900), (200, 300, 1300, 200)):
            with self.subTest(bbox=bbox):
                transform = renderer(1920, 1080, zoom_enabled=True).next_transform(bbox, None)
                x, y, w, h = bbox
                left, top = transform.map_point(x, y)
                right, bottom = transform.map_point(x + w, y + h)
                self.assertGreaterEqual(left, 0.05 * 720 - 1)
                self.assertLessEqual(right, 0.95 * 720 + 1)
                self.assertGreaterEqual(top, 0.05 * 1280 - 1)
                self.assertLessEqual(bottom, 0.95 * 1280 + 1)
                sx = (right - left) / w
                sy = (bottom - top) / h
                self.assertAlmostEqual(sx, sy * (720 / 1280) / (9 / 16), places=7)

    def test_tall_strict_center_box_uses_the_top_margin_beside_the_column(self):
        bbox = (800, 0, 200, 1080)
        transform = renderer(1920, 1080, zoom_enabled=True).next_transform(bbox, None)
        top = transform.map_point(800, 0)[1]
        self.assertGreaterEqual(top, 0.05 * 1280 - 1)
        self.assertLess(top, 232 - 1)  # the old banner bound no longer applies (PNL-01)
        self.assertGreaterEqual(transform.map_point(800, 0)[0], PORTRAIT_SAFE_LEFT - 1)
        self.assertLessEqual(transform.map_point(1000, 1080)[1], 0.95 * 1280 + 1)

    def test_wide_strict_center_box_stays_between_the_columns(self):
        bbox = (700, 400, 520, 300)
        transform = renderer(1920, 1080, zoom_enabled=True).next_transform(bbox, None)
        self.assertGreaterEqual(transform.map_point(700, 400)[0], PORTRAIT_SAFE_LEFT - 1)
        self.assertLessEqual(transform.map_point(1220, 700)[0], PORTRAIT_SAFE_RIGHT + 1)

    def assert_inside_source(self, transform, width=1920, height=1080):
        x1, y1, x2, y2 = transform.crop_xyxy
        self.assertGreaterEqual(x1, -1e-6)
        self.assertGreaterEqual(y1, -1e-6)
        self.assertLessEqual(x2, width + 1e-6)
        self.assertLessEqual(y2, height + 1e-6)
        self.assertLessEqual(x2 - x1, 1080 * 9 / 16 + 1e-6)  # scale >= 1

    def test_following_portrait_keeps_the_torso_at_the_canvas_center(self):
        bbox = (700, 300, 100, 400)
        transform = renderer(
            1920, 1080, center_person=False, zoom_enabled=True,
        ).next_transform(bbox, (760, 500))
        cx, cy = transform.map_point(760, 500)
        self.assertAlmostEqual(cx, 360, delta=1)
        self.assertAlmostEqual(cy, 640, delta=1)
        self.assert_inside_source(transform)

    def test_offset_torso_center_keeps_full_box_in_safe_rectangle(self):
        bbox = (700, 300, 100, 400)
        transform = renderer(
            1920, 1080, center_person=False, zoom_enabled=True,
        ).next_transform(bbox, (780, 500))
        self.assertGreaterEqual(transform.map_point(700, 300)[0], PORTRAIT_SAFE_LEFT - 1)
        self.assertGreaterEqual(transform.map_point(700, 300)[1], 0.05 * 1280 - 1)
        self.assertLessEqual(transform.map_point(800, 700)[0], PORTRAIT_SAFE_RIGHT + 1)
        self.assertLessEqual(transform.map_point(800, 700)[1], 0.95 * 1280 + 1)

    def test_following_portrait_never_pads(self):
        # Wide, tall and source-edge boxes, zoom on and off: no zoom-out, no padding.
        for zoom in (True, False):
            for bbox, torso in (
                ((500, 300, 900, 300), (950, 450)),      # wider than the free area
                ((800, 0, 200, 1080), (900, 400)),       # full height
                ((0, 300, 150, 400), (75, 500)),         # left source edge
                ((1780, 600, 140, 480), (1850, 800)),    # right/bottom source edge
            ):
                with self.subTest(zoom=zoom, bbox=bbox):
                    transform = renderer(
                        1920, 1080, center_person=False, zoom_enabled=zoom,
                    ).next_transform(bbox, torso)
                    self.assert_inside_source(transform)
                    frame = np.full((1080, 1920, 3), 200, np.uint8)
                    self.assertTrue(np.all(transform.render(frame)[2:-2, 2:-2] > 0))

    def test_vertical_edge_shift_is_applied_in_portrait(self):
        bbox = (700, 0, 100, 800)
        transform = renderer(
            1920, 1080, center_person=False, zoom_enabled=True,
        ).next_transform(bbox, (750, 400))
        _x1, y1, _x2, _y2 = transform.crop_xyxy
        self.assertGreaterEqual(y1, 0.0)  # shifted into the source, no top padding
        self.assertGreaterEqual(transform.map_point(700, 0)[1], -1)

    def test_clips_off_frame_or_empty_target_boxes(self):
        self.assertEqual(clip_bbox_to_source((-10, 10, 30, 20), 100, 80), (0, 10, 20, 20))
        self.assertIsNone(clip_bbox_to_source((120, 10, 20, 20), 100, 80))
        self.assertIsNone(clip_bbox_to_source((10, 10, 0, 20), 100, 80))
        self.assertIsNone(clip_bbox_to_source(None, 100, 80))

        transform = renderer(100, 80, format="source").next_transform((120, 10, 20, 20), None)
        self.assertEqual(transform.crop_xyxy, (0.0, 0.0, 100.0, 80.0))

    def test_missing_target_holds_29_frames_then_resets(self):
        stream = renderer(200, 100, format="source")
        selected = stream.next_transform((10, 20, 20, 40), None)
        for missing in range(1, 30):
            held = stream.next_transform(None, None)
            self.assertEqual(held.crop_xyxy, selected.crop_xyxy, missing)
        reset = stream.next_transform(None, None)
        self.assertEqual(reset.crop_xyxy, (0.0, 0.0, 200.0, 100.0))
        reacquired = stream.next_transform((170, 20, 20, 40), None)
        self.assertAlmostEqual(reacquired.map_point(180, 40)[0], 100)
        self.assertEqual(stream.next_transform(None, None).crop_xyxy, reacquired.crop_xyxy)

    def test_portrait_hold_reuses_last_crop_rectangle(self):
        # Issue #63: the held crop must equal the last target crop, not a
        # re-shifted crop built from the stored centre and scale.
        for box in ((900, 10, 120, 300), (1200, 10, 120, 1000)):
            with self.subTest(box=box):
                stream = renderer(1920, 1080, center_person=False, zoom_enabled=True)
                selected = stream.next_transform(box, None)
                for missing in range(1, 30):
                    held = stream.next_transform(None, None)
                    self.assertEqual(held.crop_xyxy, selected.crop_xyxy, missing)
                reset = stream.next_transform(None, None)
                self.assertNotEqual(reset.crop_xyxy, selected.crop_xyxy)
                base_h = 1080.0
                self.assertAlmostEqual(reset.crop_xyxy[3] - reset.crop_xyxy[1], base_h)
                self.assertAlmostEqual(
                    (reset.crop_xyxy[1] + reset.crop_xyxy[3]) / 2, 540.0
                )

    def test_portrait_crop_taller_than_source_is_held(self):
        # Only strict centering can zoom out below 1 since PNL-01.
        stream = renderer(1920, 1080, center_person=True, zoom_enabled=False)
        selected = stream.next_transform((900, 10, 120, 1000), None)
        self.assertGreater(selected.crop_xyxy[3] - selected.crop_xyxy[1], 1080)
        held = stream.next_transform(None, None)
        self.assertEqual(held.crop_xyxy, selected.crop_xyxy)

    def test_best_effort_shifts_crop_inside_source(self):
        transform = renderer(200, 100, format="source", center_person=False).next_transform(
            (0, 40, 10, 20), None
        )
        self.assertGreaterEqual(transform.crop_xyxy[0], 0)
        self.assertNotAlmostEqual(transform.map_point(5, 50)[0], 100, delta=1)

    def test_portrait_render_has_requested_pixels_and_shape(self):
        frame = np.full((108, 192, 3), (11, 22, 33), dtype=np.uint8)
        transform = renderer(192, 108).next_transform((90, 20, 20, 60), None)
        output = transform.render(frame)
        self.assertEqual(output.shape, (1280, 720, 3))
        x, y = transform.map_point(100, 50)
        np.testing.assert_array_equal(output[round(y), round(x)], frame[50, 100])


if __name__ == "__main__":
    unittest.main()
