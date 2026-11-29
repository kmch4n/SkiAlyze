"""Geometry for optional portrait and centered-person video output.

Contracts: MOB-02, MOB-03
"""

import unittest

import numpy as np

from src.skisense.video_render import (
    VideoRenderOptions,
    VideoRenderer,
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
