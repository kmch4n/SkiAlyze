"""Frosted information columns on source-size video.

Contracts: PNL-02
"""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageDraw

from src.skialyze import main as main_module
from src.skialyze.lean_history import LeanHistory
from tests.fakes import FakeBackend, FakeTrack, FakeTracker, PipelineHarness, video_module
from tests.test_portrait_panel import LABELS, analysis


class SourcePanelTest(unittest.TestCase):
    def draw(self, width, height, result=None, history=None):
        frame = np.full((height, width, 3), 100, np.uint8)
        texts = []
        original = ImageDraw.ImageDraw.text

        def capture(draw, xy, value, *args, **kwargs):
            texts.append(value)
            return original(draw, xy, value, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", capture):
            main_module.draw_info_panel(frame, result, portrait=False, history=history)
        return texts, frame

    def test_source_video_uses_the_portrait_content_without_old_title(self):
        history = LeanHistory(10.0)
        for _ in range(8):
            history.update({"edge": {"left": 20.0, "right": 20.0}})
        texts, _ = self.draw(1920, 1080, analysis(), history)
        self.assertEqual([value for value in texts if value in LABELS],
                         ["Knee bend", "Hip bend", "Shoulder tilt", "Angulation",
                          "Turn", "Edge, last 3 s", "Edge angle", "Inclination"])
        self.assertNotIn("Pose Analysis", texts)
        self.assertIn("1", texts)

    def test_only_scaled_side_columns_change_pixels(self):
        for width, height in ((1920, 1080), (1280, 720)):
            with self.subTest(size=(width, height)):
                _, frame = self.draw(width, height, analysis(), LeanHistory(30.0))
                scale = min(width / 720, height / 720)
                margin = round(44 * scale)
                column = round(140 * scale)
                top = round(100 * scale)
                ys, xs = np.nonzero(np.any(frame != 100, axis=2))
                self.assertGreater(len(xs), 1000)
                self.assertTrue(np.all(ys >= top))
                self.assertTrue(np.all(((margin <= xs) & (xs < margin + column)) |
                                       ((width - margin - column <= xs) &
                                        (xs < width - margin))))
                self.assertTrue(np.any((xs >= margin + column - 20) &
                                       (xs < margin + column)))
                self.assertTrue(np.any((xs >= width - margin - 20) &
                                       (xs < width - margin)))
                self.assertTrue(np.all(frame[:, margin + column:width - margin - column] == 100))

    def test_missing_pose_records_a_gap_without_drawing_columns(self):
        history = LeanHistory(10.0)
        _, drawn = self.draw(1280, 720, analysis(), history)
        _, missing = self.draw(1280, 720, None, history)
        self.assertFalse(np.all(drawn == 100))
        self.assertTrue(np.all(missing == 100))
        self.assertEqual(list(history.trace)[-1], None)


class SourcePipelinePanelTest(unittest.TestCase):
    def test_no_info_panel_hides_source_columns(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        with harness.video(FakeBackend(), frame_count=2, width=1280, height=720), \
                patch.object(video_module, "draw_info_panel") as panel:
            video_module.process_video(
                video_file="clip.mp4", video_format="source", fast_mode=True,
                target_mode="largest",
                overlay=video_module.OverlayOptions(info_panel=False),
            )
        panel.assert_not_called()

    def test_source_video_passes_history_with_zoom_on_and_off(self):
        for zoom, fast in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(zoom=zoom, fast=fast):
                harness = PipelineHarness()
                self.addCleanup(harness.cleanup)
                harness.write_stub_video("clip.mp4")
                with harness.video(
                    FakeBackend(), frame_count=2, width=1280, height=720,
                    zoom=zoom, detections=[(500, 200, 150, 400)],
                    create_deepsort_tracker=lambda _d: FakeTracker(
                        [FakeTrack(1, (500, 200, 150, 400))]),
                ), patch.object(video_module, "draw_info_panel") as panel:
                    video_module.process_video(
                        video_file="clip.mp4", video_format="source",
                        target_mode="largest", fast_mode=fast,
                    )
                self.assertEqual(panel.call_count, 2)
                self.assertTrue(all(isinstance(call.kwargs.get("history"), LeanHistory)
                                    for call in panel.call_args_list))


if __name__ == "__main__":
    unittest.main()
