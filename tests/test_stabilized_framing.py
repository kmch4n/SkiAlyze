"""Stabilized crops for --stabilize, the default framing of portrait video.

Specification: docs/spec/zoom-and-rendering.md §9.

Contracts: STAB-01, STAB-02, STAB-03
"""
import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.skialyze.stabilized_framing import (
    FramingInput,
    StabilizeSettings,
    stabilized_crops,
)
from tests.fakes import FakeBackend, FakeTrack, FakeTracker, PipelineHarness, coco_pose, video_module

ROOT = Path(__file__).resolve().parents[1]

SW, SH = 1920, 1080
OW, OH = 720, 1280            # portrait output
ASPECT = OW / OH
BASE_W = SH * 9 / 16          # portrait base width of a 1080p source
FPS = 30.0
NO_SMOOTH = StabilizeSettings(center_sec=0.0, zoom_sec=0.0, max_extra_zoom=1.5)


def product_crop(cx: float, cy: float, width: float):
    return (cx - width / 2, cy - width / ASPECT / 2, cx + width / 2, cy + width / ASPECT / 2)


def frame(chest, crop_w=400.0, feet_y=None, segment=0, identity="1", crop_center=None):
    cx, cy = crop_center or chest or (SW / 2, SH / 2)
    return FramingInput(product_crop(cx, cy, crop_w), chest, feet_y, np.eye(3), segment,
                        identity if chest else None)


def crops_for(frames, settings=NO_SMOOTH, portrait=False):
    return stabilized_crops(frames, SW, SH, OW, OH, BASE_W, FPS, settings,
                            portrait=portrait)


class StabilizedCropTest(unittest.TestCase):

    def test_opening_unselected_frame_uses_next_selected_crop_in_same_segment(self):
        frames = [
            frame(None, crop_center=(960.0, 540.0)),
            frame((700.0, 540.0), feet_y=670.0),
        ]
        crops = crops_for(frames, portrait=True)
        self.assertEqual(crops[0], crops[1])
        self.assert_inside_with_aspect(crops)

    def test_opening_crop_is_not_borrowed_across_cut_or_without_next_pose(self):
        unselected = frame(None, crop_center=(960.0, 540.0))
        after_cut = frame((700.0, 540.0), feet_y=670.0, segment=1)
        same_segment = frame((700.0, 540.0), feet_y=670.0)
        still_unselected = frame(None, crop_center=(700.0, 540.0))
        self.assertNotEqual(*crops_for([unselected, after_cut], portrait=True))
        self.assertNotEqual(*crops_for([unselected, still_unselected], portrait=True))
        self.assertNotEqual(*crops_for([unselected, same_segment]))

    def assert_inside_with_aspect(self, crops):
        for x1, y1, x2, y2 in crops:
            self.assertGreaterEqual(x1, -1e-6)
            self.assertGreaterEqual(y1, -1e-6)
            self.assertLessEqual(x2, SW + 1e-6)
            self.assertLessEqual(y2, SH + 1e-6)
            self.assertAlmostEqual((x2 - x1) / (y2 - y1), ASPECT, places=6)

    def test_centred_chest_that_fits_is_at_the_centre(self):
        crops = crops_for([frame((960.0, 540.0), feet_y=640.0)] * 10)
        self.assert_inside_with_aspect(crops)
        x1, y1, x2, y2 = crops[5]
        self.assertAlmostEqual((x1 + x2) / 2, 960.0, delta=1.0)
        self.assertAlmostEqual((y1 + y2) / 2, 540.0, delta=1.0)
        self.assertAlmostEqual(x2 - x1, 400.0, delta=1.0)

    def test_chest_near_an_edge_zooms_in_up_to_the_limit(self):
        # Chest 300 px below the top: a centred 400 px wide crop needs 355 px
        # above the chest, so the crop zooms in to 2 * 300 * a and stays centred.
        crops = crops_for([frame((960.0, 300.0), feet_y=400.0)])
        x1, y1, x2, y2 = crops[0]
        self.assertAlmostEqual(x2 - x1, 2 * 300.0 * ASPECT, delta=1.0)
        self.assertAlmostEqual((y1 + y2) / 2, 300.0, delta=1.0)
        # Closer to the edge the extra zoom stops at 1.5x and the crop shifts.
        crops = crops_for([frame((960.0, 60.0), feet_y=160.0)])
        x1, y1, x2, y2 = crops[0]
        self.assertAlmostEqual(x2 - x1, 400.0 / 1.5, delta=1.0)
        self.assertAlmostEqual(y1, 0.0, delta=1e-6)
        self.assert_inside_with_aspect(crops)

    def test_feet_limit_wins_over_extra_zoom(self):
        # Feet 200 px below the chest need a crop at least 200/0.45*a wide.
        crops = crops_for([frame((960.0, 150.0), feet_y=350.0)])
        feet_w = 200.0 / 0.45 * ASPECT
        x1, _y1, x2, _y2 = crops[0]
        self.assertGreaterEqual(x2 - x1, feet_w - 1e-6)

    def test_feet_limit_wins_over_zoom_smoothing(self):
        frames = [frame((960.0, 540.0), crop_w=200.0, feet_y=640.0) for _ in range(30)]
        frames[15] = frame((960.0, 540.0), crop_w=200.0, feet_y=900.0)
        settings = StabilizeSettings(center_sec=0.0, zoom_sec=0.5, max_extra_zoom=1.5)
        crops = crops_for(frames, settings)
        x1, _y1, x2, _y2 = crops[15]
        self.assertGreaterEqual(x2 - x1, 360.0 / 0.45 * ASPECT - 1e-6)

    def test_zoom_jitter_is_reduced(self):
        rng = np.random.default_rng(0)
        widths = 400.0 * np.exp(rng.normal(0, 0.08, 120))
        frames = [frame((960.0, 540.0), crop_w=w, feet_y=600.0) for w in widths]
        settings = StabilizeSettings(center_sec=0.07, zoom_sec=0.5, max_extra_zoom=1.5)
        crops = np.array(crops_for(frames, settings))
        out_w = crops[:, 2] - crops[:, 0]
        self.assertLess(np.std(np.diff(np.log(out_w))), 0.2 * np.std(np.diff(np.log(widths))))

    def test_runs_split_at_a_segment_change(self):
        frames = [frame((960.0, 540.0), crop_w=200.0, feet_y=600.0, segment=0)
                  for _ in range(20)]
        frames += [frame((960.0, 540.0), crop_w=500.0, feet_y=600.0, segment=1)
                   for _ in range(20)]
        settings = StabilizeSettings(center_sec=0.0, zoom_sec=0.5, max_extra_zoom=1.5)
        crops = np.array(crops_for(frames, settings))
        widths = crops[:, 2] - crops[:, 0]
        self.assertAlmostEqual(widths[19], 200.0, delta=1.0)
        self.assertAlmostEqual(widths[20], 500.0, delta=1.0)

    def test_runs_split_at_a_target_change_and_gaps_keep_the_identity(self):
        settings = StabilizeSettings(center_sec=0.0, zoom_sec=0.5, max_extra_zoom=1.5)
        frames = [frame((960.0, 540.0), crop_w=200.0, feet_y=600.0, identity="1")
                  for _ in range(20)]
        frames += [frame((960.0, 540.0), crop_w=500.0, feet_y=600.0, identity="2")
                   for _ in range(20)]
        widths = np.array(crops_for(frames, settings))
        widths = widths[:, 2] - widths[:, 0]
        self.assertAlmostEqual(widths[19], 200.0, delta=1.0)
        self.assertAlmostEqual(widths[20], 500.0, delta=1.0)
        # A frame without a target inside one identity's run does not split it.
        frames = [frame((960.0, 540.0), crop_w=300.0, feet_y=600.0) for _ in range(20)]
        frames[10] = frame(None, crop_w=300.0, crop_center=(960.0, 540.0))
        widths = np.array(crops_for(frames, settings))
        np.testing.assert_allclose(widths[:, 2] - widths[:, 0], 300.0, atol=1.0)

    def test_frames_without_chest_use_the_product_centre(self):
        crops = crops_for([frame(None, crop_center=(500.0, 400.0))])
        x1, y1, x2, y2 = crops[0]
        self.assertAlmostEqual((x1 + x2) / 2, 500.0, delta=1.0)
        self.assertAlmostEqual((y1 + y2) / 2, 400.0, delta=1.0)

    def test_chest_is_smoothed_in_the_reference_frame(self):
        # The camera pans 4 px per frame; the chest is fixed on the snow, so
        # in frame pixels it moves -4 px per frame. Smoothing in the reference
        # frame must still put the crop centre on the chest of every frame.
        frames = []
        for i in range(40):
            h_to_ref = np.eye(3)
            h_to_ref[0, 2] = 4.0 * i
            chest = (1000.0 - 4.0 * i, 540.0)
            frames.append(FramingInput(product_crop(*chest, 400.0), chest, 640.0, h_to_ref,
                                       0, "1"))
        settings = StabilizeSettings(center_sec=0.2, zoom_sec=0.0, max_extra_zoom=1.5)
        crops = crops_for(frames, settings)
        for i, (x1, _y1, x2, _y2) in enumerate(crops):
            self.assertAlmostEqual((x1 + x2) / 2, 1000.0 - 4.0 * i, delta=1.0)

    def test_empty_input(self):
        self.assertEqual(crops_for([]), [])


class StabilizeOptionTest(unittest.TestCase):

    def assert_cli_error(self, *args):
        err = io.StringIO()
        with patch.object(sys, "argv", ["run.py", *args]),                 contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        self.assertEqual(ctx.exception.code, 2, err.getvalue())

    def test_cli_rules(self):
        self.assert_cli_error("clip.mp4", "--stabilize", "--fast")
        self.assert_cli_error("clip.mp4", "--stabilize", "--center-person")
        self.assert_cli_error("skier.jpg", "--image", "--stabilize")
        self.assert_cli_error("clip.mp4", "--stabilize", "--no-stabilize")
        self.assert_cli_error("skier.jpg", "--image", "--no-stabilize")

    def cli_stabilize(self, *args):
        """The ``stabilize`` argument run.py passes to process_video."""
        calls = []
        with patch.object(sys, "argv", ["run.py", *args]),                 patch("src.skialyze.process_video", side_effect=lambda **kw: calls.append(kw)):
            runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        return calls[0]["stabilize"]

    def test_cli_passes_the_choice_or_none(self):
        self.assertIsNone(self.cli_stabilize("clip.mp4", "--video-format", "portrait"))
        self.assertTrue(self.cli_stabilize("clip.mp4", "--stabilize"))
        self.assertFalse(self.cli_stabilize("clip.mp4", "--video-format", "portrait",
                                            "--no-stabilize"))
        # Not stabilized anyway: --no-stabilize is allowed with --fast and --center-person.
        self.assertFalse(self.cli_stabilize("clip.mp4", "--no-stabilize", "--fast"))
        self.assertFalse(self.cli_stabilize("clip.mp4", "--no-stabilize", "--center-person"))

    def _run(self, zoom, **kwargs):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        box = (40, 20, 30, 60)
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(bbox, {"score": 10}))
        transforms = []
        real = video_module.render_normal_frame

        def render(*args, **kw):
            transforms.append(kw.get("transform"))
            return real(*args, **kw)

        kwargs.setdefault("stabilize", True)
        if backend is not None and kwargs.get("fast_mode"):
            backend = FakeBackend(
                estimate_full_frame=lambda _f: [coco_pose(box, {"score": 10})])
        with harness.video(
            backend, frame_count=12, detections=[box], zoom=zoom, width=160, height=90,
            create_deepsort_tracker=lambda _d: FakeTracker([FakeTrack(1, box)]),
            draw_info_panel=lambda *_a, **_k: None, render_normal_frame=render,
        ):
            video_module.process_video(video_file="clip.mp4", target_mode="largest", **kwargs)
        return harness, transforms

    def test_portrait_run_uses_crops_inside_the_source(self):
        harness, transforms = self._run(zoom=True, video_format="portrait")
        self.assertEqual(len(harness.captures), 2)  # two passes
        self.assertEqual(len(transforms), 12)
        for transform in transforms:
            x1, y1, x2, y2 = transform.crop_xyxy
            self.assertTrue(0 <= x1 < x2 <= 160 and 0 <= y1 < y2 <= 90)
            self.assertAlmostEqual((x2 - x1) / (y2 - y1), 720 / 1280, places=6)

    def test_portrait_is_stabilized_by_default(self):
        harness, transforms = self._run(zoom=True, video_format="portrait", stabilize=None)
        self.assertEqual(len(harness.captures), 2)
        self.assertTrue(all(t is not None for t in transforms))

    def test_no_stabilize_keeps_portrait_one_pass(self):
        harness, transforms = self._run(zoom=True, video_format="portrait", stabilize=False)
        self.assertEqual(len(harness.captures), 1)
        self.assertTrue(all(t is None for t in transforms))

    def test_source_video_is_not_stabilized_by_default(self):
        harness, _ = self._run(zoom=True, video_format="source", stabilize=None)
        self.assertEqual(len(harness.captures), 1)

    def test_portrait_default_is_off_with_center_person_or_fast(self):
        for option in ("center_person", "fast_mode"):
            with self.subTest(option=option):
                harness, _ = self._run(zoom=True, video_format="portrait", stabilize=None,
                                       **{option: True})
                self.assertEqual(len(harness.captures), 1)
                self.assertTrue(any("Stabilized framing is off" in line
                                    for line in harness.logs), harness.logs)

    def test_explicit_stabilize_with_fast_is_rejected(self):
        with self.assertRaises(ValueError):
            self._run(zoom=True, video_format="portrait", stabilize=True, fast_mode=True)

    def test_without_renderer_it_warns_and_stays_one_pass(self):
        harness, transforms = self._run(zoom=False, video_format="source")
        self.assertEqual(len(harness.captures), 1)
        self.assertTrue(any("--stabilize has no effect" in line for line in harness.logs))


if __name__ == "__main__":
    unittest.main()
