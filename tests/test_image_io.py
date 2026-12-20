"""Image file I/O through bytes so non-ASCII paths work (#59).

Specification: docs/spec/output-and-failure-semantics.md §1.2.

Contracts: OUT-04, SNS-02
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.skialyze import image_io
from src.skialyze.image_io import read_image, write_image
from tests.fakes import FakeBackend, PipelineHarness, coco_pose, image_module, video_module

# Japanese and accented names: the Windows OpenCV path APIs mangle both.
UNICODE_DIR = "日本語_スキー_é"


def _image() -> np.ndarray:
    image = np.zeros((12, 16, 3), np.uint8)
    image[:, :8] = (0, 0, 255)
    return image


class ImageIoTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / UNICODE_DIR
        self.root.mkdir()

    def test_round_trip_under_a_non_ascii_directory(self):
        for name in ("b.jpg", "b.png", "画像.jpg"):
            with self.subTest(name=name):
                path = self.root / name
                self.assertTrue(write_image(str(path), _image()))
                self.assertTrue(path.is_file())
                self.assertEqual(sorted(os.listdir(self._tmp.name)), [UNICODE_DIR])
                loaded = read_image(str(path))
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded.shape, (12, 16, 3))
                self.assertGreater(int(loaded[0, 0, 2]), 200)

    def test_jpeg_quality_parameter_is_applied(self):
        noisy = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
        low, high = self.root / "low.jpg", self.root / "high.jpg"
        self.assertTrue(write_image(str(low), noisy, [cv2.IMWRITE_JPEG_QUALITY, 10]))
        self.assertTrue(write_image(str(high), noisy, [cv2.IMWRITE_JPEG_QUALITY, 95]))
        self.assertLess(low.stat().st_size, high.stat().st_size)

    def test_exif_orientation_matches_imread(self):
        from PIL import Image  # installed with ultralytics

        image = np.zeros((20, 40, 3), np.uint8)
        image[:, :20] = 255
        path = Path(self._tmp.name) / "exif6.jpg"   # ASCII path: imread works
        pil = Image.fromarray(image)
        exif = pil.getexif()
        exif[0x0112] = 6                            # rotate 90 degrees clockwise
        pil.save(path, exif=exif.tobytes())
        expected = cv2.imread(str(path))
        loaded = read_image(path)
        self.assertEqual(loaded.shape, (40, 20, 3))
        self.assertTrue(np.array_equal(loaded, expected))

    def test_accepts_path_objects(self):
        path = self.root / "p.png"
        self.assertTrue(write_image(path, _image()))
        self.assertIsNotNone(read_image(path))

    def test_missing_empty_and_corrupt_files_read_as_none(self):
        empty = self.root / "empty.jpg"
        empty.write_bytes(b"")
        corrupt = self.root / "corrupt.jpg"
        corrupt.write_bytes(b"not an image")
        for path in (self.root / "missing.jpg", empty, corrupt, self.root):
            with self.subTest(path=path.name):
                self.assertIsNone(read_image(str(path)))

    def test_unwritable_path_or_unknown_extension_returns_false(self):
        self.assertFalse(write_image(str(self.root / "no" / "dir.jpg"), _image()))
        self.assertFalse(write_image(str(self.root / "b.unknownext"), _image()))
        self.assertFalse(write_image(str(self.root / "noext"), _image()))
        self.assertEqual(os.listdir(self.root), [])

    def test_opencv_path_apis_are_not_used(self):
        with patch.object(image_io.cv2, "imread", side_effect=AssertionError("imread")), \
                patch.object(image_io.cv2, "imwrite", side_effect=AssertionError("imwrite")):
            path = self.root / "x.jpg"
            self.assertTrue(write_image(str(path), _image()))
            self.assertIsNotNone(read_image(str(path)))


class CallSitesUseTheHelperTest(unittest.TestCase):
    """Pipelines read and write images through ``image_io``, not cv2 paths."""

    def test_image_pipeline_reads_and_writes_through_bytes(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_image("skier.png")
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(
            bbox, {"angles": {}, "evaluations": {}, "score": 60}))
        with harness.image(backend), \
                patch.object(image_module.cv2, "imread", side_effect=AssertionError("imread")), \
                patch.object(image_module.cv2, "imwrite", side_effect=AssertionError("imwrite")):
            image_module.process_image(image_file="skier.png")
        run = harness.run_dirs()[0]
        self.assertIsNotNone(read_image(run / "image_pose.jpg"))

    def test_video_does_not_attempt_to_write_best_shot(self):
        harness = PipelineHarness()
        self.addCleanup(harness.cleanup)
        harness.write_stub_video("clip.mp4")
        backend = FakeBackend(estimate_full_frame=lambda _frame: [coco_pose(
            (10, 5, 20, 30), {"angles": {}, "evaluations": {}, "score": 70})])
        with harness.video(backend, frame_count=2,
                           draw_info_panel=lambda *_a, **_kw: None), \
                patch.object(video_module.cv2, "imwrite", side_effect=AssertionError("imwrite")):
            video_module.process_video(video_file="clip.mp4", fast_mode=True,
                                       target_mode="largest")
        run = harness.run_dirs()[0]
        self.assertFalse((run / "best_shot.jpg").exists())


if __name__ == "__main__":
    unittest.main()
