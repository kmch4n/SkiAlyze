"""Frame de-duplication, deferred output directory and checked writes in compare (Issue #72).

Contract: docs/spec/model-comparison.md §2 and §3. Detector and backends are
fakes, so these tests run on CPU without weights and write only to temporary
directories.

Contracts: CMP-01, CMP-03
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.skialyze import pose_comparison
from src.skialyze.pose_topology import COCO_17

BBOX = (10, 10, 40, 80)


class FakeLandmark:
    def __init__(self):
        self.x = 0.5
        self.y = 0.5
        self.visibility = 0.9


class FakeBackend:
    def estimate(self, frame, bbox):
        entry = {"bbox": bbox, "topology": COCO_17,
                 "landmarks": [FakeLandmark() for _ in range(17)]}
        return entry, None

    def close(self):
        pass


class CompareRobustnessTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out_root = self.root / "output"
        self.out_root.mkdir()
        self.frame = np.zeros((200, 200, 3), dtype=np.uint8)
        self.detections = [BBOX]
        self.requested = []
        self.original_write = pose_comparison.write_image

    def run_compare(self, indices=None, write_image=None, output_dir=None,
                    detector_error=None):
        def load_samples(path, requested):
            self.requested.append(list(requested))
            return [(i, self.frame.copy()) for i in requested or [0]]

        def load_detector(*args):
            if detector_error:
                raise detector_error
            return object()

        patches = [
            patch.object(pose_comparison, "OUTPUT_DIR", self.out_root),
            patch.object(pose_comparison, "_load_samples", load_samples),
            patch.object(pose_comparison, "_make_backend",
                         lambda *a: FakeBackend()),
            patch("src.skialyze.main.resolve_device",
                  lambda pref: ("cpu", False, "cpu")),
            patch("src.skialyze.main.load_yolo_model", load_detector),
            patch("src.skialyze.main.run_yolo_detection",
                  lambda *a: list(self.detections)),
        ]
        if write_image is not None:
            patches.append(patch.object(pose_comparison, "write_image",
                                        write_image))
        input_file = self.root / "clip.mp4"
        input_file.write_bytes(b"x")
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            return pose_comparison.compare(str(input_file), ["yolo26"],
                                           indices=indices,
                                           output_dir=output_dir)

    def test_duplicate_frame_indices_are_removed_in_order(self):
        out = self.run_compare(indices=[30, 10, 30, 10, 20])
        self.assertEqual(self.requested, [[30, 10, 20]])
        record = json.loads((out / "results.json").read_text("utf-8"))
        self.assertEqual(list(record["frames"]), ["30", "10", "20"])
        html = (out / "index.html").read_text("utf-8")
        self.assertEqual(html.count("<h2>Frame 30</h2>"), 1)

    def test_no_directory_is_left_when_no_person_is_detected(self):
        self.detections = []
        with self.assertRaises(ValueError):
            self.run_compare(indices=[1])
        self.assertEqual(list(self.out_root.iterdir()), [])

    def test_no_directory_is_left_when_detector_fails_to_load(self):
        with self.assertRaises(RuntimeError):
            self.run_compare(indices=[1], detector_error=RuntimeError("boom"))
        self.assertEqual(list(self.out_root.iterdir()), [])

    def test_explicit_output_dir_is_still_created(self):
        target = self.root / "custom" / "run"
        out = self.run_compare(indices=[1], output_dir=target)
        self.assertEqual(out, target)
        self.assertTrue((target / "results.json").is_file())

    def test_failed_overlay_write_is_an_error_not_a_dangling_reference(self):
        def write(path, image, *args):
            if str(path).endswith("_yolo26.jpg"):
                return False
            return self.original_write(path, image, *args)

        out = self.run_compare(indices=[1], write_image=write)
        record = json.loads((out / "results.json").read_text("utf-8"))
        result = record["frames"]["1"]["models"]["yolo26"]
        self.assertEqual(result["status"], "error")
        self.assertNotIn("overlay", result)
        self.assertIn("frame_000001_yolo26.jpg", result["error"])
        self.assertNotIn(str(out), result["error"])
        self.assertFalse((out / "frame_000001_yolo26.jpg").exists())

    def test_failed_contact_sheet_write_is_recorded_and_not_linked(self):
        def write(path, image, *args):
            if str(path).endswith("_comparison.jpg"):
                return False
            return self.original_write(path, image, *args)

        out = self.run_compare(indices=[1, 2], write_image=write)
        record = json.loads((out / "results.json").read_text("utf-8"))
        for key in ("1", "2"):
            frame = record["frames"][key]
            self.assertNotIn("comparison", frame)
            self.assertIn("comparison_error", frame)
            self.assertNotIn(str(out), frame["comparison_error"])
        html = (out / "index.html").read_text("utf-8")
        self.assertNotIn("_comparison.jpg", html)

    def test_successful_run_still_links_every_file(self):
        out = self.run_compare(indices=[1])
        record = json.loads((out / "results.json").read_text("utf-8"))
        frame = record["frames"]["1"]
        self.assertTrue((out / frame["comparison"]).is_file())
        self.assertTrue((out / frame["models"]["yolo26"]["overlay"]).is_file())
        self.assertIn(frame["comparison"],
                      (out / "index.html").read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
