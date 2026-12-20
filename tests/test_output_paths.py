"""Unique run directories and source-copy naming (Issue #27).

Contract: docs/spec/output-and-failure-semantics.md §1.1. Pipelines are
mocked, so these tests run on CPU without model weights and write only to
temporary directories.

Contracts: OUT-03
"""
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from src.skialyze import output_paths
from src.skialyze.output_paths import create_run_output_dir, source_copy_name
from tests.fakes import FakeBackend, PipelineHarness, image_module, video_module

NOW = datetime(2026, 12, 7, 9, 30, 15)


class CreateRunOutputDirTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_first_run_keeps_the_legacy_name(self):
        path = create_run_output_dir(self.root, now=NOW)
        self.assertEqual(Path(path), self.root / "20261207_093015")
        self.assertTrue(Path(path).is_dir())

    def test_collisions_get_incrementing_suffixes(self):
        paths = [Path(create_run_output_dir(self.root, now=NOW)) for _ in range(3)]
        self.assertEqual(
            [p.name for p in paths],
            ["20261207_093015", "20261207_093015_2", "20261207_093015_3"],
        )

    def test_existing_directory_and_contents_are_never_reused(self):
        existing = self.root / "20261207_093015"
        existing.mkdir()
        (existing / "keep.txt").write_text("x")
        path = Path(create_run_output_dir(self.root, now=NOW))
        self.assertEqual(path.name, "20261207_093015_2")
        self.assertEqual(os.listdir(path), [])
        self.assertTrue((existing / "keep.txt").is_file())

    def test_comparison_prefix(self):
        first = Path(create_run_output_dir(self.root, "comparison_", now=NOW))
        second = Path(create_run_output_dir(self.root, "comparison_", now=NOW))
        self.assertEqual(first.name, "comparison_20261207_093015")
        self.assertEqual(second.name, "comparison_20261207_093015_2")

    def test_race_on_creation_retries_the_next_suffix(self):
        real_makedirs = os.makedirs
        attempts = []

        def racing(path, *args, **kwargs):
            attempts.append(Path(path).name)
            if len(attempts) == 1:
                # Another process wins the base name just before this attempt.
                real_makedirs(path)
            return real_makedirs(path, *args, **kwargs)

        with patch.object(output_paths.os, "makedirs", side_effect=racing):
            path = Path(create_run_output_dir(self.root, now=NOW))
        self.assertEqual(attempts, ["20261207_093015", "20261207_093015_2"])
        self.assertEqual(path.name, "20261207_093015_2")

    def test_creation_is_exclusive(self):
        with patch.object(output_paths.os, "makedirs") as makedirs:
            create_run_output_dir(self.root, now=NOW)
        self.assertIs(makedirs.call_args.kwargs.get("exist_ok"), False)


class SourceCopyNameTest(unittest.TestCase):

    def test_extension_mapping(self):
        cases = [
            ("video", "clip.MOV", "video.mov"),
            ("video", "x.mp4", "video.mp4"),
            ("image", "skier.png", "image.png"),
            ("image", "a.JPG", "image.jpg"),
            ("image", "b.jpeg", "image.jpeg"),
            ("video", "noext", "video"),
            ("image", "dir.d/noext", "image"),
            ("video", "my.clip.WebM", "video.webm"),
        ]
        for stem, source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(source_copy_name(stem, source), expected)

    def test_accepts_path_objects(self):
        self.assertEqual(source_copy_name("video", Path("a") / "c.MOV"), "video.mov")


class _Pipeline:
    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)


class ProcessImageOutputTest(_Pipeline, unittest.TestCase):

    def _run(self, name):
        self.harness.write_image(name)
        with self.harness.image(FakeBackend(), []):
            image_module.process_image(image_file=name)

    def test_png_source_keeps_its_extension_in_a_fresh_directory(self):
        self._run("skier.png")
        (run,) = self.harness.run_dirs()
        self.assertTrue((run / "image.png").is_file())
        self.assertFalse((run / "image.jpg").exists())
        self.assertTrue((run / "image_pose.jpg").is_file())

    def test_jpg_source_keeps_the_legacy_name(self):
        self._run("skier.jpg")
        (run,) = self.harness.run_dirs()
        self.assertTrue((run / "image.jpg").is_file())

    def test_two_runs_in_the_same_second_get_different_directories(self):
        with patch.object(output_paths, "datetime") as fake_dt:
            fake_dt.now.return_value = NOW
            self._run("skier.png")
            self._run("skier.png")
        names = [p.name for p in self.harness.run_dirs()]
        self.assertEqual(names, ["20261207_093015", "20261207_093015_2"])
        for run in self.harness.run_dirs():
            self.assertTrue((run / "image.png").is_file())


class ProcessVideoOutputTest(_Pipeline, unittest.TestCase):

    def _run(self, name):
        self.harness.write_stub_video(name)
        with self.harness.video(FakeBackend(), frame_count=2):
            video_module.process_video(
                video_file=name, fast_mode=True, target_mode="largest",
                video_format="source",
            )

    def test_mov_source_keeps_its_extension_in_a_fresh_directory(self):
        self._run("clip.MOV")
        (run,) = self.harness.run_dirs()
        copy = run / "video.mov"
        self.assertEqual(copy.read_bytes(), b"placeholder video bytes")
        self.assertFalse((run / "video.mp4").exists())
        self.assertTrue((run / "video_pose_fast.mp4").is_file())

    def test_mp4_source_keeps_the_legacy_name(self):
        self._run("clip.mp4")
        (run,) = self.harness.run_dirs()
        self.assertTrue((run / "video.mp4").is_file())

    def test_two_runs_in_the_same_second_get_different_directories(self):
        with patch.object(output_paths, "datetime") as fake_dt:
            fake_dt.now.return_value = NOW
            self._run("clip.mov")
            self._run("clip.mov")
        names = [p.name for p in self.harness.run_dirs()]
        self.assertEqual(names, ["20261207_093015", "20261207_093015_2"])


if __name__ == "__main__":
    unittest.main()
