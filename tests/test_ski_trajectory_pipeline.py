"""Two-pass runs, the ski overlay and its sidecars.

Specifications: docs/spec/video-processing.md §8,
docs/spec/ski-trajectory.md §2, §5-§7.

Contracts: VID-09, SKI-01, SKI-04, SKI-05
"""
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import src.skisense as package
from src.skisense.camera_motion import CameraStep
from src.skisense.errors import OutputError, ProcessingInterrupted
from src.skisense.ski_lines import SkiLine
from src.skisense.ski_tracking import SkiObservation
from src.skisense.two_pass import (
    PANORAMA_MAX_SIDE,
    FrameRecord,
    PanoramaBuilder,
    SkiLayer,
    SkiTracks,
)
from src.skisense.video_render import FrameTransform
from tests.fakes import (
    FakeBackend,
    FakeCapture,
    FakeTrack,
    FakeTracker,
    PipelineHarness,
    coco_pose,
    video_module,
)

ROOT = Path(__file__).resolve().parents[1]
W, H = 64, 48
BOX = (20, 6, 16, 30)


def _run_cli(*args):
    with patch.object(sys, "argv", ["run.py", *args]):
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")


class RecordingWriter:
    """``cv2.VideoWriter`` stand-in that keeps the written frames."""

    def __init__(self, path, *_args):
        self.path = path
        self.frames = []

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        Path(self.path).write_bytes(b"video")


class FixedCamera:
    """Camera tracker stub: one segment, identity transforms, always valid."""

    def __init__(self, *_args, **_kwargs):
        self.calls = 0

    def step(self, _frame, _boxes):
        self.calls += 1
        return CameraStep(0, self.calls > 1, np.eye(3), 100)


class StubObserver:
    """Ski observer whose left/right points follow the frame counter."""

    def __init__(self, *_args, **_kwargs):
        self.calls = 0
        self.released = False

    def observe(self, _frame, bbox, _identity, left_ankle, right_ankle):
        self.calls += 1
        x, y, w, h = bbox
        line = SkiLine("both", (x - 5.0, y + h), (x + w + 5.0, y + h), (x + w / 2, y + h),
                       0.0, w + 10.0, 40)
        return SkiObservation([line], (x + 4.0 + 0.1 * self.calls, y + h),
                              (x + 12.0, y + h))

    def release(self):
        self.released = True


class TwoPassPipelineTest(unittest.TestCase):

    def setUp(self):
        self.harness = PipelineHarness()
        self.addCleanup(self.harness.cleanup)
        self.harness.write_stub_video("clip.mp4")
        self.writers = []

    def _writer(self, *args):
        writer = RecordingWriter(*args)
        self.writers.append(writer)
        return writer

    def _run(self, frame_count=8, scores=(10, 50, 30, 50, 20, 40, 5, 5), expect=None,
             overrides=None, **kwargs):
        sequence = iter(list(scores) * 4)
        backend = FakeBackend(estimate=lambda _f, bbox: coco_pose(bbox, {"score": next(sequence)}))
        attributes = {
            "create_deepsort_tracker": lambda _device: FakeTracker([FakeTrack(7, BOX)]),
            "draw_info_panel": lambda *_a, **_k: None,
            "SkiObserver": StubObserver,
            "load_ski_segmenter": MagicMock(return_value=object()),
            "CameraMotionTracker": FixedCamera,
        }
        attributes.update(overrides or {})
        with self.harness.video(backend, frame_count=frame_count, detections=[BOX],
                                zoom=True, width=W, height=H, **attributes) as stack:
            stack.enter_context(patch.object(video_module.cv2, "VideoWriter",
                                             side_effect=self._writer))
            call = lambda: video_module.process_video(  # noqa: E731
                video_file="clip.mp4", target_mode="largest", **kwargs)
            if expect is None:
                call()
            else:
                with self.assertRaises(expect):
                    call()
        self.load_ski_segmenter = attributes["load_ski_segmenter"]
        return backend

    def run_dir(self) -> Path:
        dirs = self.harness.run_dirs()
        self.assertEqual(len(dirs), 1)
        return dirs[0]

    def best_shot_log(self):
        return [line for line in self.harness.logs if "ベストショット" in line]

    # -- SKI-01 ---------------------------------------------------------------

    def test_default_run_is_one_pass_without_ski_model_or_files(self):
        self._run()
        self.load_ski_segmenter.assert_not_called()
        self.assertEqual(len(self.harness.captures), 1)
        names = {p.name for p in self.run_dir().iterdir()}
        self.assertFalse(any(name.startswith("ski_") for name in names), names)

    def test_api_rejects_combinations_the_cli_refuses(self):
        for kwargs in ({"ski_trajectory": True, "fast_mode": True},
                       {"ski_lines": False},
                       {"stabilize": True, "center_person": True},
                       {"zoom_ratio": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                video_module.process_video(video_file="clip.mp4", **kwargs)

    # -- VID-09 ---------------------------------------------------------------

    def test_two_pass_matches_one_pass_frames_analyses_and_best_shot(self):
        self._run()
        one_pass_frames = len(self.writers[-1].frames)
        one_pass_best = self.best_shot_log()
        self.harness.logs.clear()
        for path in self.harness.run_dirs():
            for child in path.iterdir():
                child.unlink()
            path.rmdir()
        backend = self._run(ski_trajectory=True)
        self.assertEqual(len(self.harness.captures), 3)  # one-pass run + two passes
        self.assertEqual(len(self.writers[-1].frames), one_pass_frames)
        self.assertEqual(self.best_shot_log(), one_pass_best)
        self.assertIn("フレーム 2", one_pass_best[0])
        self.assertEqual(len(backend.estimate_calls), 8)  # pose runs in pass 1 only

    def test_frame_n_is_rendered_from_record_n(self):
        rendered = []
        real = video_module.render_normal_frame

        def spy(frame, *args, **kwargs):
            rendered.append(args[5]["score"] if args[5] else None)
            return real(frame, *args, **kwargs)

        self._run(ski_trajectory=True, overrides={"render_normal_frame": spy})
        self.assertEqual(rendered, [10, 50, 30, 50, 20, 40, 5, 5])

    def test_shorter_second_decode_warns_and_keeps_rendered_frames(self):
        counts = iter([8, 5])

        def capture(_path):
            cap = FakeCapture(next(counts), W, H, 10.0)
            self.harness.captures.append(cap)
            return cap

        self._run(ski_trajectory=True,
                  overrides={"cv2": _cv2_with_capture(capture)})
        self.assertEqual(len(self.writers[-1].frames), 5)
        self.assertTrue(any("decoded 5 of 8" in line for line in self.harness.logs))
        self.assertTrue(all(cap.released for cap in self.harness.captures))

    def test_interrupt_in_analysis_pass_writes_nothing(self):
        calls = {"n": 0}

        def detect(*_args):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return [BOX]

        self._run(ski_trajectory=True, expect=ProcessingInterrupted,
                  overrides={"run_yolo_detection": detect})
        self.assertEqual(self.writers[-1].frames, [])
        self.assertFalse((self.run_dir() / "ski_trajectory.json").exists())
        self.assertEqual(len(self.harness.captures), 1)

    def test_interrupt_in_render_pass_keeps_frames_and_writes_sidecar(self):
        real = video_module.render_normal_frame
        calls = {"n": 0}

        def render(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 4:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        self._run(ski_trajectory=True, expect=ProcessingInterrupted,
                  overrides={"render_normal_frame": render})
        self.assertEqual(len(self.writers[-1].frames), 3)
        document = json.loads((self.run_dir() / "ski_trajectory.json").read_text("utf-8"))
        self.assertEqual(len(document["frames"]), 8)

    def test_interrupt_between_passes_writes_nothing(self):
        def smooth(*_args, **_kwargs):
            raise KeyboardInterrupt

        self._run(ski_trajectory=True, expect=ProcessingInterrupted,
                  overrides={"SkiTracks": smooth})
        self.assertEqual(self.writers[-1].frames, [])
        self.assertFalse((self.run_dir() / "ski_trajectory.json").exists())

    def test_analysis_error_names_the_analysis_pass(self):
        calls = {"n": 0}

        def detect(*_args):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return [BOX]

        self._run(ski_trajectory=True, expect=RuntimeError,
                  overrides={"run_yolo_detection": detect})
        self.assertTrue(any("in the analysis pass at frame 2" in line
                            for line in self.harness.logs), self.harness.logs)

    def test_unexpected_error_names_the_pass(self):
        def render(*_args, **_kwargs):
            raise RuntimeError("boom")

        self._run(stabilize=True, expect=RuntimeError,
                  overrides={"render_normal_frame": render})
        self.assertTrue(any("in the render pass at frame 1" in line
                            for line in self.harness.logs), self.harness.logs)

    # -- SKI-05 ---------------------------------------------------------------

    def test_sidecar_has_one_entry_per_frame_with_schema_v1(self):
        self._run(ski_trajectory=True)
        document = json.loads((self.run_dir() / "ski_trajectory.json").read_text("utf-8"))
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["frame_size"], [W, H])
        self.assertEqual(set(document["settings"]),
                         {"smooth_sec", "seg_model", "seg_confidence", "motion_model"})
        frames = document["frames"]
        self.assertEqual([f["frame"] for f in frames], list(range(1, 9)))
        first = frames[0]
        self.assertEqual(set(first), {"frame", "segment", "camera_ok", "h_to_ref", "target_id",
                                      "target_bbox", "ski_lines", "left", "right"})
        self.assertEqual(first["target_id"], "7")
        self.assertEqual(first["target_bbox"], list(BOX))
        self.assertFalse(first["camera_ok"])
        self.assertTrue(frames[1]["camera_ok"])
        self.assertEqual(first["ski_lines"][0]["side"], "both")
        self.assertIsNotNone(first["left"]["raw"])
        self.assertIsNotNone(frames[3]["left"]["smoothed"])
        self.assertTrue(any("camera segment" in line for line in self.harness.logs))

    def test_panorama_only_for_segments_of_thirty_frames(self):
        self._run(frame_count=29, scores=[10] * 29, ski_trajectory=True)
        self.assertEqual(list(self.run_dir().glob("ski_panorama_*.jpg")), [])
        for path in self.harness.run_dirs():
            for child in path.iterdir():
                child.unlink()
            path.rmdir()
        self._run(frame_count=30, scores=[10] * 30, ski_trajectory=True)
        self.assertEqual([p.name for p in self.run_dir().glob("ski_panorama_*.jpg")],
                         ["ski_panorama_seg00.jpg"])

    def test_no_ski_panorama_skips_the_panorama(self):
        self._run(frame_count=30, scores=[10] * 30, ski_trajectory=True, ski_panorama=False)
        self.assertEqual(list(self.run_dir().glob("ski_panorama_*.jpg")), [])
        self.assertTrue((self.run_dir() / "ski_trajectory.json").exists())

    def test_sidecar_write_failure_is_an_output_error(self):
        self._run(ski_trajectory=True, expect=OutputError,
                  overrides={"write_json": lambda *_a: False})
        self.assertEqual(len(self.writers[-1].frames), 8)

    def test_sidecar_is_written_even_when_the_best_shot_fails(self):
        self._run(ski_trajectory=True, expect=OutputError,
                  overrides={"write_image": lambda *_a: False})
        self.assertTrue((self.run_dir() / "ski_trajectory.json").exists())

    def test_ski_overlay_follows_the_stabilized_crop(self):
        mappers = []
        real = SkiLayer.draw_over

        def spy(layer, out, mapper):
            mappers.append(mapper(np.array([[0.0, 0.0]]))[0])
            return real(layer, out, mapper)

        with patch.object(SkiLayer, "draw_over", spy):
            self._run(ski_trajectory=True, stabilize=True, video_format="portrait")
        self.assertEqual(len(mappers), 8)
        # Source (0, 0) lies left of / above a crop that sits inside the source.
        self.assertTrue(all(p[0] <= 0 and p[1] <= 0 for p in mappers))
        self.assertTrue(any(p[0] < 0 or p[1] < 0 for p in mappers))

    def test_ski_model_is_released_in_cleanup(self):
        observers = []

        def make(*args, **kwargs):
            observers.append(StubObserver(*args, **kwargs))
            return observers[-1]

        self._run(ski_trajectory=True, overrides={"SkiObserver": make})
        self.load_ski_segmenter.assert_called_once()
        self.assertTrue(observers[0].released)
        self.assertEqual(observers[0].calls, 8)


def _cv2_with_capture(factory):
    """The real cv2 module with ``VideoCapture`` replaced by ``factory``."""
    real = video_module.cv2

    class Proxy:
        def __getattr__(self, name):
            return getattr(real, name)

    proxy = Proxy()
    proxy.VideoCapture = factory
    proxy.VideoWriter = lambda *a: real.VideoWriter(*a)
    return proxy


def _panning_records(count: int, pan: float = 4.0):
    """A camera panning ``pan`` px/frame over a fixed snow point at ref x=300."""
    records = []
    for i in range(count):
        h_to_ref = np.eye(3)
        h_to_ref[0, 2] = pan * i          # current pixel x + pan*i = reference x
        point = (300.0 - pan * i, 200.0)  # the fixed point in this frame's pixels
        records.append(FrameRecord(i + 1, (0, 0, 10, 10), True, "1", None, None,
                                   segment=0, camera_ok=i > 0, h_to_ref=h_to_ref,
                                   ski=SkiObservation([], point, None)))
    return records


class CameraCompensationTest(unittest.TestCase):
    """SKI-04/SKI-05: trails and panoramas live in the reference frame."""

    def test_trail_ends_on_the_current_point_in_frame_pixels(self):
        records = _panning_records(20)
        tracks = SkiTracks(records, fps=30, smooth_sec=0.07)
        for record in records[6:]:
            curve = tracks.trails(record)["left"][0]
            np.testing.assert_allclose(curve[-1], record.ski.left, atol=0.5)
            np.testing.assert_allclose(tracks.smoothed(record, "left"), record.ski.left,
                                       atol=0.5)

    def test_panorama_canvas_is_bounded_and_failures_are_collected(self):
        records = _panning_records(60, pan=200.0)  # sweeps far beyond 4000 px
        tracks = SkiTracks(records, fps=30, smooth_sec=0.07)
        with tempfile.TemporaryDirectory() as tmp:
            builder = PanoramaBuilder(records, 1920, 1080, tracks, tmp)
            for (_offset, size) in builder._layout.values():
                self.assertLessEqual(max(size), PANORAMA_MAX_SIDE)
            frame = np.full((1080, 1920, 3), 90, np.uint8)
            for index, record in enumerate(records):
                builder.add(index, record, frame)
            self.assertEqual(len(builder.written), 1)
            image = cv2.imread(builder.written[0])
            self.assertLessEqual(max(image.shape[:2]), PANORAMA_MAX_SIDE)
            bad = PanoramaBuilder(records, 1920, 1080, tracks, str(Path(tmp) / "missing"))
            for index, record in enumerate(records):
                bad.add(index, record, frame)
            self.assertEqual(len(bad.failed), 1)


class DrawingOrderTest(unittest.TestCase):
    """SKI-04: frame, trails, box and skeleton, ski lines and points, panel."""

    def test_layers_are_drawn_in_order(self):
        calls = []
        layer = MagicMock()
        layer.draw_under.side_effect = lambda *_a: calls.append("trails")
        layer.draw_over.side_effect = lambda *_a: calls.append("lines+points")
        renderer = MagicMock()
        renderer.options.format = "source"
        transform = FrameTransform((0, 0, W, H), W, H)
        entry, analysis = coco_pose(BOX, {"score": 10})
        with patch.object(video_module, "draw_target_overlay_with_transform",
                          side_effect=lambda *_a: calls.append("target")), \
                patch.object(video_module, "draw_info_panel",
                             side_effect=lambda *_a, **_k: calls.append("panel")):
            video_module.render_normal_frame(
                np.zeros((H, W, 3), np.uint8), None, W, H, BOX, entry, analysis,
                renderer, transform=transform, ski_layer=layer,
            )
        self.assertEqual(calls, ["trails", "target", "lines+points", "panel"])

    def test_options_hide_trails_points_and_lines(self):
        line = SkiLine("left", (5.0, 40.0), (40.0, 40.0), (22.5, 40.0), 0.0, 35.0, 30)
        observation = SkiObservation([line], (20.0, 40.0), None)
        trails = {"left": [np.array([[5.0, 10.0], [40.0, 30.0]])], "right": []}
        points = {"left": (20.0, 40.0), "right": None}
        identity = lambda p: np.asarray(p, float)  # noqa: E731
        for trails_on, lines_on in ((True, True), (False, True), (True, False)):
            out = np.zeros((H, W, 3), np.uint8)
            layer = SkiLayer(trails, observation, points, 1, trails_on, lines_on)
            layer.draw_under(out, identity)
            under = out.copy()
            layer.draw_over(out, identity)
            with self.subTest(trails=trails_on, lines=lines_on):
                self.assertEqual(bool(under.any()), trails_on)
                self.assertEqual(bool((out != under).any()), trails_on or lines_on)

    def test_shared_line_is_never_drawn(self):
        line = SkiLine("both", (5.0, 40.0), (40.0, 40.0), (22.5, 40.0), 0.0, 35.0, 30)
        out = np.zeros((H, W, 3), np.uint8)
        SkiLayer({}, SkiObservation([line]), {}, 1).draw_over(out, lambda p: np.asarray(p))
        self.assertFalse(out.any())


class SkiCliTest(unittest.TestCase):

    def assert_cli_error(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            _run_cli(*args)
        self.assertEqual(ctx.exception.code, 2, err.getvalue())

    def test_argument_rules(self):
        self.assert_cli_error("x.jpg", "--image", "--ski-trajectory")
        self.assert_cli_error("x.mp4", "--fast", "--ski-trajectory")
        for flag in ("--no-ski-trails", "--no-ski-lines", "--no-ski-panorama"):
            self.assert_cli_error("x.mp4", flag)
            self.assert_cli_error("x.jpg", "--image", flag)

    def test_options_are_forwarded(self):
        with patch.object(package, "process_video") as process:
            _run_cli("clip.mp4", "--ski-trajectory", "--no-ski-lines", "--no-ski-panorama")
        kwargs = process.call_args.kwargs
        self.assertTrue(kwargs["ski_trajectory"])
        self.assertTrue(kwargs["ski_trails"])
        self.assertFalse(kwargs["ski_lines"])
        self.assertFalse(kwargs["ski_panorama"])


if __name__ == "__main__":
    unittest.main()
