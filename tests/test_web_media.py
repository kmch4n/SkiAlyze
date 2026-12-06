"""Web alpha media probe, decode policy and frame map.

Contracts: MEDIA-01, MEDIA-02, MEDIA-03, MEDIA-04
"""
import hashlib
import io
import json
import subprocess
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.skisense.media import ALPHA_LIMITS, MediaRejected
from src.skisense.media.decode import (
    _DecodeSession,
    DECODE_POLICY_VERSION,
    canonical_size,
    check_pixel_budget,
    decode_preparation,
    relative_timestamps_us,
    source_frame_pts,
    validate_timeline,
)
from src.skisense.media.frame_map import (
    FRAME_MAP_FILENAME,
    FrameMapRow,
    jpeg_relpath,
    read_frame_map,
    validate_frame_map,
    write_frame_map,
)
from src.skisense.media.probe import (
    FfmpegTools, classify_probe, copy_source_stream, probe_asset, resolve_tools,
)
from tests.fixtures.web_media import generator

MIB = 1024 * 1024


def video_stream(**overrides):
    """Return an eligible H.264 video stream entry for a canned probe."""
    stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "profile": "High",
        "pix_fmt": "yuv420p",
        "width": 1920,
        "height": 1080,
        "time_base": "1/15360",
        "duration_ts": 153600,
        "nb_frames": "300",
    }
    stream.update(overrides)
    return stream


def audio_stream(**overrides):
    """Return an eligible AAC audio stream entry for a canned probe."""
    stream = {
        "codec_type": "audio",
        "codec_name": "aac",
        "time_base": "1/44100",
        "duration_ts": 441000,
    }
    stream.update(overrides)
    return stream


def probe_json(streams=None, duration="10.0", format_name="mov,mp4,m4a,3gp,3g2,mj2"):
    """Return a canned ffprobe document with the given streams."""
    fmt = {"format_name": format_name}
    if duration is not None:
        fmt["duration"] = duration
    return {"streams": list(streams or [video_stream()]), "format": fmt}


def classify(document=None, *, filename="clip.mp4", byte_length=4096, **kwargs):
    """Classify a canned probe document with alpha limits."""
    return classify_probe(
        document if document is not None else probe_json(),
        filename=filename, byte_length=byte_length, **kwargs,
    )


def assert_rejected(testcase, code, call, *args, **kwargs):
    """Assert that ``call`` raises MediaRejected carrying ``code``."""
    with testcase.assertRaises(MediaRejected) as caught:
        call(*args, **kwargs)
    testcase.assertEqual(caught.exception.code, code)
    return caught.exception


class ProbeEligibilityTest(unittest.TestCase):
    """MEDIA-01: only the accepted input class reaches a registered asset."""

    def test_accepts_silent_and_aac_clips(self):
        silent = classify()
        self.assertEqual(silent.video_codec, "h264")
        self.assertEqual((silent.width, silent.height), (1920, 1080))
        self.assertFalse(silent.has_audio)
        self.assertEqual(
            (silent.time_base_num, silent.time_base_den), (1, 15360)
        )

        with_audio = classify(probe_json([video_stream(), audio_stream()]))
        self.assertTrue(with_audio.has_audio)
        self.assertEqual(with_audio.audio_codec, "aac")

    def test_rejects_non_mp4_name_and_container(self):
        assert_rejected(self, "UNSUPPORTED_MEDIA", classify, filename="clip.mkv")
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json(format_name="matroska,webm"),
        )

    def test_accepts_uppercase_mp4_suffix(self):
        self.assertEqual(classify(filename="CLIP.MP4").video_codec, "h264")

    def test_rejects_other_video_codecs_and_bit_depths(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(codec_name="hevc")]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(pix_fmt="yuv420p10le")]),
        )

    def test_rejects_extra_streams(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(), video_stream()]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(), audio_stream(), audio_stream()]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(), {"codec_type": "subtitle",
                                         "codec_name": "mov_text"}]),
        )

    def test_rejects_non_aac_audio(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(), audio_stream(codec_name="mp3")]),
        )

    def test_square_pixel_rule(self):
        for value in ("1:1", None):
            overrides = {} if value is None else {"sample_aspect_ratio": value}
            self.assertEqual(
                classify(probe_json([video_stream(**overrides)])).width, 1920
            )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(sample_aspect_ratio="4:3")]),
        )
        for value in ("0:1", "invalid"):
            assert_rejected(
                self, "UNSUPPORTED_MEDIA", classify,
                probe_json([video_stream(sample_aspect_ratio=value)]),
            )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(display_aspect_ratio="4:3")]),
        )

    def test_rejects_high_dynamic_range_signalling(self):
        for overrides in (
            {"color_transfer": "smpte2084"},
            {"color_transfer": "arib-std-b67"},
            {"color_primaries": "bt2020"},
            {"color_space": "bt2020nc"},
        ):
            assert_rejected(
                self, "UNSUPPORTED_MEDIA", classify,
                probe_json([video_stream(**overrides)]),
            )

    def test_accepts_standard_dynamic_range_tags(self):
        standard = video_stream(
            color_transfer="bt709", color_primaries="bt709", color_space="bt709"
        )
        self.assertEqual(classify(probe_json([standard])).height, 1080)

    def test_rejects_unknown_explicit_color_tags(self):
        for key in ("color_transfer", "color_primaries", "color_space"):
            with self.subTest(key=key):
                assert_rejected(
                    self, "UNSUPPORTED_MEDIA", classify,
                    probe_json([video_stream(**{key: "unknown"})]),
                )

    def test_rejects_rotation(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(side_data_list=[{"rotation": 90}])]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(tags={"rotate": "180"})]),
        )
        zero = video_stream(side_data_list=[{"rotation": 0}], tags={"rotate": "0"})
        self.assertEqual(classify(probe_json([zero])).width, 1920)
        for value in ("90.0", "invalid"):
            assert_rejected(
                self, "UNSUPPORTED_MEDIA", classify,
                probe_json([video_stream(tags={"rotate": value})]),
            )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(side_data_list=[{
                "side_data_type": "Display Matrix", "rotation": 0,
                "displaymatrix": "horizontally flipped",
            }])]),
        )

    def test_dimension_bounds(self):
        self.assertEqual(
            classify(probe_json([video_stream(width=3840, height=2160)])).width, 3840
        )
        assert_rejected(
            self, "LIMIT_EXCEEDED", classify,
            probe_json([video_stream(width=3841, height=2160)]),
        )
        assert_rejected(
            self, "LIMIT_EXCEEDED", classify,
            probe_json([video_stream(width=3840, height=2161)]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(width=0)]),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(width=1)]),
        )

    def test_probe_asset_preserves_the_streamed_source_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"source bytes for digest")
            tools = FfmpegTools("ffmpeg", "ffprobe", "version", "build")
            with patch("src.skisense.media.probe.run_ffprobe",
                       return_value=probe_json()):
                result = probe_asset(source, tools)
            self.assertEqual(
                result.source_sha256,
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )

    def test_streamed_source_copy_is_exact_and_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "source.mp4"
            payload = b"abcd"
            length, digest = copy_source_stream(
                io.BytesIO(payload), target,
                replace(ALPHA_LIMITS, max_source_bytes=len(payload)),
            )
            self.assertEqual((length, digest), (4, hashlib.sha256(payload).hexdigest()))
            self.assertEqual(target.read_bytes(), payload)

            excess = Path(directory) / "excess.mp4"
            assert_rejected(
                self, "LIMIT_EXCEEDED", copy_source_stream,
                io.BytesIO(b"abcde"), excess,
                replace(ALPHA_LIMITS, max_source_bytes=4),
            )
            self.assertFalse(excess.exists())

            empty = Path(directory) / "empty.mp4"
            assert_rejected(
                self, "UNSUPPORTED_MEDIA", copy_source_stream,
                io.BytesIO(), empty, ALPHA_LIMITS,
            )
            self.assertFalse(empty.exists())


class ProbeDurationAndLimitsTest(unittest.TestCase):
    """MEDIA-02: the probed duration and every exact limit boundary."""

    def test_duration_takes_the_maximum_of_format_and_streams(self):
        from_format = classify(probe_json(duration="12.5"))
        self.assertEqual(from_format.duration_us, 12_500_000)

        longer_stream = classify(
            probe_json([video_stream(duration_ts=15360 * 20)], duration="5.0")
        )
        self.assertEqual(longer_stream.duration_us, 20_000_000)

        longer_audio = classify(
            probe_json(
                [video_stream(duration_ts=15360 * 4),
                 audio_stream(duration_ts=44100 * 9)],
                duration="4.0",
            )
        )
        self.assertEqual(longer_audio.duration_us, 9_000_000)

    def test_duration_is_a_ceiling_computed_with_exact_rationals(self):
        # 1/15360 s is 65.10...us and must round up, never down.
        tiny = classify(probe_json([video_stream(duration_ts=1)], duration=None))
        self.assertEqual(tiny.duration_us, 66)

    def test_missing_or_nonpositive_duration_is_unsupported(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(duration_ts=None)], duration=None),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(duration_ts=0)], duration="0"),
        )
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(duration_ts=1)], duration="N/A"),
        )

    def test_stream_decimal_duration_does_not_replace_missing_ticks(self):
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", classify,
            probe_json([video_stream(duration_ts=None, duration="10.0")]),
        )

    def test_duration_bound_at_three_hundred_seconds(self):
        # 4_608_000 ticks of 1/15360 s is exactly 300 seconds.
        exact = classify(
            probe_json([video_stream(duration_ts=4_608_000)], duration="300.000000")
        )
        self.assertEqual(exact.duration_us, 300_000_000)

        assert_rejected(
            self, "LIMIT_EXCEEDED", classify,
            probe_json([video_stream(duration_ts=4_608_000)], duration="300.000001"),
        )

    def test_source_size_bound(self):
        self.assertEqual(classify(byte_length=512 * MIB).width, 1920)
        assert_rejected(
            self, "LIMIT_EXCEEDED", classify, byte_length=512 * MIB + 1
        )
        assert_rejected(self, "UNSUPPORTED_MEDIA", classify, byte_length=0)

    def test_pixel_budget_boundary(self):
        check_pixel_budget(2, 100_000, 100_000, ALPHA_LIMITS)
        assert_rejected(
            self, "LIMIT_EXCEEDED", check_pixel_budget,
            3, 100_000, 100_000, ALPHA_LIMITS,
        )


class DecodePolicyTest(unittest.TestCase):
    """MEDIA-03: canonical sizing and the presentation timeline."""

    def test_policy_version_is_one(self):
        self.assertEqual(DECODE_POLICY_VERSION, "1")

    def test_canonical_size_downscales_without_upscaling(self):
        uhd = canonical_size(3840, 2160)
        self.assertEqual((uhd.width, uhd.height), (1920, 1080))
        self.assertEqual((uhd.scale_x, uhd.scale_y),
                         (Fraction(1, 2), Fraction(1, 2)))

        for width, height in ((1920, 1080), (1280, 720), (640, 480)):
            same = canonical_size(width, height)
            self.assertEqual((same.width, same.height), (width, height))
            self.assertEqual(same.scale_x, Fraction(1))

    def test_canonical_size_floors_to_even_values(self):
        odd = canonical_size(1921, 1081)
        self.assertEqual((odd.width, odd.height), (1918, 1080))
        self.assertEqual(odd.scale_x, Fraction(1918, 1921))
        self.assertEqual(odd.scale_y, Fraction(1080, 1081))

        self.assertEqual(canonical_size(3, 3).width, 2)

        with self.assertRaises(ValueError):
            canonical_size(1, 1)

    def test_relative_timestamps_floor_from_the_first_frame(self):
        stamps = relative_timestamps_us([0, 512, 1024], Fraction(1, 15360))
        self.assertEqual(stamps, [0, 33333, 66666])

        offset = relative_timestamps_us([900, 1412], Fraction(1, 15360))
        self.assertEqual(offset, [0, 33333])

    def test_timeline_accepts_an_exact_sixtieth_of_a_second(self):
        stamps = validate_timeline(
            [0, 1, 2], Fraction(1, 60), 50_000, ALPHA_LIMITS
        )
        self.assertEqual(stamps, [0, 16666, 33333])

    def test_timeline_rejects_intervals_faster_than_sixty_per_second(self):
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_timeline,
            [0, 1, 2], Fraction(1, 120), 50_000, ALPHA_LIMITS,
        )

    def test_timeline_rejects_repeated_and_decreasing_timestamps(self):
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_timeline,
            [0, 512, 512], Fraction(1, 15360), 1_000_000, ALPHA_LIMITS,
        )
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_timeline,
            [0, 1024, 512], Fraction(1, 15360), 1_000_000, ALPHA_LIMITS,
        )

    def test_timeline_rejects_a_last_frame_beyond_the_probed_duration(self):
        validate_timeline([0, 512], Fraction(1, 15360), 33_333, ALPHA_LIMITS)
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_timeline,
            [0, 512], Fraction(1, 15360), 33_332, ALPHA_LIMITS,
        )

    def test_timeline_rejects_an_empty_or_oversized_frame_count(self):
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_timeline,
            [], Fraction(1, 15360), 1_000, ALPHA_LIMITS,
        )
        too_many = list(range(0, 9001 * 256, 256))
        assert_rejected(
            self, "LIMIT_EXCEEDED", validate_timeline,
            too_many, Fraction(1, 15360), 10**12, ALPHA_LIMITS,
        )

    def test_frame_inspection_stops_at_the_first_frame_over_the_limit(self):
        output = "".join(f"{index}\n" for index in range(ALPHA_LIMITS.max_frames + 1))

        class FakeProcess:
            def __init__(self):
                self.stdout = io.StringIO(output)
                self.killed = False

            def poll(self):
                return None if not self.killed else -9

            def kill(self):
                self.killed = True

            def wait(self):
                return -9 if self.killed else 0

        process = FakeProcess()
        legacy_json = json.dumps({
            "frames": [{"best_effort_timestamp": i}
                       for i in range(ALPHA_LIMITS.max_frames + 1)]
        })
        with patch("src.skisense.media.decode.subprocess.Popen",
                   return_value=process), patch(
                       "src.skisense.media.decode.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0, legacy_json, ""),
                   ):
            assert_rejected(
                self, "LIMIT_EXCEEDED", source_frame_pts,
                Path("unused.mp4"), FfmpegTools("ffmpeg", "ffprobe", "v", "b"),
            )
        self.assertTrue(process.killed)

    def test_preparation_stops_inspection_at_frame_and_pixel_limits(self):
        class BoundedLines:
            def __iter__(self):
                yield "0\n"
                yield "512\n"
                yield "1024\n"
                raise AssertionError("ffprobe read beyond the rejected frame")

            def close(self):
                pass

        class FakeProcess:
            stdout = BoundedLines()

            def __init__(self):
                self.killed = False

            def poll(self):
                return None if not self.killed else -9

            def kill(self):
                self.killed = True

            def wait(self):
                return -9 if self.killed else 0

        for limits in (
            replace(ALPHA_LIMITS, max_frames=2),
            replace(ALPHA_LIMITS, max_total_pixels=2 * 1920 * 1080),
        ):
            with self.subTest(limits=limits):
                process = FakeProcess()
                with tempfile.TemporaryDirectory() as directory, patch(
                    "src.skisense.media.decode.subprocess.Popen", return_value=process,
                ):
                    assert_rejected(
                        self, "LIMIT_EXCEEDED", decode_preparation,
                        Path("unused.mp4"), classify(),
                        FfmpegTools("ffmpeg", "ffprobe", "v", "b"),
                        Path(directory) / "prep", limits,
                    )
                self.assertTrue(process.killed)


class FrameMapTest(unittest.TestCase):
    """MEDIA-04: the frame map matches FrameMapRow and is validated."""

    def setUp(self):
        self.directory = Path(
            tempfile.mkdtemp(prefix="skisense-frame-map-")
        )
        self.addCleanup(self._cleanup)
        self.rows = [self._write_frame(index) for index in range(3)]

    def _cleanup(self):
        for path in sorted(self.directory.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        self.directory.rmdir()

    def _write_frame(self, index, *, width=64, height=48):
        relpath = jpeg_relpath(index)
        target = self.directory / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((height, width, 3), 20 + index * 10, dtype=np.uint8)
        ok, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.assertTrue(ok)
        target.write_bytes(payload.tobytes())
        return FrameMapRow(
            frame_index=index,
            source_pts=index * 512,
            time_base_num=1,
            time_base_den=15360,
            timestamp_us=index * 33333,
            canonical_width=width,
            canonical_height=height,
            jpeg_relpath=relpath,
            jpeg_sha256=hashlib.sha256(payload.tobytes()).hexdigest(),
            jpeg_byte_length=len(payload.tobytes()),
        )

    def test_round_trip_matches_the_openapi_field_set(self):
        path = self.directory / FRAME_MAP_FILENAME
        digest = write_frame_map(self.rows, path)
        self.assertEqual(
            digest, hashlib.sha256(path.read_bytes()).hexdigest()
        )

        first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(
            sorted(first),
            sorted([
                "frame_index", "source_pts", "time_base_num", "time_base_den",
                "timestamp_us", "canonical_width", "canonical_height",
                "jpeg_relpath", "jpeg_sha256", "jpeg_byte_length",
            ]),
        )
        self.assertEqual(read_frame_map(path), self.rows)

    def test_read_rejects_invalid_utf8(self):
        path = self.directory / FRAME_MAP_FILENAME
        path.write_bytes(b"\xff")
        assert_rejected(self, "CORRUPT_MEDIA", read_frame_map, path)

    def test_validation_accepts_a_consistent_map(self):
        validate_frame_map(self.rows, self.directory, expected_size=(64, 48))

    def test_validation_rejects_a_discontinuous_index(self):
        broken = list(self.rows)
        broken[2] = FrameMapRow(**{**broken[2].__dict__, "frame_index": 5})
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            broken, self.directory, expected_size=(64, 48),
        )

    def test_validation_rejects_a_non_zero_first_index(self):
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            self.rows[1:], self.directory, expected_size=(64, 48),
        )

    def test_validation_rejects_a_wrong_hash_or_length(self):
        wrong_hash = list(self.rows)
        wrong_hash[1] = FrameMapRow(
            **{**wrong_hash[1].__dict__, "jpeg_sha256": "0" * 64}
        )
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            wrong_hash, self.directory, expected_size=(64, 48),
        )

        wrong_length = list(self.rows)
        wrong_length[1] = FrameMapRow(
            **{**wrong_length[1].__dict__, "jpeg_byte_length": 7}
        )
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            wrong_length, self.directory, expected_size=(64, 48),
        )

    def test_validation_rejects_unexpected_dimensions_or_missing_files(self):
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            self.rows, self.directory, expected_size=(100, 48),
        )

        (self.directory / self.rows[0].jpeg_relpath).unlink()
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            self.rows, self.directory, expected_size=(64, 48),
        )

    def test_validation_rejects_non_generated_frame_path(self):
        alternate = self.directory / "frames" / "alternate.jpg"
        alternate.write_bytes((self.directory / self.rows[0].jpeg_relpath).read_bytes())
        row = FrameMapRow(**{**self.rows[0].__dict__, "jpeg_relpath": "frames/alternate.jpg"})
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            [row], self.directory, expected_count=1,
        )

    def test_validation_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory(dir=self.directory.parent) as outside:
            external = Path(outside) / "frame.jpg"
            external.write_bytes((self.directory / self.rows[0].jpeg_relpath).read_bytes())
            relpath = f"../{Path(outside).name}/frame.jpg"
            row = FrameMapRow(**{**self.rows[0].__dict__, "jpeg_relpath": relpath})
            assert_rejected(
                self, "CORRUPT_MEDIA", validate_frame_map,
                [row], self.directory, expected_count=1,
            )

    def test_validation_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory(dir=self.directory.parent) as outside:
            external = Path(outside) / "frame.jpg"
            internal = self.directory / self.rows[0].jpeg_relpath
            external.write_bytes(internal.read_bytes())
            internal.unlink()
            internal.symlink_to(external)
            try:
                assert_rejected(
                    self, "CORRUPT_MEDIA", validate_frame_map,
                    self.rows, self.directory, expected_count=3,
                )
            finally:
                internal.unlink()

    def test_validation_rejects_invalid_schema_values(self):
        invalid = {
            "frame_index": True,
            "source_pts": 1.5,
            "time_base_num": 0,
            "time_base_den": False,
            "timestamp_us": -1,
            "canonical_width": 1,
            "canonical_height": 0,
            "jpeg_relpath": "",
            "jpeg_sha256": "A" * 64,
            "jpeg_byte_length": 0,
        }
        for field, value in invalid.items():
            with self.subTest(field=field):
                row = FrameMapRow(**{**self.rows[0].__dict__, field: value})
                assert_rejected(
                    self, "CORRUPT_MEDIA", validate_frame_map,
                    [row], self.directory, expected_count=1,
                )

    def test_validation_requires_zero_first_timestamp(self):
        row = FrameMapRow(**{**self.rows[0].__dict__, "timestamp_us": 1})
        assert_rejected(
            self, "CORRUPT_MEDIA", validate_frame_map,
            [row], self.directory, expected_count=1,
        )

    def test_read_rejects_malformed_json_rows(self):
        path = self.directory / FRAME_MAP_FILENAME
        for payload in ('', '[]', 'null', '{"frame_index":', '{"frame_index": 0}'):
            with self.subTest(payload=payload):
                path.write_text(payload + "\n", encoding="utf-8")
                assert_rejected(self, "CORRUPT_MEDIA", read_frame_map, path)


class _SlowStderr:
    """stderr stand-in whose last ``readline`` returns EOF a little late."""

    def __init__(self, killed, session_ref):
        self._killed = killed
        self._session_ref = session_ref
        self.closed = False
        self.reader_alive_at_close = None

    def readline(self):
        if self.closed:
            raise ValueError("readline of closed file")
        self._killed.wait(5)
        time.sleep(0.2)             # still inside readline after kill()
        if self.closed:
            raise ValueError("readline of closed file")
        return b""

    def close(self):
        self.reader_alive_at_close = self._session_ref[0]._reader.is_alive()
        self.closed = True


class _KillableProcess:
    def __init__(self, stderr, killed):
        self.stdout = io.BytesIO()
        self.stderr = stderr
        self._killed = killed

    def poll(self):
        return None if not self._killed.is_set() else -9

    def kill(self):
        self._killed.set()

    def wait(self):
        return -9


class DecodeAbortTest(unittest.TestCase):
    """Abort joins the stderr drain thread before closing stderr (#55)."""

    def test_abort_closes_stderr_only_after_the_drain_thread_exits(self):
        killed = threading.Event()
        ref = []
        stderr = _SlowStderr(killed, ref)
        session = object.__new__(_DecodeSession)
        ref.append(session)
        session._stderr_chunks = []
        session._process = _KillableProcess(stderr, killed)
        errors = []
        session._reader = threading.Thread(
            target=lambda: errors.extend(_capture(session._drain)), daemon=True)
        session._reader.start()

        session.abort()

        self.assertTrue(killed.is_set())
        self.assertTrue(session._process.stdout.closed)
        self.assertTrue(stderr.closed)
        self.assertIs(stderr.reader_alive_at_close, False)
        self.assertEqual(errors, [])


def _capture(func):
    """Run ``func`` and return the exceptions it raised (thread helper)."""
    try:
        func()
    except Exception as exc:  # noqa: BLE001 - recorded for the assertion
        return [exc]
    return []


class FfmpegFixtureTest(unittest.TestCase):
    """MEDIA-01 to MEDIA-04 against real FFmpeg output on numbered clips.

    FFmpeg and ffprobe are required on PATH (CI installs them, #47); a host
    without them fails here with a setup message instead of skipping.
    """

    @classmethod
    def setUpClass(cls):
        if not generator.ffmpeg_available():
            raise AssertionError(
                "ffmpeg and ffprobe must be on PATH to run the Web media fixture "
                "tests; see tests/fixtures/web_media/README.md"
            )
        cls._temporary = tempfile.TemporaryDirectory(prefix="skisense-web-media-")
        cls.directory = Path(cls._temporary.name)
        cls.tools = resolve_tools()
        cls.fixtures = generator.build_all(cls.directory / "fixtures")

    @classmethod
    def tearDownClass(cls):
        cls._temporary.cleanup()

    def prepare(self, name):
        """Probe and decode one fixture into its own output directory."""
        source = self.fixtures[name]
        probe = probe_asset(source, self.tools)
        out_dir = Path(tempfile.mkdtemp(prefix=f"prep-{name}-", dir=self.directory))
        return probe, decode_preparation(source, probe, self.tools, out_dir), out_dir

    def test_tools_report_their_version_and_build(self):
        self.assertIn("ffmpeg", Path(self.tools.ffmpeg).name.lower())
        self.assertTrue(self.tools.version)
        self.assertTrue(self.tools.build_config)

    def test_constant_rate_clip_decodes_to_identifiable_frames(self):
        probe, prepared, out_dir = self.prepare("cfr30")
        self.assertEqual(prepared.policy_version, "1")
        self.assertEqual(prepared.frame_count, 6)
        self.assertEqual(
            (prepared.canonical_width, prepared.canonical_height),
            (probe.width, probe.height),
        )
        self.assertEqual(
            [row.frame_index for row in prepared.rows], list(range(6))
        )
        stamps = [row.timestamp_us for row in prepared.rows]
        self.assertEqual(stamps[0], 0)
        self.assertEqual(stamps, sorted(set(stamps)))

        validate_frame_map(
            prepared.rows, out_dir,
            expected_size=(prepared.canonical_width, prepared.canonical_height),
        )
        for row in prepared.rows:
            image = cv2.imread(str(out_dir / row.jpeg_relpath))
            self.assertEqual(
                image.shape[:2],
                (prepared.canonical_height, prepared.canonical_width),
            )
            self.assertEqual(generator.index_from_marker(image), row.frame_index)

    def test_sixty_frames_per_second_is_accepted(self):
        _probe, prepared, _dir = self.prepare("cfr60")
        self.assertEqual(prepared.frame_count, 6)
        intervals = [b.source_pts - a.source_pts
                     for a, b in zip(prepared.rows, prepared.rows[1:])]
        self.assertTrue(all(Fraction(tick * prepared.rows[0].time_base_num,
                                     prepared.rows[0].time_base_den) == Fraction(1, 60)
                            for tick in intervals))

    def test_long_gop_last_frame_survives_presentation_decode(self):
        import subprocess

        probe, prepared, out_dir = self.prepare("long_gop")
        observed = subprocess.run(
            [self.tools.ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_frames", "-show_entries", "frame=key_frame",
             "-of", "json", str(self.fixtures["long_gop"])],
            check=True, capture_output=True, text=True,
        )
        key_flags = [frame["key_frame"] for frame in
                     json.loads(observed.stdout)["frames"]]
        self.assertEqual(key_flags, [1] + [0] * 12)
        self.assertEqual(prepared.frame_count, 13)
        self.assertEqual(len(prepared.rows), 13)
        self.assertEqual(generator.index_from_marker(
            cv2.imread(str(out_dir / prepared.rows[-1].jpeg_relpath))), 12)
        self.assertLess(prepared.rows[-1].timestamp_us, probe.duration_us)

    def test_longer_audio_duration_controls_probe_duration(self):
        probe, prepared, _dir = self.prepare("long_audio")
        self.assertTrue(probe.has_audio)
        self.assertGreaterEqual(probe.duration_us, 1_000_000)
        self.assertEqual(prepared.duration_us, probe.duration_us)
        self.assertLess(prepared.rows[-1].timestamp_us, 300_000)

    def test_preparation_hashes_match_source_jpegs_and_frame_map(self):
        source = self.fixtures["long_gop"]
        probe, prepared, out_dir = self.prepare("long_gop")
        self.assertEqual(probe.source_sha256, hashlib.sha256(source.read_bytes()).hexdigest())
        frame_map = out_dir / prepared.frame_map_relpath
        self.assertEqual(prepared.frame_map_sha256,
                         hashlib.sha256(frame_map.read_bytes()).hexdigest())
        self.assertEqual(read_frame_map(frame_map), list(prepared.rows))
        for row in prepared.rows:
            jpeg = (out_dir / row.jpeg_relpath).read_bytes()
            self.assertEqual(row.jpeg_sha256, hashlib.sha256(jpeg).hexdigest())
            self.assertEqual(row.jpeg_byte_length, len(jpeg))
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(generator.index_from_marker(image), row.frame_index)

    def test_four_k_is_scaled_to_the_canonical_size(self):
        probe, prepared, out_dir = self.prepare("uhd")
        self.assertEqual((probe.width, probe.height), (3840, 2160))
        self.assertEqual(
            (prepared.canonical_width, prepared.canonical_height), (1920, 1080)
        )
        self.assertEqual(prepared.scale_x, Fraction(1, 2))
        first = cv2.imread(str(out_dir / prepared.rows[0].jpeg_relpath))
        self.assertEqual(first.shape[:2], (1080, 1920))

    def test_variable_frame_rate_keeps_increasing_timestamps(self):
        _probe, prepared, _dir = self.prepare("vfr")
        stamps = [row.timestamp_us for row in prepared.rows]
        self.assertEqual(stamps, sorted(set(stamps)))
        intervals = {b - a for a, b in zip(stamps, stamps[1:])}
        self.assertGreater(len(intervals), 1, "fixture should be variable rate")

    def test_audio_variants(self):
        probe = probe_asset(self.fixtures["aac_audio"], self.tools)
        self.assertTrue(probe.has_audio)
        assert_rejected(
            self, "UNSUPPORTED_MEDIA", probe_asset,
            self.fixtures["mp3_audio"], self.tools,
        )

    def test_rejected_fixture_classes(self):
        for name, code in (
            ("rotated", "UNSUPPORTED_MEDIA"),
            ("wide_gamut", "UNSUPPORTED_MEDIA"),
            ("two_video", "UNSUPPORTED_MEDIA"),
            ("two_audio", "UNSUPPORTED_MEDIA"),
            ("matroska", "UNSUPPORTED_MEDIA"),
            ("truncated", "CORRUPT_MEDIA"),
        ):
            with self.subTest(fixture=name):
                assert_rejected(
                    self, code, probe_asset, self.fixtures[name], self.tools
                )

    def test_decode_rejects_bad_timelines(self):
        for name in ("too_fast", "duplicate_pts"):
            with self.subTest(fixture=name):
                source = self.fixtures[name]
                probe = probe_asset(source, self.tools)
                out_dir = self.directory / f"bad-{name}"
                out_dir.mkdir(parents=True, exist_ok=True)
                assert_rejected(
                    self, "CORRUPT_MEDIA", decode_preparation,
                    source, probe, self.tools, out_dir,
                )

    def test_decode_rejects_missing_or_partial_showinfo_timestamps(self):
        source = self.fixtures["cfr30"]
        probe = probe_asset(source, self.tools)
        original_finish = _DecodeSession.finish

        for count in (0, 1):
            with self.subTest(showinfo_count=count):
                out_dir = self.directory / f"bad-showinfo-{count}"

                def shortened_showinfo(session):
                    return original_finish(session)[:count]

                with patch.object(_DecodeSession, "finish", autospec=True,
                                  side_effect=shortened_showinfo):
                    assert_rejected(
                        self, "CORRUPT_MEDIA", decode_preparation,
                        source, probe, self.tools, out_dir,
                    )
                self.assertFalse(list(out_dir.rglob("*.jpg")))
                self.assertFalse((out_dir / FRAME_MAP_FILENAME).exists())

    def test_partial_jpeg_write_is_removed_after_io_failure(self):
        source = self.fixtures["cfr30"]
        probe = probe_asset(source, self.tools)
        out_dir = self.directory / "bad-partial-jpeg"
        original_write = Path.write_bytes

        def partial_write(path, payload):
            if path.suffix == ".jpg":
                original_write(path, payload[:10])
                raise OSError("simulated write failure")
            return original_write(path, payload)

        with patch.object(Path, "write_bytes", autospec=True,
                          side_effect=partial_write):
            with self.assertRaises(OSError):
                decode_preparation(source, probe, self.tools, out_dir)
        self.assertFalse(list(out_dir.rglob("*.jpg")))

    def test_preparation_never_overwrites_a_nonempty_directory(self):
        source = self.fixtures["cfr30"]
        probe = probe_asset(source, self.tools)
        out_dir = self.directory / "occupied-preparation"
        out_dir.mkdir()
        marker = out_dir / "keep.txt"
        marker.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            decode_preparation(source, probe, self.tools, out_dir)
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")
        self.assertEqual([p.name for p in out_dir.iterdir()], ["keep.txt"])


if __name__ == "__main__":
    unittest.main()
