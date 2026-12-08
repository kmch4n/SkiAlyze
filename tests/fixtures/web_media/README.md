# Web alpha media fixtures

`generator.py` builds the synthetic MP4s that `tests/test_web_media.py` uses to
exercise the accepted media contract
([WEB-ALPHA-02](../../../docs/spec/web/alpha-implementation-contract.md#supported-input-and-resource-policy-web-alpha-02),
[WEB-ALPHA-03](../../../docs/spec/web/alpha-implementation-contract.md#frame-and-media-contract-web-alpha-03)).

**No media is committed.** Tests call `build_all()` with a `tempfile` directory,
so the clips exist only for the duration of a run, as
[change-protocol.md §6](../../../docs/spec/change-protocol.md#6-test-lifecycle)
rule 6 requires. The generator needs `ffmpeg` and `ffprobe` on `PATH`. Tests
that call it **fail** with a setup message when they are missing; they are not
skipped. The `unit-tests` CI job installs Ubuntu's packaged FFmpeg and runs them
on every pull request ([#47](https://github.com/kmch4n/SkiSense/issues/47)).

## Frame identity

Every frame carries its index twice: as a large drawn decimal for human
inspection, and as a flat 40 px corner square whose grey level is
`10 + index * 20`. `index_from_marker()` recovers the index from a decoded
frame, so a test can prove that the JPEG stored at `frame_index` really is that
source frame rather than a neighbour.

## Classes and the commands behind them

All encodes read `rawvideo bgr24` on stdin and write `libx264 -pix_fmt yuv420p`.

| Class | Intended outcome | Command shape |
| --- | --- | --- |
| `cfr30`, `cfr60` | accepted baseline | `ffmpeg -f rawvideo -pix_fmt bgr24 -s WxH -r {30,60} -i - -c:v libx264 -pix_fmt yuv420p out.mp4` |
| `uhd` | accepted; canonical size becomes 1920x1080 | same, `-s 3840x2160` |
| `vfr` | accepted; monotonic variable intervals | `ffmpeg -f concat -i list.txt -fps_mode vfr -c:v libx264 -pix_fmt yuv420p out.mp4` |
| `aac_audio` | accepted with audio | `ffmpeg -i in.mp4 -f lavfi -i anullsrc=r=44100:cl=stereo -shortest -c:v copy -c:a aac out.mp4` |
| `long_audio` | accepted; audio duration is longer than the 6-frame video and controls the probed duration | `ffmpeg -i in.mp4 -f lavfi -t 1 -i anullsrc=r=44100:cl=stereo -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac out.mp4` |
| `long_gop` | accepted; all 13 numbered frames form one GOP and the final frame must survive decode | rawvideo encode with `-g 30 -keyint_min 30 -sc_threshold 0` before `-c:v libx264` |
| `start_offset` | accepted; first video PTS is 5 s, `timestamp_us` still starts at 0 ([#61](https://github.com/kmch4n/SkiSense/issues/61)) | rawvideo encode with `-output_ts_offset 5` before `-c:v libx264` |
| `start_offset_audio` | accepted; video starts at 5 s and AAC about 23 ms earlier, so the file start differs from the video start | `ffmpeg -i in.mp4 -f lavfi -i anullsrc=r=44100:cl=stereo -shortest -c:v copy -c:a aac -output_ts_offset 5 out.mp4` |
| `non_ascii` | accepted; file `滑走.mp4` with a non-ASCII title probes on a cp932 Windows host ([#62](https://github.com/kmch4n/SkiSense/issues/62)) | `ffmpeg -i in.mp4 -c copy -metadata title=スキー滑走テスト 滑走.mp4` |
| `too_fast` | `CORRUPT_MEDIA`: interval shorter than 1/60 s | same as CFR with `-r 120` |
| `duplicate_pts` | `CORRUPT_MEDIA`: repeated presentation timestamps | concat list with a `duration 0` entry and `-fps_mode passthrough` |
| `rotated` | `UNSUPPORTED_MEDIA`: nonzero display matrix | `ffmpeg -display_rotation 90 -i in.mp4 -c copy out.mp4` |
| `wide_gamut` | `UNSUPPORTED_MEDIA`: not SDR | `-color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc` |
| `two_video` | `UNSUPPORTED_MEDIA`: extra video stream | `ffmpeg -i in.mp4 -i in.mp4 -map 0:v -map 1:v -c copy out.mp4` |
| `two_audio` | `UNSUPPORTED_MEDIA`: two AAC audio streams | `ffmpeg -i in.mp4 -f lavfi -i anullsrc=r=44100:cl=stereo -map 0:v:0 -map 1:a:0 -map 1:a:0 -shortest -c:v copy -c:a aac out.mp4` |
| `mp3_audio` | `UNSUPPORTED_MEDIA`: non-AAC audio | as `aac_audio` with `-c:a libmp3lame` |
| `truncated` | `CORRUPT_MEDIA` | byte-level truncation, no FFmpeg |
| `matroska` | `UNSUPPORTED_MEDIA`: not `.mp4` | `ffmpeg -i in.mp4 -c copy out.mkv` |

## Observed FFmpeg 8.0 limits

Measured on the reference host with
`ffmpeg version 8.0-essentials_build-www.gyan.dev`:

- `-metadata:s:v:0 rotate=90` does **not** produce rotation metadata; only
  `-display_rotation` on a remux writes a display matrix, so the rotated
  fixture uses the remux form.
- libx264 keeps the requested `colorspace` but drops `color_trc` and
  `color_primaries`, so the `wide_gamut` fixture only exercises the matrix
  branch of the SDR check. The transfer and primaries branches are covered by
  the canned-probe tests instead.
- A strictly **decreasing** presentation timestamp could not be synthesized:
  FFmpeg reorders or rejects such input. That rejection is covered by the
  timeline validator tests, and no file-level test claims it.

The real-media tests verify that CFR 60 source PTS intervals equal exactly
`1/60` second, the long-GOP file has one keyframe, and the final persisted
JPEG carries visible index 12. For the same preparation they independently
recompute the source, frame-map and JPEG SHA-256 digests, compare JPEG byte
lengths and read the frame map back. `decode_preparation()` also compares
`ffprobe -show_frames` against `showinfo` timestamps and counts. The fixture
does not establish a reversed-PTS *file* rejection, a 300-second real-file
duration boundary, or worst-case memory and disk budgets. One short synthetic
4K measurement is recorded in the [Task 1 evidence](../../../docs/spec/web/evidence/2026-12-02-task1-media.md).
