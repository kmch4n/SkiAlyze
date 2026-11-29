# Alpha design preflight: 2026-11-29

**Evidence status:** Environment and local media metadata inspected; no Web implementation, browser playback, frame-JPEG generation, inference or GPU workload was run. This supports the [accepted input boundary](../alpha-implementation-contract.md#supported-input-and-resource-policy-web-alpha-02) but does not mark it Verified.

## Reference workstation and tools

- Windows 10 Pro 10.0.19045; approximately 64 GiB RAM; NVIDIA GeForce RTX 4060 with 8,188 MiB VRAM, driver 610.88.
- Existing project virtual environment: Python 3.11.9, PyTorch 2.6.0+cu124 with CUDA available, OpenCV 5.1.0. The new Web environment and dependency lock do not yet exist.
- Installed `ffmpeg`/`ffprobe`: FFmpeg 8.0 `essentials_build-www.gyan.dev`; build configuration includes `--enable-gpl`, `--enable-version3`, and `--enable-libx264`. The alpha uses an external installation and does not redistribute these binaries. The resolved command-path hashes at inspection were `ffmpeg`: `22a4e8d4a386be171bfE46bbf6e1877175deb5b39d0d52f9519251244d00a65e`, `ffprobe`: `e1551f7277cfc191e8067ad4473e22858dd49ddb9facc242eb497bfbb2e90b18` (SHA-256; command shims at the installed path, not the underlying executable). Record the actual resolved executable hashes in setup and run evidence.
- Free space on the workspace drive at inspection: about 56.6 GB. This is a snapshot, not a minimum capacity guarantee.

## Private sample metadata

Six existing, git-ignored local input clips were probed without viewing frames or committing media. All six reported MP4, H.264 8-bit `yuv420p`, AAC, start PTS zero, no rotation, and no duplicate or decreasing per-frame presentation timestamp. `ffprobe -show_frames` frame counts matched reported `nb_frames`. Clip identifiers below are anonymized for this record; videos remain outside Git.

| Class | Dimensions | Approximate duration | Frames | PTS interval observation |
| --- | ---: | ---: | ---: | --- |
| 4K short | 3840×2160 | 22 s | 660 | CFR ~29.97 fps |
| 720p short | 1280×720 | 14.5 s | 435 | CFR 30 fps |
| 1080p long | 1920×1080 | 262.8 s | 7,882 | CFR 30 fps |
| 1080p fast | 1920×1080 | 21 s | 1,260 | CFR ~59.94 fps |
| 720p variable | 1280×720 | 18.7 s | 563 | VFR: 549 intervals of 20 ticks, 10 of 21 and 3 of 10 at 1/600 s time base |
| 1080p medium | 1920×1080 | 180 s | 5,399 | CFR 30 fps |

The chosen 512 MiB, 300-second, 9,000-frame, 3840×2160, 60-fps and 20-billion source pixel-frame bounds include these observed classes. Acceptance still requires full decode, exact JPEG/map agreement, supported browser playback, target behavior, resource measurement and actual ski footage review. If any fails, correct the implementation or revise the accepted contract in a reviewed spec change before claiming the alpha works.

## Sources for technical constraints

- [FFmpeg command and sync documentation](https://ffmpeg.org/ffmpeg.html) explains frame synchronization options; no implicit duplication or dropping is allowed in the alpha decode policy.
- [FFprobe documentation](https://ffmpeg.org/ffprobe.html) defines stream/frame inspection used in preflight.
- [FFmpeg legal page](https://ffmpeg.org/legal.html) informs the separate binary distribution review.
- [PyTorch multiprocessing notes](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html) inform the spawned CUDA worker design.
- [SQLite WAL](https://www.sqlite.org/wal.html) informs the local-only workspace policy.
