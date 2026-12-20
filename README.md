# SkiAlyze

**See the skier. Inspect the pose. Keep the footage in view.**

SkiAlyze turns a skiing video or still image into an annotated view of the skier's posture. It detects people, estimates body landmarks, and displays joint-angle feedback alongside the image. Video runs can follow one skier, reframe portrait footage, and trace the skis across turns.

Previously **SkiSense**. Renamed to distinguish this project from similarly named projects.

| Posture and tracking | Portrait review |
| :---: | :---: |
| ![Annotated skiing video with tracked posture](images/skier.gif) | ![Annotated skiing video in a second scene](images/skier2.gif) |

> [!IMPORTANT]
> Joint angles and turn/edge indicators are estimates for reviewing the footage, not validated measures of skiing skill or competition grades. Estimated 3D joints are not motion-capture measurements; values from different pose backends are not directly comparable.

## What it does

- **Finds and follows a skier.** YOLOv8x detects people; Deep SORT supplies track IDs for the selected target. A missing target is not silently replaced with another person.
- **Shows the pose.** Choose YOLO26-Pose (default, 2D), YOLO11-Pose (2D), or SAM 3D Body (estimated 3D, CUDA and gated weights required).
- **Frames the action.** The default video is a 720 × 1280 portrait view with stabilized framing in normal mode and compact posture and turn/edge columns. Dynamic zoom keeps the selected skier in view.
- **Traces the skis.** Optional per-ski trails and panoramas show tracked image positions across a run; they are visual aids, not physical measurements.
- **Compares models.** `compare.py` renders selected frames from multiple pose backends side by side, without treating their angle estimates as interchangeable.

The current application is a **local Python CLI**. A browser-based review workspace is [specified for a future release](docs/spec/web/product.md); it is not available yet.

## Get started

Install [Python](https://www.python.org/downloads/) and [PyTorch for your device](https://pytorch.org/get-started/locally/), then install this project's dependencies. For example, on a CUDA machine:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Put a video in `input/` and run:

```bash
python run.py video.mp4
```

`video.mp4` is the filename inside `input/`. With no filename, SkiAlyze uses `input/video.mp4`. Video output defaults to the portrait layout; use `--video-format source` to retain the source dimensions with the same compact posture and turn/edge columns. The first run may download the public YOLO pose weights into `models/`; normal mode also expects the YOLOv8x person detector weight at `models/yolov8x.pt`.

| Goal | Command |
| --- | --- |
| Analyze a still image in `input/` | `python run.py skier.jpg --image` |
| Keep the original video dimensions | `python run.py video.mp4 --video-format source` |
| Keep the skier smaller in portrait output | `python run.py video.mp4 --zoom-ratio 0.2` |
| Draw ski trails | `python run.py video.mp4 --ski-trajectory --no-box` |
| Also create an H.264 portrait copy for sharing | `python run.py video.mp4 --sns-export` |
| Use fast full-frame pose inference | `python run.py video.mp4 --fast` |
| Compare pose backends on the same frames | `python compare.py video.mp4 --frames 30,90` |

Use `python run.py --help` and `python compare.py --help` for all options. The default `longest` target mode follows the track matched in the most frames, subject to a minimum skier size. `--target-mode largest` follows a visible target and may switch after a short loss. `--fast` skips per-frame detection and tracking, although `longest` still performs a target pre-scan. See the [video-processing contract](docs/spec/video-processing.md) for the exact mode differences.

### Choose a pose backend

```bash
python run.py video.mp4 --pose-backend yolo26  # default; CPU, MPS, CUDA
python run.py video.mp4 --pose-backend yolo11  # earlier 2D results
python run.py video.mp4 --pose-backend sam3d   # estimated 3D; CUDA only
```

SAM 3D Body needs [additional dependencies, a vendored source checkout, and gated weights](docs/sam3d_setup.md). To set a persistent default or adjust zoom, copy `.env.example` to `.env` and edit `SKIALYZE_` settings. The CLI backend flag overrides `.env`. Legacy `SKISENSE_` keys remain readable during the rename transition, but emit deprecation warnings. See the [backend guide](docs/pose_backends.md) and [configuration contract](docs/spec/cli-and-configuration.md).

## Output

Each analysis creates its own directory under `output/YYYYMMDD_HHMMSS/` (with a suffix if needed). Video output includes the annotated MP4 and a copy of the source; it does not select or write a highest-scoring still. A still-image run writes an annotated JPEG and a source copy. `--ski-trajectory` adds trail data and panoramas; `compare.py` writes an HTML overview, images, and `results.json` under `output/comparison_YYYYMMDD_HHMMSS/`.

Portrait output is 720 × 1280. The standard `mp4v` export has **no audio**. With `--sns-export`, FFmpeg and ffprobe must be installed on `PATH`; the run retains the standard annotated MP4 and adds `video_pose_sns.mp4` (or `video_pose_fast_sns.mp4` with `--fast`) in H.264 with `yuv420p`. The sharing copy carries the source's first audio stream as AAC when present and stays silent otherwise. This option requires portrait video. Playback and upload compatibility still depend on the device and platform. The [SNS export contract](docs/spec/sns-export.md), [output contract](docs/spec/output-and-failure-semantics.md), and [rendering guide](docs/spec/mobile-video-and-centering.md) describe validation, failure behavior, and framing limits.

## Under the hood

`run.py` and `compare.py` are the entry points. The engine lives in `src/skialyze/`: detection and orchestration in `main.py`, still images in `image_processor.py`, pose engines in `backends/`, and angle feedback in `pose_analyzer.py`. The [engineering specification](docs/spec/README.md) records the contracts, test coverage, and remaining validation gaps.
