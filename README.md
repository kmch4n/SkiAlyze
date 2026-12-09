# SkiSense

**English** | [日本語](README_ja.md)

A computer-vision tool that estimates a skier's posture from video and
quantitatively evaluates their form via joint angles.

![SkiSense preview](images/skier.gif)
![SkiSense preview](images/skier2.gif)

## Overview

SkiSense detects a skier in a clip, estimates their pose, and scores key
joint angles (knee, hip, ankle, shoulder tilt) against ideal ranges drawn
from competitive *kihon* (technical) skiing. It is a visualization and
quantitative-feedback tool, not an automatic judge. The annotated video,
the best-scoring frame, and per-joint readouts are written to disk.

## Features

- **Person detection** — YOLOv8x
- **Pose estimation** — YOLO26-Pose (default), YOLO11-Pose, or SAM 3D Body,
  switchable per run via
  `--pose-backend`. See [Pose backends](#pose-backends)
- **Joint-angle evaluation** — knee / hip in 2D with YOLO, or knee / hip /
  ankle in 3D with SAM 3D Body; shoulder tilt in 2D
- **Edge-angle indicator** — `L Edge` / `R Edge` in the information panel
  (`Edge angle`, with a shin glyph per leg that leans the way the shin leans
  on screen, in portrait video): the tilt of each lower leg from the image
  vertical, a rough stand-in for each ski's edge angle. It is not scored,
  assumes a level camera, and reads high when the camera looks down from
  above. Portrait video also shows the whole-body inclination, the
  angulation, a turn count with the turn's screen side and a 3-second edge
  trace ([edge-angle spec](docs/spec/edge-angle.md))
- **Overall score** — 0–100 over the angles that can be measured. It is
  heuristic feedback with unvalidated thresholds, not an objective
  competition, judging or certification score
  ([#19](https://github.com/kmch4n/SkiSense/issues/19),
  [pose-scoring spec](docs/spec/pose-scoring.md))
- **Multi-person tracking** — Deep SORT keeps a stable ID across frames;
  only the selected skier is drawn and scored, and another person's pose
  never fills a frame where that skier is missing
- **Auto zoom** — follows the selected skier and keeps their whole box in
  view with a 5% margin, never zooming out below 1x
- **Portrait and strict-center video** — optional 720×1280 output and selected-person centering with black padding at source edges
- **Best-shot extraction** — saves the highest-scoring frame
- **Ski trajectory (optional)** — `--ski-trajectory` draws one smooth trail
  per ski, kept on the snow while the camera pans, and writes
  `ski_trajectory.json` plus one panorama per camera shot
  ([spec](docs/spec/ski-trajectory.md)). A visualisation of tracked image
  positions, not a measurement
- **Stabilized framing** — smooths the crop and keeps the chest centred,
  zooming in instead of padding. On by default for portrait video
  (`--no-stabilize` turns it off); `--stabilize` turns it on for source-size
  video

## Quick start

Install PyTorch for your device first (CUDA example below; CPU and MPS
installation instructions are on the PyTorch site):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# Only needed for the SAM 3D Body backend:
pip install -r requirements-sam3d.txt
# Also clone Meta's sam-3d-body source and authenticate gated weights;
# see docs/sam3d_setup.md for the complete process.
```

Run:

```bash
python run.py video.mp4                     # process a video (input/video.mp4 by default)
python run.py --fast video.mp4              # full-frame pose; longest still pre-scans with YOLO/Deep SORT
                                            # (under sam3d: single-person clips only)
python run.py --pose-backend sam3d video.mp4    # optional 3D pose engine (CUDA required)
python run.py --pose-backend yolo11 video.mp4   # earlier 2D pose engine
python run.py video.mp4 --video-format portrait --center-person  # 9:16 video, selected person centered
python run.py video.mp4 --video-format portrait --zoom-ratio 0.2   # skier smaller in the frame
python run.py video.mp4 --ski-trajectory --video-format portrait --no-box
python run.py skier.jpg --image             # process a single image
```

Output is written to `output/YYYYMMDD_HHMMSS/` (`video_pose.mp4`,
`best_shot.jpg`, and a copy of the input that keeps its extension, e.g.
`video.mov`); a `_2`, `_3`, ... suffix is added if the directory already exists. `run.py` exits with 0 on
success, 1 on a failure (invalid input, output error or unexpected
error), 2 on invalid arguments, and 130 when interrupted with `q` or
Ctrl+C; see [docs/spec/output-and-failure-semantics.md](docs/spec/output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes).

`--video-format portrait` writes `video_pose_portrait.mp4` (or
`video_pose_fast_portrait.mp4` with `--fast`) at 720×1280. `--center-person`
keeps the midpoint of the selected **visible** person box at the output
center while that box exists; missing detections cannot be recovered by
framing. Portrait uses 75% of the requested zoom magnification, with a minimum
scale of 1 before fitting the person, to leave
more space around the skier. Portrait video shows the readings in two frosted
columns, posture (joint angles, shoulder tilt, angulation) on the left and
lean (turn count, edge angle, inclination, edge trace) on the right, without
the score, kept inside Instagram Reels' side margins; the skier stays centered between them and
target-following portrait output never adds black padding; see
[the column contract](docs/spec/zoom-and-rendering.md#11-portrait-information-columns-pnl-01). Both options are video-only. The generated `mp4v` MP4 has no audio;
phone playback and social-platform compatibility are not guaranteed. See
the [rendering contract](docs/spec/mobile-video-and-centering.md).

Video-only display options:

| Option | Effect |
| --- | --- |
| `--zoom-ratio R` | Share of the output area the skier fills, 0.05–0.95 (default `SKISENSE_ZOOM_TARGET_AREA_RATIO`, 0.35) |
| `--zoom-max-scale S` | Maximum zoom, 1–20 (default `SKISENSE_ZOOM_MAX_SCALE`, 5) |
| `--stabilize` / `--no-stabilize` | Two-pass smoothed framing, chest centred, no padding; on by default for portrait video (not with `--fast` or `--center-person`) |
| `--no-box` / `--no-skeleton` / `--no-info-panel` | Hide the target box, skeleton or information panel |
| `--ski-trajectory` | Two-pass per-ski trails, `ski_trajectory.json`, `ski_panorama_segNN.jpg`; not with `--fast` |
| `--no-ski-trails` / `--no-ski-lines` / `--no-ski-panorama` | Switch parts of `--ski-trajectory` off |

Stabilized framing and `--ski-trajectory` decode the video twice (analysis,
then rendering), so portrait runs take longer than source-size runs. `--ski-trajectory` also downloads and runs the `yolo26x-seg.pt`
segmentation model on each frame with a matched target.

To compare pose models on the same skier frames, see
[Pose model comparison](docs/pose_comparison.md). For example:

```bash
python compare.py video.mp4 --frames 30,90
```

The comparison writes an `index.html` overview, side-by-side images and
`results.json` under `output/comparison_YYYYMMDD_HHMMSS/`. It does not
change the active processing backend.

> `sam3d` uses gated Hugging Face weights: request access to
> `facebook/sam-3d-body-dinov3` and run `hf auth login` before its first
> run. The default `yolo26` downloads public weights and supports CPU.

## Pose backends

Three pose engines are available for regular runs. The default `yolo26`
uses 2D COCO-17 landmarks and needs no gated model access. `yolo11` remains
available for earlier 2D results; `sam3d` adds 3D body and foot landmarks.

Per run, on the command line:

```bash
python run.py --pose-backend yolo26    # 2D engine (default)
python run.py --pose-backend yolo11    # earlier 2D engine
python run.py --pose-backend sam3d     # 3D engine (CUDA required)
```

Or as a persistent default in `.env`:

```bash
SKISENSE_POSE_BACKEND=yolo26   # change to yolo11 or sam3d when needed
```

The CLI flag wins over `.env`. The active engine is printed on the
`- Pose:` line of the startup banner. `.env` option values are
case-insensitive; an unknown one (for example `sam3`) keeps the default
and is reported as a `Warning:` line when the run starts. For
`SKISENSE_POSE_BACKEND` it is also an error (exit code 1) unless
`--pose-backend` is given; the CLI flag itself rejects unknown names.

- **SAM 3D Body** — estimated camera-space 3D MHR joints + body mesh, including ankle angles. CUDA and gated weights are required; viewpoint and occlusion errors remain possible. Latency depends on the machine and model.
- **YOLO26-Pose** — default 2D COCO-17 engine; public weights and CPU support.
- **YOLO11-Pose** — 2D COCO-17 keypoints; fast and CPU-capable, but the
  ankle angle is `N/A` (no foot landmark).

YOLO26 also has no foot landmark, so its ankle angle is `N/A`.
Scores across the 2D and 3D engines are **not** comparable: their angles
are measured differently, and YOLO averages 5 items where `sam3d` averages
7. Full comparison, settings, and trade-offs:
[`docs/pose_backends.md`](docs/pose_backends.md).

## Architecture

The standard video mode follows three steps (the fast mode differs, and
`longest` target selection may first scan the whole video):

1. **Detection & tracking** — YOLOv8x detects persons; Deep SORT can assign
   persistent track IDs for target selection. `longest` (default) follows
   the track matched on the most frames among tracks tall enough to be the
   filmed skier; `largest` keeps the current track and switches to the
   largest visible person only after a short grace period.
2. **Pose estimation** — the selected backend returns keypoints (3D + 2D
   for SAM 3D Body, 2D for YOLO11/YOLO26); `pose_analyzer` evaluates joint
   angles. A frame where the selected skier has no pose of their own gets
   no score: another person's pose is never substituted
   ([video-processing spec §3.4](docs/spec/video-processing.md#34-target-to-pose-association)).
3. **Rendering** — when enabled, zoom applies an immediate bbox-based
   dynamic crop that keeps the whole selected person in view with a 5%
   margin, never zooming out below 1x (the smoothing configuration is not
   currently applied). While the target is missing, the last crop is held
   for up to 29 frames and then resets to the full frame. The image,
   selected bbox and skeleton share one source-to-output transform, then
   the information panel is overlaid. Zoom changes only the crop: the same
   person is selected and drawn with zoom on or off ([#15](https://github.com/kmch4n/SkiSense/issues/15)).

Key modules: `config.py`, `backends/`, `pose_topology.py`,
`pose_analyzer.py`, `target_selection.py`, `video_render.py`, `main.py`,
`image_processor.py`. The full ownership table is in the
[system overview](docs/spec/system-overview.md#5-component-ownership).

## Planned local Web interface

The next product direction is a local-first browser-based skiing review workspace with the existing Python inference engine. The [Windows alpha outsourcing handoff](docs/spec/web/alpha-outsourcing-handoff.md) fixes the first implementation scope and acceptance checks; the [broader Web product requirements](docs/spec/web/product.md) remain proposed beyond that slice. The Web interface is not implemented yet. The CLI instructions above remain the supported workflow.

## Engineering specifications and development process

The [canonical English specification suite](docs/spec/README.md) documents the system architecture, command/configuration surface, normal and fast video pipelines, still-image processing, backend data contracts, joint scoring, zoom/rendering, model comparison and output/error semantics. It includes a [code-to-evidence matrix](docs/spec/verification-matrix.md) that identifies known defects and unverified behavior.

**Specification-first changes are mandatory:** read the relevant contract, update the intended specification **before** editing runtime code, define acceptance tests, implement, and record verification in the same PR. The detailed, accepted protocol is [docs/spec/change-protocol.md](docs/spec/change-protocol.md); coding-agent guidance is in [AGENTS.md](AGENTS.md). The specs describe code-observed behavior, not a claim of scientific score validation or successful CUDA inference.

For optional SAM 3D Body source/weights, see the [setup guide](docs/sam3d_setup.md).

## More (日本語)

- Project background, design rationale, scoring logic, and lessons
  learned (Japanese): [README_ja.md](README_ja.md) /
  [`docs/project_details_ja.md`](docs/project_details_ja.md)

## License

MIT License. See [LICENSE](LICENSE).
