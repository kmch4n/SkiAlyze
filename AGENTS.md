# AGENTS.md

Guidance for AI coding agents (Codex, Claude Code, and others) working in
this repository. `.claude/CLAUDE.md` imports this file, so keep shared
instructions here.

## Overview

SkiAlyze is a computer-vision tool that detects and evaluates skiing
posture from video or still images. The current scope is posture
visualization and quantitative feedback, not full automatic judging.

The runtime stack is YOLOv8x for person detection, Deep SORT for
tracking, and a selectable pose backend. The backend is chosen via
`run.py --pose-backend` (per run) or `SKIALYZE_POSE_BACKEND` (persistent
default; an unknown value is a `ConfigurationError` unless `--pose-backend` is given):

- **YOLO26-Pose** (`yolo26`, default): 2D COCO-17, CPU/MPS/CUDA.
- **SAM 3D Body** (`sam3d`): 3D MHR-21, CUDA required.
- **YOLO11-Pose** (`yolo11`): 2D COCO-17, kept to reproduce earlier output.

See `docs/pose_backends.md` and `docs/pose_comparison.md`.

## Language

- Respond to the repository owner in Japanese unless the request specifies otherwise.
- Write code, identifiers, comments, docstrings, commit messages, PR titles and PR bodies in English.
- All files under `docs/spec/` must be **English-only**. Do not introduce translated `*_ja.md` specification duplicates.
- `README.md` is the only current user introduction and is English-only. New user-facing guidance is English. Existing `docs/pose_backends_ja.md`, `docs/pose_comparison_research_ja.md`, and `docs/project_details_ja.md` are retained as historical or translated material, not the normative engineering contract.
- Keep existing translated material linked to the canonical English specifications where relevant; do not maintain conflicting copied rules.

## Working Mode

- Treat discussion, review, diagnosis, and design consultation as
  read-only unless the user explicitly asks for implementation.
- Agents may stage, commit, and push verified, task-related changes to the
  current branch at their discretion without separate permission. Leave
  unrelated working-tree changes out of those commits.
- Prefer surgical edits. Do not rewrite large files unless the structure
  is genuinely being improved.

## Session Continuity

- The repository was renamed from SkiSense to SkiAlyze. The existing local
  checkout may still be named `SkiSense`; its directory name is not the
  product or package name.
- Codex chats and Claude Code sessions are associated with local working
  directories. Keeping this checkout path preserves discovery of earlier
  sessions. Plan any local directory move separately; do not copy or edit
  raw session files in the repository.
- Use this file, `docs/spec/README.md`, and Git history for shared durable
  project context. Session transcripts are local history, not engineering
  specifications.

## Specification-First Development — Mandatory

`docs/spec/README.md` is the canonical map; `docs/spec/change-protocol.md` is the **accepted, binding workflow**. Read these files and the subject-specific specs **before modifying behavior**. The specification suite documents the implementation baseline at `main@f95d68c`; this anchor identifies the initial audit, not a promise that every future commit will keep identical behavior.

**Required order: read current source/specs → update the English specs to define intended change → define acceptance tests → change code → verify → update traceability → PR review.** Do not edit Python runtime code first and backfill the specification afterward. The specification change is the first logical stage of work, even when both ship in one PR.

- State current implementation (**observed as-is**) separately from agreed target behavior (**accepted to-be**) and actual evidence (**verified**). A known bug must not be relabelled as intended behavior to justify the existing code.
- For any feature, bug fix or compatibility-affecting refactor, update the affected `docs/spec/` contracts **first**. Include mode matrix, inputs/outputs, coordinate frames/units, selection behavior, errors, missing data, performance, compatibility and model constraints as appropriate.
- Define regression/acceptance tests **before** implementing the new behavior. Record which checks require CPU/mock, MPS/CUDA, gated checkpoints or real ski footage; do not claim unperformed runs.
- Update `docs/spec/verification-matrix.md` and all affected README/help/settings documentation in the **same PR**. Identify unimplemented acceptance criteria and track them explicitly.
- Changes to score thresholds, scoring semantics, backend defaults, coordinate frames, units or comparison `results.json` require versioning/compatibility analysis; never claim cross-backend score comparability without validation.
- Use `.github/pull_request_template.md`. A behavior-changing PR without a preceding spec change and a verification plan is **not ready for merge**.
- For documentation-only corrections, inspect the relevant source and update observed claims directly; do not fabricate a model test or new behavior.
- Preserve concise, purpose-driven commits matching repository history (e.g. `[📝] Document ...`); avoid one commit per file. PR titles/descriptions and all canonical specs must be English.

For Web work, start with `docs/spec/web/product.md` and the linked Web contracts. Preserve the observed CLI baseline and distinguish accepted direction from proposed requirements. Follow the ski-specific UI guidance in `docs/spec/web/review-workspace.md`; verify frame identity, missing data, and local security before claiming readiness. Do not add frontend skills or dependencies without reviewing provenance and licensing.

## Code Style

- Use 4 spaces for indentation. Do not use tabs.
- Keep type hints when adding new Python code.
- Follow the existing style: small helpers, direct orchestration, and
  English docstrings.
- No linter/formatter runs in CI, but follow Black + Ruff + mypy
  conventions.

## Commands

```bash
# Run with default video (input/video.mp4)
python run.py

# Run with a specific video in input/
python run.py my_ski_video.mp4

# Run with a still image
python run.py skier.jpg --image

# --high is deprecated and has no effect; it only logs a warning (Issue #4)
python run.py --high

# Fast mode: skip per-frame YOLOv8 + Deep SORT and run the backend on the
# full frame. Under sam3d it is a single-person whole-image mode with no
# person detector; the bbox comes from the keypoints (Issue #16).
python run.py --fast

# Main-target selection for zoom (default: longest)
python run.py --target-mode largest

# Zoom amount for one run (overrides the .env zoom settings)
python run.py --video-format portrait --zoom-ratio 0.2 --zoom-max-scale 8

# Two-pass extras: smoothed chest-centred framing (the default for portrait
# video; --no-stabilize turns it off) and per-ski trails
# (docs/spec/zoom-and-rendering.md §9, docs/spec/ski-trajectory.md)
python run.py --ski-trajectory --video-format portrait --no-box
python run.py --video-format portrait --no-stabilize   # one-pass portrait

# Switch pose engine for a single run (overrides SKIALYZE_POSE_BACKEND)
python run.py --pose-backend sam3d
python run.py --pose-backend yolo11 skier.jpg --image

# Compare pose models on identical frames and detection boxes
python compare.py video.mp4 --frames 30,90
python compare.py skier.jpg --models sam3d,yolo11,yolo26,rtmw3d

# Unit tests (unittest, no extra framework; CI: .github/workflows/unit-tests.yml)
python -m unittest discover -s tests -v

# CI static checks (.github/workflows/static-checks.yml, stdlib only)
python -m compileall -q run.py compare.py src tests
python -m unittest discover -s tests -p 'test_docs_links.py' -v
python -m unittest discover -s tests -p 'test_traceability.py' -v

# Install dependencies (PyTorch must be installed first, separately)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # CUDA
pip install -r requirements.txt

# Install SAM 3D Body dependencies (see docs/sam3d_setup.md)
# detectron2 / MoGe are intentionally skipped; the backend uses
# YOLOv8x for detection and the default FOV.
pip install -r requirements-sam3d.txt
```

The optional RTMW3D comparison column also needs `rtmlib` and ONNX
Runtime; see `docs/pose_comparison.md`.

## Repo Map

- Entry CLIs: `run.py` (analysis), `compare.py` (model comparison)
- Package exports: `src/skialyze/__init__.py`
- Video pipeline: `src/skialyze/main.py`
- Single-image pipeline: `src/skialyze/image_processor.py`
- Pose scoring: `src/skialyze/pose_analyzer.py`
- Joint topologies: `src/skialyze/pose_topology.py`
- Pose backends: `src/skialyze/backends/`
- Model comparison: `src/skialyze/pose_comparison.py`,
  `src/skialyze/compare_rtmw3d.py`
- Zoom / centering: `src/skialyze/zoom_tracker.py`
- Two-pass runs (stabilized framing, the portrait default; `--ski-trajectory`): `src/skialyze/two_pass.py`,
  `stabilized_framing.py`, `camera_motion.py`, `trajectory_smoothing.py`,
  `ski_tracking.py`, `ski_lines.py`
- Environment config: `src/skialyze/config.py`, `.env.example`
- Tests: `tests/`
- Input / output / weights: `input/`, `output/`, `models/` (git-ignored)
- Specification: `docs/spec/` (canonical English contract suite)
- CI and PR template: `.github/`
- Private notes: `notes/` (git-ignored; do not link from tracked docs)
- Vendored SAM 3D Body: `external/sam-3d-body/` (git-ignored)

## Architecture

### Processing Pipeline

Normal video processing follows three main stages (see
`docs/spec/video-processing.md` for mode-specific behavior):

1. **Detection & Tracking**: YOLOv8x detects persons per frame. Deep SORT
   runs in a separate pre-scan for `longest`, or per frame for active
   `largest` (sticky tracked target). Target selection never depends on
   zoom, and a missing target is never replaced by another person
   (`docs/spec/video-processing.md` §3.1). Fast mode uses full-frame
   backend inference, with only the `longest` pre-scan.
2. **Pose Estimation**: Each detected person's bbox is forwarded to the
   selected backend. SAM 3D Body returns MHR keypoints (3D +
   2D-projected) plus the full body mesh; YOLO26/YOLO11-Pose return 2D
   COCO-17 keypoints. `analyze_ski_pose()` reads the backend's
   `PoseTopology` and evaluates knee/hip/ankle in 3D when `is_3d` is
   set, otherwise in image space; shoulder tilt is always 2D.
3. **Rendering**: When enabled, `VideoRenderer` (`video_render.py`)
   applies zoom: the area-based scale is capped so the whole selected box
   fits with a 5% margin, never below 1x and without padding (#23). The
   selected landmarks/bbox are drawn in output coordinates and the info
   panel is overlaid, with zoom on or off.

Zoomed and portrait video map image pixels, bbox and landmarks through one
`FrameTransform` from `VideoRenderer.next_transform()`. If overlays drift,
inspect that transform first. Still images and direct `process_*_frame`
callers with a `ZoomTracker` still use `transform_point_to_zoom()`.
SAM 3D Body's 2D keypoints are normalised to the padded ROI before being
attached to landmarks so existing draw helpers keep working unchanged.

### Module Responsibilities

- **config.py**: Loads settings from `.env` with `python-dotenv`. All
  env vars are prefixed with `SKIALYZE_`. `PROJECT_ROOT` is resolved
  from the file location, so paths do not depend on the working
  directory. `AVAILABLE_POSE_BACKENDS` is the single source of truth for
  backend names.
- **pose_topology.py**: Defines `MHR_BODY` (SAM 3D Body) and `COCO_17`
  (YOLO26/YOLO11-Pose). `MHR_BODY` covers body + feet + wrists with
  `has_foot=True` and `is_3d=True`; `COCO_17` is 2D with
  `has_foot=False`.
- **pose_analyzer.py**: Pure computation module.
  `analyze_ski_pose(..., topology=...)` reads joint indices and `is_3d`
  from the given `PoseTopology`. For a 3D topology it uses camera-space
  coords via `get_landmark_point_3d` for knee/hip/ankle angles; for a 2D
  topology it falls back to image-plane coords.
- **backends/**: Pose backend abstraction. `get_backend(backend=...)`
  resolves the engine in the order explicit argument (`run.py
  --pose-backend`) → `SKIALYZE_POSE_BACKEND` → `yolo26`; valid names
  live in `AVAILABLE_BACKENDS`. `yolo11_backend.py` wraps Ultralytics
  YOLO-Pose for both `yolo26` and `yolo11` (different checkpoints);
  `sam3d_backend.py` wraps Meta's `SAM3DBodyEstimator`. All normalise
  outputs into the shared `PoseBackend` contract, expose `display_name`,
  and implement `estimate_full_frame` for `--fast`.
- **pose_comparison.py**: Runs several backends on the same frames and
  detection boxes and writes a side-by-side comparison.
  **compare_rtmw3d.py** is a comparison-only RTMW3D adapter; its 3D
  frame is not validated, so it returns no score.
- **_logging.py**: Central `SuppressStderr` context manager and
  Ultralytics log-level overrides. Imported eagerly by `main.py` and
  every backend so native library noise is suppressed uniformly when
  `SKIALYZE_DEBUG=false`.
- **video_render.py**: `VideoRenderer` computes one source-to-output
  transform per frame for zoomed, portrait and centered video, with a
  29-frame hold and a reset on the 30th missing frame.
- **portrait_panel.py**: The portrait video's two information columns
  (joint angles, shoulder tilt and angulation left; turn count, edge
  angle, inclination and edge trace right; no score),
  drawn with Pillow on the columns' pixels only. Their inner edges set
  `video_render.PORTRAIT_SAFE_LEFT` / `PORTRAIT_SAFE_RIGHT` (196 / 524),
  the horizontal bounds of the portrait framing
  (`docs/spec/zoom-and-rendering.md` §11).
- **lean_history.py**: `LeanHistory`, the per-run turn count, turn side
  and 3 s edge trace of portrait video (`docs/spec/edge-angle.md` §5).
- **zoom_tracker.py**: Legacy area-only zoom tracker. `process_video` no
  longer uses it (#23); it remains for compatibility. The legacy
  scale/smoothing/padding arguments are accepted but unused.
- **main.py**: Video orchestration: device resolution, model
  initialization, frame loop, video I/O. It is orchestration-heavy;
  read it before changing pipeline behavior.
- **image_processor.py**: Single-image analysis flow; reuses helpers
  from `main.py`.

### Device Handling

Device resolution happens in `resolve_device()` with priority
MPS > CUDA > CPU when set to `auto`.

- YOLO models run FP16 only on CUDA, requested as `quantize=16` (never the
  deprecated `half`; `docs/spec/cli-and-configuration.md` §5.1).
- **SAM 3D Body requires CUDA**. The backend raises at construction if
  given `mps` or `cpu`, and the message points at another backend.
- YOLO26/YOLO11-Pose run on CPU / MPS / CUDA.
- Deep SORT GPU acceleration is CUDA-only.

### Configuration

See `.env.example` for the full surface. Parsing follows
`docs/spec/cli-and-configuration.md` §3.1: blank values are unset,
booleans accept true/1/yes/on and false/0/no/off, option values are
case-insensitive, and invalid values use the default and are collected
in `config.CONFIG_WARNINGS`, which each run logs at start. Important
settings:

- `SKIALYZE_DEBUG`: enables verbose logging and disables stderr
  suppression
- `SKIALYZE_SHOW_GUI`: enables the OpenCV preview window
- `SKIALYZE_DEVICE`: auto/mps/cuda/cpu (effectively cuda for SAM 3D Body)
- `SKIALYZE_POSE_BACKEND`: `yolo26` (default), `sam3d`, or `yolo11`.
  Overridden per run by `run.py --pose-backend`.
- `SKIALYZE_YOLO26_POSE_MODEL` / `SKIALYZE_YOLO_POSE_MODEL`: checkpoint
  filenames for YOLO26 / YOLO11-Pose, cached under `models/`
- `SKIALYZE_SAM3D_HF_REPO`: `facebook/sam-3d-body-dinov3` (default) or
  `facebook/sam-3d-body-vith` (smaller, faster)
- `SKIALYZE_SAM3D_USE_HAND_REFINE`: enable the hand decoder pass;
  default `false` since SkiAlyze does not score hands
- `SKIALYZE_YOLO_CONFIDENCE`: YOLOv8x person-detection threshold
  (default `0.3`). `SKIALYZE_YOLO_POSE_CONFIDENCE` (default `0.25`) is
  the separate person/instance threshold passed to YOLO-Pose as
  `conf=`; neither filters individual joints.
- `SKIALYZE_POSE_VISIBILITY_THRESHOLD`: minimum keypoint confidence for
  upper-body joints (default `0.5`). SAM 3D Body does not expose
  per-joint confidence and fills `1.0`, so this is inert under `sam3d`.
- `SKIALYZE_POSE_VISIBILITY_THRESHOLD_LEGS`: looser threshold for hip /
  knee / ankle (default `0.3`). Same `sam3d` caveat.
- `SKIALYZE_ROI_PADDING`: ROI bbox expansion ratio before pose
  estimation (default `0.3`).
- `SKIALYZE_TARGET_COAST_FRAMES`: frames a lost (coasting) Deep SORT
  track stays usable before sticky `largest` switches to a visible person
  (default `5`, `0` means matched frames only); also limits predicted
  frames in the `longest` plan.
- `SKIALYZE_LONGEST_MIN_HEIGHT_RATIO`: minimum median bbox height of a
  `longest` candidate as a fraction of the frame height (default `0.05`,
  `0` disables); tracks below it are excluded from the pre-scan choice.
- `SKIALYZE_ZOOM_TARGET_AREA_RATIO` / `SKIALYZE_ZOOM_MAX_SCALE` drive the
  dynamic zoom. `SKIALYZE_ZOOM_SCALE`, `SKIALYZE_ZOOM_SMOOTHING`, and
  `SKIALYZE_ZOOM_PADDING` are accepted for compatibility but unused.

### Model Weights

- YOLOv8x person-detection weights are expected at `models/yolov8x.pt`.
- Ultralytics downloads YOLO-Pose weights on first run and caches them
  under `models/`.
- SAM 3D Body weights are gated on HuggingFace:
  1. Visit https://huggingface.co/facebook/sam-3d-body-dinov3 and click
     **Request Access**.
  2. Once approved, generate a read token and run `hf auth login`.
  3. The backend downloads the checkpoint through `huggingface_hub` on
     first construction; later runs reuse the local cache.
- The vendored Meta repository lives at `external/sam-3d-body/` (clone
  with `git clone https://github.com/facebookresearch/sam-3d-body.git
  external/sam-3d-body`). The backend adds it to `sys.path` at
  construction time.

### Output

Video mode writes to `output/YYYYMMDD_HHMMSS/` (a `_2`, `_3`, ... suffix is
added when the directory exists, so runs never share one):

- `video_pose.mp4` (`video_pose_fast.mp4` with `--fast`): annotated video
- `best_shot.jpg`: highest-scoring frame (only saved when a score is positive)
- `video<ext>`: copy of the input video with its lower-cased source extension
  (`video.mp4` for an `.mp4` source)
- With `--ski-trajectory`: `ski_trajectory.json` and
  `ski_panorama_segNN.jpg` (`docs/spec/ski-trajectory.md` §6)

Image mode writes `image_pose.jpg` and `image<ext>` (for example `image.png`)
to the same layout. `compare.py` writes to
`output/comparison_YYYYMMDD_HHMMSS/` with the same collision suffix.

## Known Issues and Evidence

The current as-is behavior and pending validation are described in
`docs/spec/video-processing.md`, `docs/spec/pose-scoring.md`,
`docs/spec/output-and-failure-semantics.md`, and
`docs/spec/verification-matrix.md`.

- `--high` is deprecated and has no effect; it only logs a warning ([#4](https://github.com/kmch4n/SkiAlyze/issues/4), `docs/spec/cli-and-configuration.md` §1.1).
- `--fast --pose-backend sam3d` is a deliberately constrained single-person whole-image mode: no person detector, a keypoint-derived bbox, and a logged warning that multi-person scenes are unsupported ([#16](https://github.com/kmch4n/SkiAlyze/issues/16), `docs/spec/video-processing.md` §5.1).
- Full scoring and behavioral integration tests remain insufficient, even though former tracking Issue [#18](https://github.com/kmch4n/SkiAlyze/issues/18) was closed with PR #20. Verify coverage, not issue state.

No source inspection, static CI job or mocked unit test proves skiing-form accuracy, SAM3D Windows/CUDA installation compatibility or real-video performance.

## Validation Expectations

- Run `python -m unittest discover -s tests -v` after changing backend
  selection, comparison, config, or docs. CI runs the stdlib static
  checks and the full suite on CPU on Ubuntu and on Windows from a
  non-ASCII checkout path (`.github/workflows/unit-tests.yml`, mocked
  models, no weights; #76). Tests must not need weights, a GPU or
  network access; put orchestration fakes in `tests/fakes.py`
  (`PipelineHarness`). `ffmpeg` and `ffprobe` must be on `PATH`: the Web
  media fixture tests in `tests/test_web_media.py` fail without them
  instead of skipping, and CI installs them (#47).
- If you change pipeline behavior, run the smallest validation that
  matches the change. Check for import/runtime errors, config/path
  regressions, output file generation, and overlay placement.
- If full video inference is too heavy to run, say so explicitly and
  limit claims to what you actually checked.
- Follow the test lifecycle in `docs/spec/change-protocol.md` §6. Every
  test module docstring has a `Contracts: <ID>, ...` line naming rows of
  `docs/spec/verification-matrix.md`. Update tests together with the
  contracts they protect. Delete tests for removed behavior and mark the
  row `**Retired**` instead of deleting it. Skips must link an Issue.
  Tests write only to temporary directories.
