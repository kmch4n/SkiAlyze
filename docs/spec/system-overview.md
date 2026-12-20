# System overview and architecture

**Accepted later change:** [SNS-01/02](portrait-default-and-score-retirement.md) makes portrait video the default and retires the aggregate score and best-shot artifact. Source-size default, score-panel, and best-shot descriptions below are the observed baseline until implementation; angle and turn/edge feedback remain.

**Status:** Observed as-is at `main@f95d68c`. **Primary code:** `run.py`, `compare.py`, `src/skialyze/`.

**Future direction:** The owner has selected a local Web interface. See [Web product requirements](web/product.md) and [Web architecture](web/architecture-and-api.md) for the proposed target; the architecture below remains the observed CLI implementation.

## 1. Purpose and boundary

SkiAlyze is an offline Python computer-vision tool for reviewing a skier's posture in an image or video. It detects people, estimates a skeleton, computes selected joint-angle heuristics, renders overlays, and saves media artifacts. It is a **form-visualization and feedback tool**, not an autonomous ski-instruction system, certified biomechanical measurement device, or competition judge.

There is no public HTTP API, database, web service, cloud inference, training pipeline, persistent user-profile store, or automated cross-run aggregation in this repository. Source videos/images and model weights reside locally; model download/authentication and optional external sources require network access during setup.

## 2. Executable entry points

| Entry point | Responsibility | Output |
| --- | --- | --- |
| `python run.py [filename]` | Video orchestration; default `input/video.mp4` | Annotated MP4, input copy and conditional best shot |
| `python run.py [filename] --image` | Analyze one still image; default `input/image.jpg` | Annotated JPEG and input copy |
| `python compare.py filename` | Visually compare selected pose models on sampled frames | HTML index, JPEGs and structured `results.json` |
| `src.skialyze.process_video/process_image` | Importable Python call surfaces | Side-effecting file generation, no structured result |

Both `run.py` and `compare.py` import the package. **Accepted ([#28](https://github.com/kmch4n/SkiAlyze/issues/28)):** importing `src.skialyze` itself is lightweight. Its public names resolve lazily (§5), so dependency-light submodules such as `pose_topology` and `pose_analyzer` import without loading torch, OpenCV, Deep SORT or Ultralytics. `main.py`, `image_processor.py` and the backends still load those dependencies when they are imported. The repository is script-oriented and has no packaging/build manifest for distributing a wheel.

## 3. Runtime topology

```mermaid
flowchart TD
    A[Input video or image] --> B[Device and backend factory]
    B --> C{Processing mode}
    C -->|Normal video| D[YOLOv8x person detector]
    D --> E[Optional Deep SORT and longest-track pre-scan]
    E --> F[Per-detection padded ROI pose backend]
    C -->|Fast video| G[Backend full-frame pose inference]
    C -->|Still image| H[YOLOv8x largest person]
    H --> F
    F --> I[Topology-aware angle analyzer]
    G --> I
    I --> J[Target selection and pose association]
    J --> K[Optional VideoRenderer crop]
    K --> L[Bbox skeleton and score panel]
    L --> M[MP4 or JPEG artifacts]
    A --> N[compare.py sampling and largest target]
    N --> O[Pose models sequentially]
    O --> P[Per-model overlays HTML and results JSON]
```

The graph is conceptual, not a promise that all modes run each stage. Target selection does not depend on zoom ([#15](https://github.com/kmch4n/SkiAlyze/issues/15)). `longest` always runs a separate YOLO/Deep SORT pre-scan, and normal video with active `largest` runs Deep SORT on every frame. `--fast` bypasses per-frame YOLOv8x and Deep SORT, but **`--fast --target-mode longest` still performs the pre-scan**. See [video-processing.md §3.1](video-processing.md#31-target-selection-contract).

## 4. Mode matrix

| Aspect | Normal video | Fast video | Still image | Model comparison |
| --- | --- | --- | --- | --- |
| Separate YOLOv8x person detection | Every frame | Only the `longest` pre-scan | Once | Each sampled frame |
| Deep SORT | Pre-scan for `longest`; per-frame for active `largest` | Only the `longest` pre-scan | No | No |
| Pose inference | Per detected bbox via `estimate` | `estimate_full_frame` | Largest detected bbox via `estimate` | Shared bbox via `estimate` for each selected model |
| Subject choice | Pre-scan plan bbox or sticky tracked target, independent of zoom; no substitute when missing | Pre-scan plan bbox (no substitute when missing) or largest pose bbox; SAM3D estimates one person from the whole image ([video-processing §5.1](video-processing.md#51-full-frame-strategy-and-the-sam3d-single-person-whole-image-mode-vid-04)) | Largest detection | Largest YOLOv8x detection in each sample |
| Zoom / info panel | Optional / yes when analysis exists | Optional / yes when analysis exists | Identity coordinates / yes when analysis exists | Fixed display crop, no skiing score |
| Output | Video + optional best frame | Video + optional best frame | JPEG | HTML, JSON, JPEGs |

Regular processing backends are `yolo26` (default), `yolo11`, and `sam3d`; `rtmw3d` is **comparison-only**. Device and dependency constraints are in [pose-backends-and-data-contracts.md](pose-backends-and-data-contracts.md).

Video output defaults to a 720×1280 portrait canvas under [SNS-01](portrait-default-and-score-retirement.md); explicit `--video-format source` preserves decoded source dimensions. `--center-person` changes the rendered framing. Neither option changes detection, target choice, analysis or frame count; the geometry contract is [mobile-video-and-centering.md](mobile-video-and-centering.md). `--ski-trajectory` ([ski-trajectory.md](ski-trajectory.md)) and eligible portrait stabilization ([zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01)) make a normal-mode run two-pass ([video-processing.md §8](video-processing.md#8-two-pass-rendering-vid-09)): pass 1 analyses every frame, pass 2 renders. They do not change detection, target choice, analysis or frame count either.

## 5. Component ownership

| Path | Primary responsibility |
| --- | --- |
| `src/skialyze/config.py` | Repository-relative paths, `.env` parsing, setting defaults |
| `src/skialyze/errors.py` | Expected-failure classes and their CLI exit codes ([output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes)) |
| `src/skialyze/main.py` | Device selection, YOLOv8x detection, Deep SORT, video lifecycle, target selection and drawing |
| `src/skialyze/image_processor.py` | Still-image lifecycle; reuses detection/rendering from `main.py` |
| `src/skialyze/backends/base.py` | Abstract `PoseBackend.estimate` interface |
| `src/skialyze/backends/__init__.py` | Backend name validation and lazy concrete construction |
| `src/skialyze/backends/yolo11_backend.py` | YOLO11/YOLO26 ROI and full-frame pose, flip TTA |
| `src/skialyze/backends/sam3d_backend.py` | Gated CUDA SAM 3D Body inference and MHR conversion |
| `src/skialyze/pose_topology.py` | Joint index maps, render edges, 2D/3D semantics and flip pairs |
| `src/skialyze/pose_analyzer.py` | Angles, category grades, aggregate heuristic and landmark centers |
| `src/skialyze/target_selection.py` | Usable-track rule and the sticky `largest` selector, independent of zoom |
| `src/skialyze/video_render.py` | Per-frame source-to-output transform for zoomed, portrait and centered video: per-axis fit, missing-target hold and reset |
| `src/skialyze/zoom_tracker.py` | Legacy area-only zoom tracker kept for compatibility; not used by `process_video` since #23 |
| `src/skialyze/output_paths.py` | Unique run directories and source-copy naming ([output-and-failure-semantics.md §1.1](output-and-failure-semantics.md)) |
| `src/skialyze/image_io.py` | In-memory image encode/decode with Python file I/O, so non-ASCII paths work on Windows (OUT-04) |
| `src/skialyze/media/` | Web alpha media layer: input probe, presentation-order decode and frame map (MEDIA-01 to MEDIA-05); not used by `run.py` |
| `src/skialyze/preprocessing.py` | Optional ROI CLAHE |
| `src/skialyze/_logging.py` | Log/warning suppression and file-descriptor stderr redirection |
| `src/skialyze/pose_comparison.py` | Sample selection, model loop, comparison JPEG/HTML/JSON |
| `src/skialyze/compare_rtmw3d.py` | Optional RTMW3D projected 2D adapter; no score |
| `tests/` | Backend selection, comparison, package imports, still images, target selection and coasting tracks, scoring, run outcomes, writer contract, portrait/centered rendering, docs links and contract traceability; `tests/fakes.py` is the shared capture/backend/pipeline harness, not a test module |
| `.github/workflows/static-checks.yml` | PR/main Python compilation and Markdown relative-link checks |
| `.github/workflows/unit-tests.yml` | PR/main full `unittest` suite on CPU with mocked models and no weights, on Ubuntu and on Windows from a checkout path containing non-ASCII characters (TEST-03) |

`src/skialyze/__init__.py` exports `process_video`, `process_image`, `analyze_ski_pose` and `COLORS`, each resolved on first attribute access (PEP 562 `__getattr__`). Its `__version__` is `1.0.0` and is **not** a versioned scoring contract.

**Compatibility:** previously the package eagerly re-exported `main`, the function alias of `process_video`, which shadowed the `src.skialyze.main` submodule. The attribute `src.skialyze.main` now always means the **submodule**: accessing it on the package imports the submodule lazily, even when no public name was touched first, and `main` is not listed in `__all__`. The function alias remains available as `src.skialyze.main.main`, and `process_video` is unchanged. No repository code used the old package-level alias. `.claude/CLAUDE.md` imports the root [AGENTS.md](../../AGENTS.md).

## 6. Data and coordinate boundaries

1. Video/image frames are OpenCV BGR arrays; dimensions are `(height, width, channels)`.
2. Person detector and Deep SORT use original-frame pixel bboxes `(x, y, width, height)`; tracker output `(left, top, right, bottom)` is converted and clipped.
3. Pose backends emit a **padded ROI bbox**, original detection bbox, landmark objects with normalized ROI `x/y` and visibility, plus a `PoseTopology`. A SAM 3D Body landmark additionally carries inferred camera-frame `x3d/y3d/z3d`.
4. The analyzer calculates image-plane shoulder tilt for every backend, 2D knee/hip for COCO-17, and inferred 3D knee/hip/ankle for MHR.
5. Render helpers map ROI coordinates to original-frame coordinates and then to the possibly cropped frame: video uses the `VideoRenderer` frame transform, and still images use `transform_point_to_zoom` with an identity crop.
6. The comparison exporter serializes **absolute image pixels**, not the normalized ROI coordinates, and may include unaligned model-specific 3D arrays.

Do not interpret a topology name, landmark visibility, projected angle, camera-space angle, or heuristic score as interchangeable without an explicit conversion and validation protocol.

## 7. State and lifecycle

A normal or fast video run creates one selected backend, and optionally YOLOv8x/Deep SORT and a `VideoRenderer` (zoom enabled, portrait or `--center-person`; none for zoom-off source output). State is held in memory until completion or interruption. `VideoRenderer` maintains the last valid target for a limited number of frames. `latest_pose_analysis` is replaced on each frame (including `None` when no valid pose); the best-shot candidate retains the highest observed score and a copied rendered frame. No state survives across runs except generated files and cached weights.

`compare.py` loads one comparison backend at a time across the selected frames, records failure per model/frame, then closes it in a `finally`. Since [#24](https://github.com/kmch4n/SkiAlyze/issues/24), video and image runs also release the capture, writer, backend and GUI windows in a `finally` on every path, including the `longest` pre-scan's own capture and progress bar; see [output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes).

## 8. Confidence, compatibility and non-goals

The codebase contains explicit limitations and unverified claims, collected in the [verification matrix](verification-matrix.md). Notably, `--high` is deprecated and has no effect ([#4](https://github.com/kmch4n/SkiAlyze/issues/4)); fast SAM3D is a single-person whole-image mode without a person detector, labelled in the log and unsupported for multi-person scenes ([#16](https://github.com/kmch4n/SkiAlyze/issues/16), [video-processing.md §5.1](video-processing.md#51-full-frame-strategy-and-the-sam3d-single-person-whole-image-mode-vid-04)); and scoring thresholds are unvalidated ([#19](https://github.com/kmch4n/SkiAlyze/issues/19)). Invalid `.env` values fall back to defaults with a logged warning; an invalid `SKIALYZE_POSE_BACKEND` is additionally an error (`ConfigurationError`, exit 1) when it would be used, i.e. no `--pose-backend` is given ([#26](https://github.com/kmch4n/SkiAlyze/issues/26), [cli-and-configuration §3.1](cli-and-configuration.md#31-value-parsing-and-diagnostics-cfg-01)). Since [#17](https://github.com/kmch4n/SkiAlyze/issues/17) the writer is checked at open and the annotated file must be non-empty, but the MP4 is not validated beyond that. Throughput, relative model quality, real-time operation and cross-platform SAM3D compatibility have **not** been established by this source review.
