# CLI and configuration contract

**Status:** Observed as-is, except §1.1 (`--high` deprecation, accepted and implemented, [#4](https://github.com/kmch4n/SkiAlyze/issues/4)) and §3.1 (accepted and implemented, [#26](https://github.com/kmch4n/SkiAlyze/issues/26)). §1.2 and the video options added on 2026-12-08 are accepted (to-be). **Code:** `run.py`, `compare.py`, `src/skialyze/config.py`, `src/skialyze/backends/__init__.py`, `src/skialyze/main.py`.

## 1. `run.py` command surface

```text
python run.py [--high] [--fast] [--target-mode {longest,largest}]
              [--pose-backend {yolo26,sam3d,yolo11}] [--image]
              [--video-format {source,portrait}] [--center-person]
              [--zoom-ratio R] [--zoom-max-scale S] [--stabilize | --no-stabilize]
              [--no-box] [--no-skeleton] [--no-info-panel]
              [--ski-trajectory] [--no-ski-trails] [--no-ski-lines] [--no-ski-panorama]
              [input_file]
```

| Argument | Default / current behavior | Validation and limits |
| --- | --- | --- |
| `input_file` | `video.mp4` for video; `image.jpg` for image, under `input/` | Actual path made by `os.path.join(INPUT_DIR, filename)`; absolute input overrides prefix |
| `--image` | False; calls `process_image` if present | Cannot combine with `--high`, `--fast`, `--target-mode` or any other video-only option below |
| `--fast` | False; invokes backend full-frame inference in video mode | Cannot combine with `--high`; `longest` still runs the YOLOv8x + Deep SORT pre-scan; under `sam3d` a single-person whole-image mode without a person detector, and `--help` says so ([video-processing §5.1](video-processing.md#51-full-frame-strategy-and-the-sam3d-single-person-whole-image-mode-vid-04)) |
| `--high` | False. **Deprecated, no effect** (§1.1) | Video-only; still rejected with `--image` and `--fast`; [#4](https://github.com/kmch4n/SkiAlyze/issues/4) |
| `--target-mode` | `None`, resolved to `SKIALYZE_TARGET_SELECTION_MODE` (default `longest`) | `longest` or `largest`; independent of zoom, semantics vary with normal/fast mode ([video-processing §3.1](video-processing.md#31-target-selection-contract)) |
| `--pose-backend` | `None`, resolved from `SKIALYZE_POSE_BACKEND` (default `yolo26`) | Known values are validated by argparse; an explicit value bypasses an invalid `.env` backend (§3.1); constructor errors still possible |
| `--video-format`, `--center-person` | `source`, off | Video-only; [mobile-video-and-centering.md §2](mobile-video-and-centering.md#2-public-options-and-compatibility-mob-01) |
| `--zoom-ratio`, `--zoom-max-scale` | `None`, resolved from `.env` | Video-only; §1.2 |
| `--stabilize`, `--no-stabilize` | on for portrait video without `--fast` and `--center-person`, off otherwise (*before 2026-12-09:* off) | Video-only, mutually exclusive; explicit `--stabilize` only in normal mode and not with `--center-person`; two-pass smoothed framing ([zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01)) |
| `--no-box`, `--no-skeleton`, `--no-info-panel` | drawn | Video-only; hide one overlay ([zoom-and-rendering.md §10](zoom-and-rendering.md#10-overlay-visibility-options-ovl-01)) |
| `--ski-trajectory` | off | Video-only, normal mode; per-ski trails, lines and panoramas ([ski-trajectory.md](ski-trajectory.md)) |
| `--no-ski-trails`, `--no-ski-lines`, `--no-ski-panorama` | on with `--ski-trajectory` | Require `--ski-trajectory` ([ski-trajectory.md §2](ski-trajectory.md#2-public-options-and-mode-matrix-ski-01)) |

Argument combinations forbidden by the CLI are rejected with `argparse.parser.error` (exit code 2). Run outcomes map to exit codes as specified in [output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes) ([#24](https://github.com/kmch4n/SkiAlyze/issues/24)):

| Exit | Outcome |
| --- | --- |
| 0 | Completed |
| 1 | Invalid input, invalid configuration (an unusable `SKIALYZE_POSE_BACKEND`, §3.1), unsupported mode, output failure, or an unexpected error (with traceback) |
| 2 | Invalid CLI arguments (argparse) |
| 130 | Interrupted (GUI `q` or Ctrl+C), unless failure to finalize an expected output takes precedence (see [interrupt finalization](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes), rule 5) |

`--high` and `--fast` are not equivalent accuracy/performance levels. Models and package imports occur even for requesting CLI help.

### 1.1 Deprecated `--high` (CLI-02)

**Accepted ([#4](https://github.com/kmch4n/SkiAlyze/issues/4)).** `--high` is deprecated and has **no effect**. No high-precision or frame-interpolation path exists, so a run with `--high` is identical to the same run without it: same frames, inference, selection, scores, outputs and exit code.

- The flag is still accepted, so existing scripts keep working. Its argument rules are unchanged: it is video-only (rejected with `--image`) and rejected with `--fast` (exit 2).
- `--help` labels it deprecated with no effect.
- When `process_video` is called with `high_precision=True` (the CLI flag or a programmatic call), it logs one English warning near the start of the run: the option is deprecated, has no effect and is not implemented. The parameter stays in the signature for compatibility.
- Whether to remove the flag or implement a specified high-precision mode is a separate future decision. Neither is promised here.

*Observed before #4:* the help text advertised a "high precision mode (frame interpolation)", and the run only logged a Japanese message saying interpolation was planned. The processing path was unchanged.

### 1.2 Zoom amount for one run (CLI-03)

**Accepted (to-be), 2026-12-08.** The user wants to set how large the skier appears, in particular in portrait output, without editing `.env`.

- `--zoom-ratio R` overrides `SKIALYZE_ZOOM_TARGET_AREA_RATIO` for this run: the requested share of the output area the selected box should fill before the fit cap. `R` must be a finite float in `[0.05, 0.95]`.
- `--zoom-max-scale S` overrides `SKIALYZE_ZOOM_MAX_SCALE`: the upper bound of the requested magnification. `S` must be a finite float in `[1, 20]`.
- Out-of-range or non-numeric values are argparse errors (exit 2). Both are video-only (exit 2 with `--image`).
- They feed the existing renderer rules unchanged: default zoomed source output ([zoom-and-rendering.md §8](zoom-and-rendering.md#8-default-zoom-framing-zoom-01-accepted-to-be)), portrait (where the 0.75 multiplier and the per-axis fit cap still apply) and strict centring ([mobile-video-and-centering.md §3](mobile-video-and-centering.md#3-geometry-and-target-loss-behavior-mob-02)), and through it stabilized framing. With source output and `SKIALYZE_ZOOM_ENABLED=false` there is no zoom and they have no effect.
- The run log reports the effective ratio and maximum scale.

Examples:

```bash
python run.py
python run.py ski.mp4 --target-mode longest
python run.py ski.mp4 --fast --pose-backend yolo26
python run.py skier.png --image --pose-backend sam3d
python run.py ski.mp4 --video-format portrait --zoom-ratio 0.2
python run.py ski.mp4 --ski-trajectory --video-format portrait --no-box   # stabilized by default
python compare.py ski.mp4 --frames 30,90 --models yolo11,yolo26
```

## 2. `compare.py` command surface

```text
python compare.py input_file [--models sam3d,yolo11,yolo26,rtmw3d] [--frames 30,90]
```

`input_file` is required; relative paths resolve under `input/`, absolute paths are used directly. The default models are `sam3d,yolo11,yolo26,rtmw3d`. Models must be known, unique, and nonempty. `--frames` is a comma-separated list of **zero-based** video frame numbers; omitted/empty chooses three evenly spaced interior frames. For images, frame selection is ignored and index `0` is used. See [model-comparison.md](model-comparison.md).

### 2.1 Comparison CLI outcomes and exit codes (CMP-04)

**Accepted ([#73](https://github.com/kmch4n/SkiAlyze/issues/73); owner decision: extend the `run.py` outcome convention, [output-and-failure-semantics §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes), to `compare.py`).**

| Case | When | Result |
| --- | --- | --- |
| Malformed arguments | `--models` is empty or has an empty, duplicate or unknown name; a `--frames` token is not a non-negative integer (empty tokens are ignored, so `--frames ""` still means the default frames) | argparse usage error, **exit 2**, before any file access or model loading |
| Expected input failure | The input file is missing; an image cannot be decoded; a video cannot be opened; a requested frame is outside `0..frame_count-1` or cannot be read; no frame is selected; no person is detected in any selected frame | `Error: <message>` on stderr, no traceback, **exit 1**. No output directory exists yet |
| Expected output failure | The comparison directory, `results.json` or `index.html` cannot be written | `Error: <message>` naming the file, no traceback, **exit 1**. Files already written are kept |
| Interrupted | `KeyboardInterrupt` (Ctrl+C) anywhere in the run | `Comparison interrupted` on stderr, **exit 130**. The backend being evaluated is closed by the existing `finally` (and the CUDA cache cleared on CUDA); files already written are kept, and `results.json` / `index.html` are not written if the interrupt came before them |
| Unexpected error | Any other exception, for example a detector that fails to load | Propagates with its traceback (exit 1) |

Per-model and per-frame errors stay recorded in `results.json` as before ([model-comparison §3](model-comparison.md#3-model-evaluation-lifecycle)); they do not change the exit code.

`compare()` raises the expected failures as `ComparisonInputError` and `OutputError` from `src/skialyze/errors.py`. `ComparisonInputError` is a `SkiAlyzeError` and also a `ValueError`, and the missing-input case (`MissingComparisonInputError`) is also a `FileNotFoundError`, so programmatic callers that caught the former `ValueError` / `FileNotFoundError` keep working. An invalid model list passed programmatically still raises a plain `ValueError`.

*Observed before #73:* malformed `--frames` raised `ValueError: invalid literal for int()`, an invalid `--models` list raised `ValueError`, a missing input `FileNotFoundError`, and Ctrl+C `KeyboardInterrupt`; each printed a traceback and exited 1.

## 3. Settings precedence and parsing

The SkiAlyze rename changes the primary namespace to `SKIALYZE_`; the exact `SKISENSE_` migration fallback, precedence and deprecation diagnostics are defined in [project identity (ID-01)](project-identity.md#programmatic-and-configuration-names). The existing parse types, defaults, ranges and CLI overrides below remain unchanged.

`config.py` derives `PROJECT_ROOT` from `Path(__file__).resolve().parents[2]`, then calls `load_dotenv` on `<root>/.env`. Existing process environment variables have precedence over `.env` by the default `python-dotenv` behavior. Settings are parsed **once on module import**, not refreshed dynamically.

Backend precedence: explicit `get_backend(backend=...)` / CLI `--pose-backend` (trimmed and lowercased) > parsed `SKIALYZE_POSE_BACKEND` > `yolo26`. Empty explicit names fall back to config; invalid explicit names raise `ValueError`. An invalid environment backend value records a warning and uses `yolo26` as the stored default, but it is a `ConfigurationError` whenever it would actually be used, that is, when no explicit backend is given (§3.1).

### 3.1 Value parsing and diagnostics (CFG-01)

**Accepted and implemented ([#26](https://github.com/kmch4n/SkiAlyze/issues/26)).** Every `SKIALYZE_` value is parsed by type, never raises at import time and never silently replaces a value the user set:

| Case | Result | Diagnostic |
| --- | --- | --- |
| Unset, or empty / whitespace-only (`KEY=`) | Default | None; treated as unset |
| Boolean | Trimmed, case-insensitive. `true`, `1`, `yes`, `on` → true; `false`, `0`, `no`, `off` → false | Any other value uses the setting's **default** (not `false`) and records a warning |
| Integer / float | Trimmed, then parsed | A value that does not parse, is non-finite (`nan`, `inf`) or lies outside the allowed range uses the default (no clamping) and records a warning |
| Enum (a setting with a fixed option list: `SKIALYZE_DEVICE`, `SKIALYZE_TARGET_SELECTION_MODE`, `SKIALYZE_POSE_BACKEND`, `SKIALYZE_SAM3D_HF_REPO`) | Trimmed and matched case-insensitively; the canonical lowercase option is stored (`CUDA` → `cuda`) | An unknown value (for example `SKIALYZE_POSE_BACKEND=sam3`) uses the default and records a warning; for `SKIALYZE_POSE_BACKEND` it is additionally an error when used (below) |
| Free-form string (`SKIALYZE_YOLO_POSE_MODEL`, `SKIALYZE_YOLO26_POSE_MODEL`) | Used as given | Not validated |

Every warning names the key, the raw value, the expected values or allowed range, and the default used. `config.py` collects them in the module-level list `CONFIG_WARNINGS: list[str]`, in the order the settings are parsed; it prints nothing at import. Each run entry — `process_video`, `process_image` and `compare()` — logs every collected warning once at its start, before input validation, with the `Warning:` prefix. These lines are emitted whether or not `SKIALYZE_DEBUG` is set, because `log_message` and the comparison `print` are not gated by it. The video and image runs also log the effective device preference, and the video run logs whether zoom is enabled, next to the already logged pose backend, resolved device and target mode in the component banner.

**Invalid `SKIALYZE_POSE_BACKEND` (owner decision, [#26](https://github.com/kmch4n/SkiAlyze/issues/26)): it is an error when that value would actually be used.** A silent change of backend alters score semantics, so a set but unknown value is not replaced by `yolo26` at run time.

- `config.py` still keeps `POSE_BACKEND = yolo26` and the warning in `CONFIG_WARNINGS`, so import stays safe, and additionally stores the same message without its `; using default yolo26` tail in `POSE_BACKEND_ERROR: Optional[str]` (`None` when the variable is unset, blank or valid).
- **Used** means no explicit backend is given (`None` or blank): `run.py` without `--pose-backend`, or `process_video` / `process_image` / `get_backend` / `resolve_backend_name` without a backend argument. In that case `process_video` and `process_image` log `Error: <message>; fix SKIALYZE_POSE_BACKEND in .env or pass --pose-backend` right after the warning lines and **before** input validation or any model loading, then raise `ConfigurationError` (exit code 1, no traceback from `run.py`). `resolve_backend_name` / `get_backend` raise the same `ConfigurationError` for direct callers.
- An **explicit valid** backend (CLI `--pose-backend` or a programmatic argument) bypasses the env value: the run proceeds and only the warning is logged. An explicit invalid name still raises `ValueError`.
- `compare()` always takes explicit models and is unaffected (warning only).

**Observed before this decision (PR #49):** an invalid `SKISENSE_POSE_BACKEND` only warned and the run used `yolo26`.

**Compatibility of the earlier parsing change.** Before the rename, a misspelled boolean such as `SKISENSE_ZOOM_ENABLED=ture` disabled zoom; after that parsing change it kept the default `true` and warned. `SKISENSE_DEVICE=CUDA` and `SKISENSE_TARGET_SELECTION_MODE=Largest` were previously ignored and then honored. An empty `SKISENSE_YOLO_POSE_MODEL=` began using the default filename instead of an empty string. The SkiAlyze rename keeps those parsing rules under the new namespace.

**Observed before #26:** the boolean parser treated every set value other than `true`, `1`, `yes`, `on` as false; numeric parse failures and out-of-range values used defaults; device and target-mode options were case-sensitive; and none of these cases produced any diagnostic, so a misspelled, mis-cased or out-of-range value was indistinguishable from an unset one.

## 4. Complete supported `SKIALYZE_` environment surface

Values and ranges below are the **current code** defaults, not recommended tuning. Parsing, invalid values and warnings follow §3.1.

| Variable | Default | Accepted range / effect |
| --- | --- | --- |
| `SKIALYZE_DEBUG` | `false` | Boolean; verbose Ultralytics logging and disable stderr/warning suppression when true |
| `SKIALYZE_SHOW_GUI` | `false` | Boolean; OpenCV preview and `q` interruption in video mode |
| `SKIALYZE_DEVICE` | `auto` | `auto`, `mps`, `cuda`, `cpu` |
| `SKIALYZE_YOLO_CONFIDENCE` | `0.3` | Float [0,1]; separate YOLOv8x person-detection confidence |
| `SKIALYZE_DEEPSORT_MAX_AGE` | `30` | Integer >=1; tracker age in frames |
| `SKIALYZE_DEEPSORT_N_INIT` | `1` | Integer >=1; a new track is confirmed on its `max(2, n_init)`-th consecutive matched frame, so `1` and `2` behave the same ([video-processing §2](video-processing.md#2-yolov8x-person-detection), [#69](https://github.com/kmch4n/SkiAlyze/issues/69)) |
| `SKIALYZE_TARGET_SELECTION_MODE` | `longest` | `longest`, `largest`; overridden by video CLI |
| `SKIALYZE_TARGET_COAST_FRAMES` | `5` | Integer >=0; frames a lost (coasting) Deep SORT track stays usable for sticky `largest` and the `longest` plan; `0` means matched frames only ([video-processing §3.2](video-processing.md#32-usable-tracks-and-coasting-grace), [#37](https://github.com/kmch4n/SkiAlyze/issues/37)) |
| `SKIALYZE_LONGEST_MIN_HEIGHT_RATIO` | `0.05` | Float [0,1]; a `longest` candidate's median matched bbox height must reach this fraction of the frame height; `0` disables the filter ([video-processing §3.0](video-processing.md#30-eligibility-and-ranking), [#36](https://github.com/kmch4n/SkiAlyze/issues/36)) |
| `SKIALYZE_POSE_VISIBILITY_THRESHOLD` | `0.5` | Float [0,1]; non-leg landmark visibility |
| `SKIALYZE_POSE_VISIBILITY_THRESHOLD_LEGS` | `0.3` | Float [0,1]; hip/knee/ankle/foot landmark visibility |
| `SKIALYZE_ROI_PADDING` | `0.3` | Float [0,1]; bbox expansion on each side for ROI-mode inference |
| `SKIALYZE_POSE_BACKEND` | `yolo26` | `yolo26`, `sam3d`, `yolo11` |
| `SKIALYZE_SAM3D_HF_REPO` | `facebook/sam-3d-body-dinov3` | Or `facebook/sam-3d-body-vith`; gated weights |
| `SKIALYZE_SAM3D_USE_HAND_REFINE` | `false` | Boolean; `full` vs `body` inference type |
| `SKIALYZE_YOLO_POSE_MODEL` | `yolo11x-pose.pt` | String filename for YOLO11 pose |
| `SKIALYZE_YOLO26_POSE_MODEL` | `yolo26x-pose.pt` | String filename for YOLO26 pose |
| `SKIALYZE_YOLO_POSE_CONFIDENCE` | `0.25` | Float [0,1]; Ultralytics pose **person/instance** threshold, not per-joint visibility |
| `SKIALYZE_CLAHE_ENABLED` | `false` | Boolean; optional **ROI-only** CLAHE (YOLO pose backend) |
| `SKIALYZE_FLIP_TTA_ENABLED` | `false` | Boolean; extra horizontally flipped **ROI-only** YOLO pose pass |
| `SKIALYZE_ZOOM_ENABLED` | `true` | Boolean; controls crop/zoom only; target selection is unaffected |
| `SKIALYZE_ZOOM_SCALE` | `1.2` | Float [1,5]; **accepted but unused** legacy setting |
| `SKIALYZE_ZOOM_SMOOTHING` | `0.08` | Float [0,1]; **accepted but unused**, no EMA |
| `SKIALYZE_ZOOM_PADDING` | `1.0` | Float [0.5,5]; **accepted but unused** legacy setting |
| `SKIALYZE_ZOOM_TARGET_AREA_RATIO` | `0.35` | Float [0.05,0.95]; target bbox proportion in output area |
| `SKIALYZE_ZOOM_MAX_SCALE` | `5.0` | Float [1,20]; upper bound on dynamic zoom |
| `SKIALYZE_STABILIZE_CENTER_SEC` | `0.07` | Float [0,1]; `--stabilize` chest smoothing ([zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01)) |
| `SKIALYZE_STABILIZE_ZOOM_SEC` | `0.5` | Float [0,5]; `--stabilize` zoom smoothing |
| `SKIALYZE_STABILIZE_MAX_EXTRA_ZOOM` | `1.5` | Float [1,4]; `--stabilize` extra zoom to keep the chest centred |
| `SKIALYZE_SKI_SEG_MODEL` | `yolo26x-seg.pt` | String filename under `models/` ([ski-trajectory.md §2](ski-trajectory.md#2-public-options-and-mode-matrix-ski-01)) |
| `SKIALYZE_SKI_SEG_CONFIDENCE` | `0.15` | Float [0,1]; `skis` instance confidence |
| `SKIALYZE_SKI_SMOOTH_SEC` | `0.07` | Float [0,1]; ski trail smoothing time scale |

`YOLO_MODEL = "yolov8x.pt"` is a fixed Python constant for person detection, **not** an environment variable. `MODEL_DIR`, `INPUT_DIR`, and `OUTPUT_DIR` derive from the repository root; they are not configurable by `.env`.

**Accepted and implemented on main (PR #44):** The video-only `--video-format {source,portrait}` and `--center-person` options, including defaults, `--image` rejection and the absence of new `.env` keys, are defined in [mobile-video-and-centering.md §2](mobile-video-and-centering.md#2-public-options-and-compatibility-mob-01). Their CLI behavior has mocked regression tests; see the verification matrix for real-media evidence and limits.

## 5. Device resolution

`resolve_device(preference)` chooses MPS > CUDA > CPU for `auto` (tries a small MPS tensor allocation). Forced MPS/CUDA preferences that are unavailable log a warning and **fall back to CPU**, not a hard failure. Forced CPU stays on CPU. YOLO uses half precision on CUDA only (§5.1); Deep SORT's embedder GPU flag is CUDA-only. `Sam3dBackend` rejects initialization unless the resolved device is exactly `cuda`, so an unavailable forced CUDA device will ultimately error there.

### 5.1 Ultralytics inference precision (DEV-02)

**Observed (as-is, before this change):** YOLOv8x detection (`run_yolo_detection`) and YOLO26/YOLO11 pose (`Yolo11Backend`) passed `half=True` on CUDA and `half=False` on MPS/CPU to every Ultralytics call. Ultralytics 8.4.215, the `requirements.txt` minimum, maps the deprecated `half`/`int8` arguments onto `quantize` and logs `WARNING 'half' is deprecated ... Use 'quantize' instead.` on **every** call, including `half=False`. With `SKIALYZE_DEBUG=false` the warning still reached the console once per inference call (see [output-and-failure-semantics.md §4](output-and-failure-semantics.md#4-resource-and-warning-behavior)), flooding the log and the progress bar.

**Accepted (to-be):** every Ultralytics YOLO inference call made by SkiAlyze (normal and fast video, still images, the `longest` pre-scan and `compare.py`, which reuses the same backend) requests its precision with `quantize`, never with `half` or `int8`:

| Resolved device | Ultralytics `device` | Argument | Effective precision |
| --- | --- | --- | --- |
| `cuda` | `0` | `quantize=16` | FP16 weights and inputs |
| `mps` | `"mps"` | `quantize=None` | FP32 (Ultralytics default) |
| `cpu` | `"cpu"` | `quantize=None` | FP32 (Ultralytics default) |

Numeric precision is unchanged: on Ultralytics 8.4.215, `quantize=16` produces the same predictor state (`fp16=True`, FP16 weights) as `half=True`, and `quantize=None` the same FP32 state as `half=False`. The device mapping, CUDA-only FP16, detections, keypoints, scores and outputs are unchanged. Non-goals: changing the minimum Ultralytics version, INT8 or other `quantize` schemes, and Deep SORT's own `half` embedder flag, which is a Deep SORT argument and not Ultralytics'.

Compatibility: `quantize` is not accepted by Ultralytics releases older than the `requirements.txt` minimum; lowering that minimum requires re-specifying this section. Acceptance: mocked unit tests assert that detection and pose calls pass `quantize` per the table and never pass `half`/`int8` (CPU); a real CUDA run confirms the warning is gone and the predictor stays FP16 (Model).

## 6. Operational dependencies

Install a matching PyTorch and torchvision pair separately, then `requirements.txt` (OpenCV, NumPy, SciPy, Ultralytics, Deep SORT, tqdm, python-dotenv). SciPy (`>=1.10`, for `make_smoothing_spline`) is used only by `--ski-trajectory` and `--stabilize`. YOLOv8x detector weights are loaded from `models/yolov8x.pt` (no explicit auto-download setup in `load_yolo_model`); YOLO pose weights are downloaded into `models/` when absent. `sam3d` additionally needs `requirements-sam3d.txt`, a compatible `external/sam-3d-body/` checkout, CUDA and approved Hugging Face access. RTMW3D comparison needs `rtmlib` and ONNX Runtime. Detailed installation caveats: [../sam3d_setup.md](../sam3d_setup.md).

### 6.1 Deep SORT embedder compatibility (DEP-01)

**Observed before [#99](https://github.com/kmch4n/SkiAlyze/issues/99):** Deep SORT 1.3.2 imports `pkg_resources` when loading its MobileNet embedder. Setuptools 82 removed that module, but the requirements previously allowed 82 and later. Normal video and the `longest` pre-scan can therefore fail before processing any frames.

**Required:** Keep Setuptools below 82 while the supported embedder needs `pkg_resources`. Both clean CPU CI lanes must import `MobileNetv2_Embedder` from the installed Deep SORT package after installing the runtime requirements and before the mocked suite. This check must not construct the embedder, use a GPU or download weights. Remove the upper bound only after verifying that the replacement upstream embedder imports without `pkg_resources`.

## 7. Compatibility rules

Treat changes to default backend, thresholds, argument semantics, device fallback, environment parsing, input-path handling or supported model names as **public behavior changes**. Specify them first, then update tests, CLI help, `.env.example` and operational README docs. Changing a backend or angle coordinate system changes scoring comparability; see [pose-scoring.md](pose-scoring.md).
