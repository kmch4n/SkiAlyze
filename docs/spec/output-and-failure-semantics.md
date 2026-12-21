# Input/output and failure semantics

**Status:** Observed as-is, except where a section or row is marked Accepted (§1.1 run directories and source copies, §1.2 image file I/O, §3.1 writer checks, §3.2 run outcomes). **Code:** `main.py`, `image_processor.py`, `pose_comparison.py`, backend constructors and `config.py`.

## 1. File-system contract

`PROJECT_ROOT` is derived from the `config.py` source location, independent of the current shell working directory. Standard directories are `models/`, `input/`, and `output/`; empty tracked `.gitkeep` files ensure the folders exist in a clean checkout. Generated model files, input data and output media are git-ignored.

| Mode | Output directory | Files written or copied |
| --- | --- | --- |
| Normal video | `output/YYYYMMDD_HHMMSS[_N]/` | `video_pose.mp4`, source copied as `video<ext>`, conditional `best_shot.jpg` |
| Fast video | Same pattern | `video_pose_fast.mp4`, source copied as `video<ext>`, conditional `best_shot.jpg` |
| Still image | Same pattern | `image_pose.jpg`, source copied as `image<ext>` |
| Model comparison | `output/comparison_YYYYMMDD_HHMMSS[_N]/` | `index.html`, `results.json`, `frame_NNNNNN_comparison.jpg`, `frame_NNNNNN_<model>.jpg` for completed model calls |

**Accepted and implemented on main (PR #44):** An explicit portrait CLI render uses `video_pose_portrait.mp4` or `video_pose_fast_portrait.mp4` at 720×1280, while retaining the conditional `best_shot.jpg`; the source copy follows §1.1. The compatibility and writer-failure rules are in [mobile-video-and-centering.md §4](mobile-video-and-centering.md#4-output-errors-and-limits-mob-03); the table above describes the default source-size behavior.

### 1.1 Run directories and source copies (OUT-03)

**Accepted ([#27](https://github.com/kmch4n/SkiAlyze/issues/27)).** *Observed before #27:* the directory name had one-second resolution and was created with `exist_ok=True`, so two runs started in the same second shared a directory and overwrote each other, and the source copy was always named `video.mp4` or `image.jpg` regardless of its real format.

- **Base name.** Video and image runs use `output/YYYYMMDD_HHMMSS/` (local wall-clock time); comparison runs use `output/comparison_YYYYMMDD_HHMMSS/`. The base names are unchanged.
- **Uniqueness.** If the base directory already exists, the run uses `<base>_2`, then `<base>_3`, and so on. The directory is created atomically with `mkdir(exist_ok=False)`; on `FileExistsError` the next suffix is tried, so concurrent runs can never share a directory and an existing directory is never reused. The first run of a second keeps the unsuffixed legacy name. A directory passed explicitly as `output_dir` to the programmatic comparison API is used as given (`exist_ok=True`) and is outside this rule.
- **Source copy.** The input is copied byte for byte (no transcoding) as `video<ext>` for video runs and `image<ext>` for image runs, where `<ext>` is the source file's extension lower-cased (`clip.MOV` -> `video.mov`, `skier.png` -> `image.png`, `a.JPG` -> `image.jpg`, `b.jpeg` -> `image.jpeg`). A source without an extension is copied as the bare stem `video` or `image`. `.mp4` videos and `.jpg` images keep the legacy names.
- **Unchanged.** Annotated outputs (`video_pose*.mp4`, `best_shot.jpg`, `image_pose.jpg`) and the comparison file set keep their names. The default *input* filenames under `input/` are unchanged. The writer-before-copy order (§3.1) and `OutputError` on a failed copy (§3.2) are unchanged.
- **Limit.** Uniqueness is guaranteed per output root on one file system; the name carries no run identifier beyond the timestamp and suffix.

### 1.2 Image file I/O and non-ASCII paths (OUT-04)

**Accepted ([#59](https://github.com/kmch4n/SkiAlyze/issues/59)).** *Observed before #59:* still-image inputs, `image_pose.jpg`, `best_shot.jpg`, comparison JPEGs and preparation-frame validation used `cv2.imread` / `cv2.imwrite` with the path. On Windows with OpenCV 5.1 these calls fail for a path containing non-ASCII characters, and with a non-ASCII leaf directory `imwrite` can return `True` while writing a mojibake-named file into the parent directory. Every SkiAlyze path derives from `PROJECT_ROOT`, so a checkout under such a directory could not read still images or write best shots.

- **Encoding in memory.** Image files are never passed to OpenCV by path. `src/skialyze/image_io.py` provides `read_image(path)`, which reads the bytes with Python file I/O and decodes them with `cv2.imdecode(..., IMREAD_COLOR)`, and `write_image(path, image, params)`, which encodes with `cv2.imencode` using the path's extension and writes the bytes with Python file I/O. Both accept any path the file system accepts.
- **Failures.** `read_image` returns `None` when the file is missing, unreadable, empty or undecodable; callers keep their existing error (`InputError` for still images, `ValueError` for comparison inputs). `write_image` returns `False` when encoding or writing fails; callers keep their existing handling (`OutputError` for `image_pose.jpg` and `best_shot.jpg`). Comparison JPEG write results are checked since [#72](https://github.com/kmch4n/SkiAlyze/issues/72): a failed overlay is a per-model `error`, a failed contact sheet an omitted `comparison` key plus `comparison_error` ([model-comparison.md §3](model-comparison.md)). The comparison directory is created only after inputs are read and people are detected.
- **Preparation frames.** Frame-map validation decodes the JPEG bytes it has already read and hashed with `cv2.imdecode`, instead of reading the file a second time.
- **Unchanged.** File names, JPEG quality (95 for `image_pose.jpg` and `best_shot.jpg`), image content, EXIF orientation handling (`IMREAD_COLOR` applies it in both `imread` and `imdecode`) and error types are unchanged. Video files keep using `cv2.VideoCapture` / `cv2.VideoWriter`, whose FFmpeg backend handles the same paths.

Inputs can be relative to `input/` or absolute paths.

Video output uses OpenCV `mp4v` with source FPS and dimensions. Best-shot JPEGs and annotated still-image JPEGs request quality 95. No audio stream is copied into the generated MP4 by the frame-based writer. The source-video copy is independent of annotated output.

## 2. Normal successful output behavior

Video captures frames until EOF or optional GUI interruption (`q`); it writes each processed frame to the writer. The best shot retains the **first** frame with a strictly maximal score observed so far, and is exported only when the final best score is **positive**. If no positive score occurs, the source copy and MP4 may still exist but no `best_shot.jpg` is produced. There is no per-frame score JSON, CSV, sidecar metadata or score-version identifier in the normal run. A `--ski-trajectory` run additionally writes `ski_trajectory.json` (ski positions only, no scores) and `ski_panorama_segNN.jpg` ([ski-trajectory.md §6](ski-trajectory.md#6-outputs-and-logging-ski-05)); two-pass runs follow [video-processing.md §8](video-processing.md#8-two-pass-rendering-vid-09) for interrupts and failures.

Still-image mode writes an annotation image even when no person was detected, in which case it is a copy of the decoded frame. When a person is found but pose inference fails, the annotation contains its detector bbox only. Comparison output is described in [model-comparison.md](model-comparison.md); unlike regular runs, it records per-model errors as JSON status entries.

## 3. Failure-handling matrix

| Failure or condition | Current behavior | Contract risk |
| --- | --- | --- |
| Unsupported `run.py` flag combination | `argparse.parser.error` | Explicit CLI error, exit 2 |
| Invalid programmatic target mode | Raises `ValueError` | No structured error/result type |
| Unavailable SAM3D CUDA, weights or source | Raises during backend construction/import | No fallback to YOLO backend |
| Missing/unopenable video | **Accepted (§3.2):** `InputError` before backend construction; exit 1 | — |
| FPS not finite or <= 0, width <= 0, height <= 0 | **Accepted (§3.2):** `InputError` before backend construction; capture released; exit 1 | — |
| Nonpositive `CAP_PROP_FRAME_COUNT` | Not rejected solely for frame count | Progress/selection behavior may be incomplete |
| Failed `cv2.VideoWriter` initialization | **Accepted:** detected before the input copy and before inference; raises `VideoOutputError`; `run.py` exits 1 (§3.1, [#17](https://github.com/kmch4n/SkiAlyze/issues/17)) | — |
| No frame decoded, or annotated file missing/empty after `release()` | **Accepted:** raises `VideoOutputError` after resources are released; no completion message (§3.1) | Per-frame `write` return values are not available from OpenCV; truncation inside a non-empty file is not detected |
| Missing image / decode failure | **Accepted (§3.2):** `InputError` before backend construction; exit 1 | — |
| Failed `cv2.imwrite` (still or best shot) | **Accepted (§3.2):** `OutputError` after cleanup; exit 1 | — |
| `shutil.copy2` fails | **Accepted (§3.2):** `OutputError`; writer, capture and backend released; exit 1 | Partial output kept |
| Fast mode with a backend lacking `estimate_full_frame` | **Accepted (§3.2):** `UnsupportedModeError` right after backend construction, before any output; exit 1 | — |
| No detected person in image | Writes unannotated image | Expected fallback, no score |
| Pose estimate unavailable in video | No current info panel for that frame; target bbox may still zoom | Best-shot uses only successful analyses |
| Target lost in zoom | Last valid zoom held for 1–29 missing frames; reset at 30 | No explicit lost-target warning |
| Comparison model unavailable | Per-model `error` entries, others continue | Partial result is expected |
| Unexpected inference/rendering exception | **Accepted (§3.2):** resources released in `finally`; `Error:` logged; original exception re-raised; exit 1 | Partial files kept and reported |
| GUI `q` or Ctrl+C during the frame loop | **Accepted (§3.2):** finalize and retain partial outputs; exit 130 unless an expected output failed, in which case exit 1 | Output covers only the frames processed |

### 3.1 Annotated video writer contract

**Status:** Accepted ([#17](https://github.com/kmch4n/SkiAlyze/issues/17)). It applies to normal and fast video, every backend, zoom on/off and both target modes.

1. **Open check.** Right after constructing `cv2.VideoWriter`, `process_video` checks `isOpened()`. This happens before the input copy, the `longest` pre-scan, detector loading and any pose inference. On failure it:
   - logs `Error:` with the output path, codec `mp4v`, FPS and frame size, and a hint (codec support in the OpenCV build, write permission);
   - releases the capture, the writer and the pose backend;
   - removes the run's output directory if it is empty (it is never removed while it holds files; if removal fails, it logs a warning and still raises the writer error);
   - raises `VideoOutputError` (a `RuntimeError` subclass exported from `skialyze.main`).
2. **Completion check.** After the loop, and after releasing the capture, writer and backend, the run is successful only if at least one frame was written **and** the annotated file exists with a nonzero size. Otherwise it logs `Error:` and raises `VideoOutputError`. The source copy and any best shot already written are kept. The completion message `処理が完了しました` is logged **only** on success. Interrupted runs use the same nonempty-file check after any frame write was attempted; see §3.2 rule 5.
3. **CLI.** `run.py` exits with status **1** without a traceback (the cause is already logged). The general taxonomy is §3.2 ([#24](https://github.com/kmch4n/SkiAlyze/issues/24)).
4. **Non-goals.** Readability of the MP4 by other players is not verified. Cleanup, `imwrite` checks, interrupts and input validation are specified in §3.2.

Acceptance tests (CPU, mocked capture and backend; `tests/test_video_output.py`): writer-open failure (fast path, and normal `longest` with zoom, before the detector load and the pre-scan), a failing directory cleanup, success with a real `mp4v` writer into a temporary directory, zero decoded frames, and a writer that opens but leaves no file.

### 3.2 Run outcome, exceptions and exit codes

**Status:** Accepted ([#24](https://github.com/kmch4n/SkiAlyze/issues/24)). It applies to `process_video` (normal and fast, every backend, zoom on/off, both target modes) and `process_image`. Owner decisions: an interrupted run exits **130**, and partial outputs of a failed run are **kept** and the failure is reported explicitly.

Exceptions live in `src/skialyze/errors.py`. Each class carries the `exit_code` that `run.py` uses:

| Class | Meaning | `exit_code` |
| --- | --- | --- |
| `SkiAlyzeError(RuntimeError)` | Base class for expected, reported failures | 1 |
| `ConfigurationError` | A configuration value that would be used is invalid; currently an unknown `SKIALYZE_POSE_BACKEND` with no explicit backend ([cli-and-configuration §3.1](cli-and-configuration.md#31-value-parsing-and-diagnostics-cfg-01)). Raised before input validation and model loading | 1 |
| `InputError` | The input file is missing, cannot be opened or decoded, or has invalid metadata (FPS not finite or ≤ 0, width or height ≤ 0) | 1 |
| `UnsupportedModeError` | The selected backend cannot run the requested mode (for example `--fast` without `estimate_full_frame`) | 1 |
| `OutputError` | An expected output could not be written: the input copy, the annotated image, `best_shot.jpg` | 1 |
| `VideoOutputError(OutputError)` | The annotated video could not be produced (§3.1); also importable from `skialyze.main` | 1 |
| `ProcessingInterrupted` | The user stopped a video run (GUI `q` or Ctrl+C) | 130 |

| Outcome | When | Outputs | Log | Result |
| --- | --- | --- | --- | --- |
| Completed | All frames processed and all expected outputs verified | Complete | `出力先` and `処理が完了しました` | Returns normally; exit 0 |
| Invalid configuration | Detected right after the config warnings, **before** input validation and model loading | None created | `Error:` with the message and a fix hint | `ConfigurationError`; exit 1 |
| Invalid input | Detected **before** the pose backend is constructed; no model is loaded | None created | `Error:` with the path and reason | `InputError`; exit 1 |
| Unsupported mode | Detected right after backend construction, before the output directory exists | None created | `Error:` | `UnsupportedModeError`; exit 1 |
| Output failure | Writer open/finalize (§3.1), input copy, still image or best-shot `imwrite` returns `False` | Whatever was written is kept | `Error:` with the path | `OutputError` / `VideoOutputError`; exit 1 |
| Interrupted | GUI `q`, or `KeyboardInterrupt` during the frame loop, with no output failure under rule 5 | Frames written so far are finalized; the best shot so far is written | `処理が中断されました` with the output directory and the frame count | `ProcessingInterrupted`; exit 130 |
| Unexpected error | Any other exception during processing | Partial outputs are **kept** | `Error:` naming the failed stage (rule 3) and the output directory, then the original traceback | Original exception re-raised; exit 1 |

Rules:
1. **Validate before loading models.** Video checks that the file exists, the capture opens and the metadata is valid. Image checks that the file exists and decodes. Both happen before `get_backend`.
2. **Release on every path.** After construction, the capture, the writer, the pose backend and any GUI windows are released in `finally`, exactly once, before any outcome is reported. That includes exceptions and interrupts. **Accepted ([#68](https://github.com/kmch4n/SkiAlyze/issues/68)):** the video cleanup is exception-safe. Each step (capture release, writer release, pose-backend close, GUI window close; and closing the render-loop progress bar) is attempted even if an earlier step raises, and each cleanup failure is reported as `Error:` with the step name and exception when diagnostics are available. **Accepted ([#97](https://github.com/kmch4n/SkiAlyze/issues/97)):** diagnostic formatting and emission are best-effort while reporting a cleanup or unexpected stage failure. A secondary diagnostic exception cannot stop subsequent releases or replace the original processing exception (or the first cleanup exception when processing succeeded). Ordinary logging and the interruption/output-failure precedence are unchanged. *Observed before #97:* a broken stdout pipe during error reporting could skip later releases or replace the primary exception. If processing raised (including a `SkiAlyzeError` or `KeyboardInterrupt`), that exception propagates unchanged and cleanup failures never replace it. With no processing failure, the first cleanup failure propagates after every step was attempted, so the run does not report completion. *Observed before #68:* the steps ran unguarded in sequence; a failure in one (for example a CUDA cache clear in `close()`) skipped the remaining steps and replaced the processing exception. The `longest` pre-scan owns a separate capture and progress bar; it releases the capture (including when it did not open) and closes an initialized progress bar before returning or propagating an exception or `KeyboardInterrupt`. If processing raises, its exception takes precedence over failures in either cleanup call; both cleanup calls are still attempted. With no processing failure, a cleanup failure propagates. The shared detector and pose backend remain owned by the outer video pipeline.
3. **Name the failed stage.** **Accepted ([#68](https://github.com/kmch4n/SkiAlyze/issues/68)):** once the run's output directory exists, an unexpected exception (not a `SkiAlyzeError`) in `process_video` is logged as one `Error:` line that names the stage, the exception type and message, and the output directory that keeps the partial outputs:
   - **setup**: any step before the render loop outside the pre-scan (writer and input copy, detector loading, Deep SORT construction for `largest`);
   - **`longest` pre-scan**, with the one-based number of the last frame the pre-scan decoded (`0` if it failed before decoding a frame);
   - **render loop**, with the one-based number of the last frame the render loop decoded (`0` if it failed before decoding a frame).

   A failure before the output directory exists (backend construction, the unsupported-mode check) is not given this line; it propagates with its traceback. *Observed before #68:* every unexpected failure was reported as failing "at frame N" with the render-loop counter, so setup and pre-scan failures read as "at frame 0".
4. **Completion only on success.** `処理が完了しました` is logged only for the Completed outcome. An interrupted run never reports completion.
5. **Interrupt finalization.** On interrupt the loop stops, the frames already written are finalized, and the best shot so far is written when its score is positive. **Accepted ([#71](https://github.com/kmch4n/SkiAlyze/issues/71)):** if that best-shot write fails, the output failure is the final outcome: the run logs the `Error:` line for the best shot, then `処理が中断されました` with the output directory and the frame count, and raises `OutputError` (exit 1), not `ProcessingInterrupted`. A missing output is the more severe, actionable fact, and the log still records the interruption. *Observed before #71:* the same `OutputError` was raised, but the interruption was never logged. **Accepted ([#100](https://github.com/kmch4n/SkiAlyze/issues/100)):** After release, if any annotated-video frame write was attempted, a missing or empty MP4 also takes precedence: log the interruption and the video output failure and raise `VideoOutputError` (exit 1). Without a write attempt, the absence of a nonempty MP4 is not a failure on interruption. An attempted write includes a write call interrupted before it returns. This applies to one-pass and two-pass rendering in all video modes, does not inspect media integrity, and does not change best-shot or ski-output failure precedence or delete partial artifacts. *Observed before #100:* the interrupted path skipped the nonempty MP4 check. A `KeyboardInterrupt` outside the frame loop (for example during model loading) propagates, and `run.py` maps it to exit 130.
6. **CLI mapping.** `run.py` catches `SkiAlyzeError` and exits with its `exit_code`, without a traceback, because the cause is already logged. It maps a bare `KeyboardInterrupt` to 130. Other exceptions propagate with their traceback (exit 1). Argument errors keep argparse exit 2. Invalid **programmatic** `target_mode` still raises `ValueError`.
7. **Non-goals.** Atomic output moves, unique output directories ([#27](https://github.com/kmch4n/SkiAlyze/issues/27)), deleting partial outputs, retries, and the comparison workflow are out of scope; `compare.py` follows the same exit-code convention through its own contract ([cli-and-configuration §2.1](cli-and-configuration.md#21-comparison-cli-outcomes-and-exit-codes-cmp-04), [#73](https://github.com/kmch4n/SkiAlyze/issues/73)).

Acceptance tests (CPU, `tests/fakes.py` harness; `tests/test_run_outcomes.py`): missing, unopenable and invalid-metadata video (including non-finite FPS) without backend construction; unsupported fast mode; input-copy failure; best-shot `imwrite` failure; an exception mid-loop (resources released, partial outputs kept, no completion log); GUI `q` and `KeyboardInterrupt` (finalized video or interruption before any write, exit 130; missing/empty MP4 after a write was attempted, exit 1 with both logs, including when interrupted inside the first write); missing and corrupt image without backend construction; still-image `imwrite` and copy failures; an exception during image estimation; and `run.py` exit codes for each outcome. Pre-scan acceptance includes an unopenable dedicated capture, tracker setup failure before progress-bar construction, detection failure and `KeyboardInterrupt` after progress-bar construction; each acquired resource is released once and the original failure propagates. Compound failure tests make both progress-bar closure and capture release fail during a processing error or interrupt and verify that the processing error remains primary. Video cleanup acceptance (#68): a pose-backend `close()` that raises after a render-loop error leaves the render error primary while the captures and the writer are still released and the failure is logged; every cleanup step failing at once still attempts each step; a cleanup failure alone propagates without the completion message. Diagnostic-failure acceptance (#97): inject a failure in the diagnostic sink during a stage error and during cleanup, and an exception that cannot be formatted; verify later release attempts and exception identity both with a pending primary error and with cleanup errors alone. Stage-log acceptance (#68): a failure during setup, inside the pre-scan at a given decoded frame, and inside the render loop at a given frame each produce the matching stage and frame in the `Error:` line.

Do not rely on the shell exit status for more than this table: the pipeline does not perform atomic output moves, deep integrity validation (beyond the non-empty-file check in §3.1), retry, checksum or rollback.

## 4. Resource and warning behavior

`_logging.SuppressStderr` hides Python and OS-level stderr on selected heavy calls when `SKIALYZE_DEBUG=false`, including native library output; warnings are globally filtered and the `ultralytics` logger is set to `ERROR`. **Observed gap:** `_logging` is imported before Ultralytics, whose own `set_logging` runs at import and resets that logger to `INFO` with a stdout handler, so the override does not survive and Ultralytics `WARNING` lines reach stdout even when `SKIALYZE_DEBUG=false` (verified with Ultralytics 8.4.215). SkiAlyze therefore avoids per-call Ultralytics warnings at their source: it never passes deprecated arguments (DEV-02, [cli-and-configuration.md §5.1](cli-and-configuration.md#51-ultralytics-inference-precision-dev-02)). This is a process-wide file-descriptor operation and not a thread-isolated log boundary. `__enter__` performs its file-descriptor operations (`dup`, `open` of the null device, `dup2`) before replacing `sys.stderr`; if any step raises (for example when fd 2 is invalid under `pythonw.exe`), it closes every descriptor it already opened, restores `sys.stderr` and re-raises, so a failed enter never leaves `sys.stderr` replaced or leaks a descriptor ([#67](https://github.com/kmch4n/SkiAlyze/issues/67), OUT-05). `SuppressStderr` does not cover stdout; the SAM3D stdout banner is handled in [pose-backends-and-data-contracts.md §5](pose-backends-and-data-contracts.md). Debug mode disables this suppression. Expected failures use the taxonomy in §3.2.

Video and image release their capture, writer, pose backend and GUI windows in `finally` on every path (§3.2). The YOLO backend drops its model reference; SAM3D clears the CUDA cache on close. Comparison explicitly closes each backend in a `finally`. The `longest` pre-scan releases its dedicated capture and closes its progress bar on normal completion, early return, exception and `KeyboardInterrupt`. Failure during progress-bar closure does not prevent capture release.

## 5. Required future contracts

Writer checks are specified in §3.1 ([#17](https://github.com/kmch4n/SkiAlyze/issues/17)), and run outcomes and exit codes in §3.2 ([#24](https://github.com/kmch4n/SkiAlyze/issues/24)). Before implementing further robust I/O ([#27](https://github.com/kmch4n/SkiAlyze/issues/27)), specify atomic or unique output directories, canonical source-file naming, source metadata preservation and deterministic no-person behavior.
