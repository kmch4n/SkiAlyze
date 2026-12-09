# Mobile Video and Centered Person Implementation Plan

> **For agentic workers:** This plan was used for the CLI PoC under [change-protocol.md](change-protocol.md). Checked items have been implemented or verified on the feature branch, merged in PR #44; unchecked items remain acceptance or release work. See the [verification matrix](verification-matrix.md) for measured evidence.

> **Superseded geometry:** the portrait banner, its 232 px top bound and the banner-safe rectangle below are historical. Since PNL-01 the portrait panel is two side columns and the safe rectangle is `[196, 524] × [64, 1216]` (`[200, 520]` in PR #92); see [zoom-and-rendering.md §11](zoom-and-rendering.md#11-portrait-information-columns-pnl-01) and [mobile-video-and-centering.md §3](mobile-video-and-centering.md).

**Goal:** Add a 720×1280 CLI portrait video option and an independent strict selected-person centering option without changing default renders, target choice or scoring.

**Architecture:** Extract a deterministic source-to-output render transform from the current zoom path. Keep target selection and pose inference in source coordinates; render source pixels and overlays through the same transform, then draw the panel in output space. Wire the transform through normal/fast orchestration and writer setup.

**Tech stack:** Python 3.11, OpenCV, NumPy, `unittest`; no new dependency.

**Spec:** [mobile-video-and-centering.md](mobile-video-and-centering.md), with existing [video](video-processing.md), [zoom/rendering](zoom-and-rendering.md), and [output](output-and-failure-semantics.md) contracts.

## Global constraints

- Default `source` without `--center-person` remains on the legacy render path and preserves existing dimensions, filename, target selection and score.
- `portrait` is exactly 720×1280, 9:16; `source` is decoded source width×height. FPS and frame count remain unchanged. CLI output stays `mp4v` and silent.
- Portrait with zoom enabled uses `max(1, 0.75 × clamped requested scale)` before safe-rectangle capping. This adjustment does not affect source-size output or portrait output with zoom disabled.
- Centering uses the **visible selected box midpoint**, tolerates at most 1 output pixel of error, and pads outside the source with opaque black; it never chooses a different subject.
- The new render path fits the visible selected box within the output safe rectangle, including the portrait panel's 232 px top bound; best-effort in-source shifting may remove horizontal margin at a source edge.
- No Web alpha API/SQL/export change in this implementation. The branch includes `main@f56b62d` after Issue #37 and PR #43 merged. No tracked file in the original worktree was edited for this PoC; ignored handoff media was written to its `output/` directory.
- Complete spec changes before executable changes. Tests must declare the new MOB contract IDs; no model weights or personal ski footage enter the repository.

## Review focus

1. An off-frame or zero-area selected box must not act as a center: Task 1 tests clipping and no-target behavior.
2. A skier at the source boundary must stay centered with black padding: Task 1 tests the center and padding pixels.
3. A tall/wide box must fit both axes after the scale cap, including the portrait banner-safe top bound: Task 1 tests exact geometry and safe limits.
4. A selected box without a pose must drive framing without stale analysis: Task 2 tests normal and fast frame functions.
5. The first missing frame, frame 29 and frame 30 must have deterministic hold/reset behavior: Task 1 tests those boundaries.

## Task 1: Pure geometry and render transform

**Files:** Create `src/skisense/video_render.py`; add `tests/test_video_render.py` with `Contracts: MOB-02, MOB-03`; leave `ZoomTracker` default methods intact.

**Interfaces:**

- `VideoRenderOptions(format: Literal["source", "portrait"], center_person: bool, zoom_enabled: bool, target_area_ratio: float, max_scale: float)` (frozen typed value).
- `FrameTransform` holds output dimensions, floating-point source crop rectangle and source-to-output affine mapping; expose `map_point(x, y) -> tuple[float, float]` and `render(frame: np.ndarray) -> np.ndarray`.
- `VideoRenderer(options: VideoRenderOptions, source_width: int, source_height: int)` owns only center/scale and missing-frame count. `next_transform(selected_bbox: BBox | None, torso_center: tuple[float,float] | None) -> FrameTransform`; call once per decoded frame.
- `clip_bbox_to_source(bbox: BBox | None, width: int, height: int) -> BBox | None` is shared by transform construction and overlay drawing.

- [x] Add geometry tests: base 9:16 rectangle for landscape/portrait input; bbox fit in the safe rectangle, including the portrait banner; offset torso center; best-effort edge shift; strict center and black padding at all four source edges; no box/empty clipped box; first/29th/30th missing frames and reacquisition; 720×1280 BGR output.
- [x] Confirm the new safe-rectangle tests fail against the prior geometry, then pass after correction.
- [x] Implement the four interfaces and one affine pixel sampler with an explicit black border; map overlays with the stored transform.
- [x] Run the focused tests and `python -m compileall -q run.py compare.py src tests`.

## Task 2: Apply the transform before overlays

**Files:** Modify `src/skisense/main.py` drawing helpers and `process_normal_frame`/`process_fast_frame`; add `tests/test_mobile_video_pipeline.py` (`Contracts: MOB-01, MOB-02, MOB-03`). Existing `tests/test_target_selection.py` remains a default-path regression guard.

**Interfaces:** Each frame function takes an optional `video_renderer: VideoRenderer = None`. With `None`, execute the existing path; otherwise choose the existing target/pose first in source pixels, obtain one `FrameTransform`, render the raw frame, then draw selected bbox/landmarks using that transform. Return `(output_frame, analysis)` unchanged.

- [x] Test normal and fast frame functions with a selected box, no pose and an off-frame box; assert no invented analysis and unchanged score/target selection. Existing selection tests cover `longest`/`largest` and zoom independence.
- [x] Test one source pixel, bbox corner and landmark against the output transform. The 1-pixel bound and panel safe area have deterministic geometry tests.
- [x] Run focused render/selection tests and keep the legacy path untouched when no new option is active.
- [x] Run the existing `tests/test_video_pipeline.py` in the full suite without relaxing its assertions.

## Task 3: CLI, output and lifecycle

**Files:** Modify `run.py`, `src/skisense/main.py`; add `tests/test_mobile_video_pipeline.py`; update `README.md` and `README_ja.md`. No new `.env` setting is introduced. Keep all canonical specification text English.

**Interfaces:** Add `video_format: str = "source"` and `center_person: bool = False` to `process_video` after existing parameters. `run.py` parses `--video-format {source,portrait}` and `--center-person`; both are rejected with `--image`. Writer dimensions and filename come from one options value, before inference.

- [x] Add parser and orchestration tests: default path, portrait names/dimensions in normal and fast modes, source+center dimensions, invalid programmatic format, `--image` rejection, writer-open failure and no extra inference pass. Verify best-shot dimensions on the real normal-mode PoC.
- [x] Confirm the new CLI/orchestration tests fail before their implementation, then pass.
- [x] Implement argument validation, option logging, writer dimensions/names, renderer ownership and best-shot reuse. Keep existing error/interrupt cleanup and exit-code paths.
- [x] Run focused tests, the full `unittest` suite, `compileall`, docs links and traceability checks after the #37 rebase.

## Task 4: Media acceptance and final documentation

**Files:** Update `docs/spec/verification-matrix.md`, this plan's evidence notes, affected README/help text and any observed specs only after code has made their as-is statements true. Do not change accepted Web alpha DTOs or schema.

- [x] Decode a three-frame synthetic `mp4v` output and assert 720×1280, source FPS and frame count; test geometry/padding and writer unavailability in isolated unit tests. Both real best shots are 720×1280. A synthetic scored best-shot fixture remains untested.
- [x] Run both owner-supplied clips in normal YOLO26 mode after integrating `main@f56b62d`, inspect selected-person positioning, whole-box fit and panel legibility. The CLI outputs remain silent. Separate H.264/AAC PoC handoff files fully decoded on Windows. Fast-mode real inference is outside this requested PoC; actual phone playback is still required before claiming phone compatibility.
- [x] Rebase after Issue #37 merged, reconcile changed track eligibility and rerun selection/render tests. Issue #23 remains a separate default-crop issue.
- [x] Run `git diff --check`, inspect changed files and acceptance criteria, seek independent code/spec review, then create a PR using `.github/pull_request_template.md`. Record exact checks and unverified hardware. Use the repository's gitmoji commit rules. PR [#44](https://github.com/kmch4n/SkiSense/pull/44) merged into `main@f252860` on 2026-11-30.

## Handoff status

Tasks 1–4 are merged into `main` as `f252860` (PR #44) and covered by CPU/mock tests. Both real-media PoC runs are verified; the synthetic scored best-shot fixture is outstanding. The CLI still does not deliver Web export, H.264, audio preservation or verified phone playback. Separately transcoded PoC handoff artifacts do not change that CLI contract.
