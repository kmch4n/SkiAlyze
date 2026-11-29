# Mobile Video and Centered Person Implementation Plan

> **For agentic workers:** Implement this plan task by task under [change-protocol.md](change-protocol.md). Review each independently testable task before proceeding. This plan is an accepted handoff, not evidence that implementation or tests have run.

**Goal:** Add a 720×1280 CLI portrait video option and an independent strict selected-person centering option without changing default renders, target choice or scoring.

**Architecture:** Extract a deterministic source-to-output render transform from the current zoom path. Keep target selection and pose inference in source coordinates; render source pixels and overlays through the same transform, then draw the panel in output space. Wire the transform through normal/fast orchestration and writer setup.

**Tech stack:** Python 3.11, OpenCV, NumPy, `unittest`; no new dependency.

**Spec:** [mobile-video-and-centering.md](mobile-video-and-centering.md), with existing [video](video-processing.md), [zoom/rendering](zoom-and-rendering.md), and [output](output-and-failure-semantics.md) contracts.

## Global constraints

- Default `source` without `--center-person` remains on the legacy render path and preserves existing dimensions, filename, target selection and score.
- `portrait` is exactly 720×1280, 9:16; `source` is decoded source width×height. FPS and frame count remain unchanged. CLI output stays `mp4v` and silent.
- Centering uses the **visible selected box midpoint**, tolerates at most 1 output pixel of error, and pads outside the source with opaque black; it never chooses a different subject.
- The new render path keeps a 5% margin on each axis around the visible selected box where possible and uses one transform for pixels, bbox and landmarks.
- No Web alpha API/SQL/export change in this implementation. Do not modify the original `main` worktree while Issue #37 is in progress; rebase on it when merged and re-audit selection semantics.
- Complete spec changes before executable changes. Tests must declare the new MOB contract IDs; no model weights or personal ski footage enter the repository.

## Review focus

1. An off-frame or zero-area selected box must not act as a center: Task 1 tests clipping and no-target behavior.
2. A skier at the source boundary must stay centered with black padding: Task 1 tests the center and padding pixels.
3. A tall/wide box must fit both axes after the scale cap: Task 1 tests exact geometry and 5% margin.
4. A selected box without a pose must drive framing without stale analysis: Task 2 tests normal and fast frame functions.
5. The first missing frame, frame 29 and frame 30 must have deterministic hold/reset behavior: Task 1 tests those boundaries.

## Task 1: Pure geometry and render transform

**Files:** Create `src/skisense/video_render.py`; add `tests/test_video_render.py` with `Contracts: MOB-02, MOB-03`; leave `ZoomTracker` default methods intact.

**Interfaces:**

- `VideoRenderOptions(format: Literal["source", "portrait"], center_person: bool, zoom_enabled: bool, target_area_ratio: float, max_scale: float)` (frozen typed value).
- `FrameTransform` holds source dimensions, output dimensions, floating-point source crop rectangle and source-to-output affine mapping; expose `map_point(x, y) -> tuple[float, float]` and `render(frame: np.ndarray) -> np.ndarray`.
- `VideoRenderer(options: VideoRenderOptions, source_width: int, source_height: int)` owns only center/scale and missing-frame count. `next_transform(selected_bbox: BBox | None, torso_center: tuple[float,float] | None) -> FrameTransform`; call once per decoded frame.
- `clip_bbox_to_source(bbox: BBox | None, width: int, height: int) -> BBox | None` is shared by transform construction and overlay drawing.

- [ ] Write geometry tests first: base 9:16 rectangle for landscape/portrait input; scale 1 with zoom disabled; bbox width/height fit with 5% margin; same requested scale under both output axes; strict center and black padding at all four source edges; no box/empty clipped box; first/29th/30th missing frames and reacquisition; 720×1280 BGR output.
- [ ] Run `python -m unittest tests.test_video_render -v` and confirm failures for absent behavior.
- [ ] Implement the four interfaces and one affine pixel sampler, using `cv2.warpAffine` or equivalent with explicit black border. Round only when rasterizing, not when computing geometry; map overlays with the stored transform.
- [ ] Rerun the focused tests and `python -m compileall -q src/skisense/video_render.py tests/test_video_render.py`.

## Task 2: Apply the transform before overlays

**Files:** Modify `src/skisense/main.py` drawing helpers and `process_normal_frame`/`process_fast_frame`; update `tests/test_target_selection.py`; add synthetic overlay assertions to `tests/test_video_render.py` (`Contracts: MOB-02, MOB-03`).

**Interfaces:** Each frame function takes an optional `video_renderer: VideoRenderer = None`. With `None`, execute the existing path; otherwise choose the existing target/pose first in source pixels, obtain one `FrameTransform`, render the raw frame, then draw selected bbox/landmarks using that transform. Return `(output_frame, analysis)` unchanged.

- [ ] Write failing mocked tests for normal/fast × `longest`/`largest`, zoom on/off, missing pose, selected bbox without pose, no selected bbox, and source-edge landmarks. Assert target ID/box selection and scores match the legacy selection path and no stale skeleton/panel appears.
- [ ] Add a synthetic numbered-frame image test: one source landmark, box corners and pixels must map to the same output coordinates within 1 pixel, including padded and shifted crops. Partially visible target rectangles are clipped and drawn.
- [ ] Run `python -m unittest tests.test_video_render tests.test_target_selection -v`; implement the smallest drawing adapter that shares the transform; rerun both modules.
- [ ] Inspect `tests/test_video_pipeline.py` and update only assertions genuinely changed by the accepted new-option path. Do not relax default-path tests.

## Task 3: CLI, output and lifecycle

**Files:** Modify `run.py`, `src/skisense/main.py`; update `tests/test_video_output.py`, `tests/test_run_outcomes.py`; update `README.md`, `README_ja.md`, `.env.example` only where the user guidance actually needs a link or example; keep all canonical specification text English.

**Interfaces:** Add `video_format: str = "source"` and `center_person: bool = False` to `process_video` after existing parameters. `run.py` parses `--video-format {source,portrait}` and `--center-person`; both are rejected with `--image`. Writer dimensions and filename come from one options value, before inference.

- [ ] Write failing parser and orchestration tests: default behavior/filename unchanged; portrait output name/dimensions in normal and fast modes; source+center dimensions unchanged; invalid programmatic format fails before backend construction; explicit video-only flags fail with `--image`; writer-open failure does not fall back; `best_shot.jpg` has video-frame dimensions; no extra inference pass.
- [ ] Run `python -m unittest tests.test_video_output tests.test_run_outcomes -v` and confirm failures for absent behavior.
- [ ] Implement argument validation, option logging, writer dimensions/names, renderer ownership and best-shot reuse. Keep existing error/interrupt cleanup and exit-code paths.
- [ ] Rerun focused tests, then `python -m unittest discover -s tests -v`, `python -m compileall -q run.py compare.py src tests`, `python -m unittest discover -s tests -p 'test_docs_links.py' -v`, and `python -m unittest discover -s tests -p 'test_traceability.py' -v`.

## Task 4: Media acceptance and final documentation

**Files:** Update `docs/spec/verification-matrix.md`, this plan's evidence notes, affected README/help text and any observed specs only after code has made their as-is statements true. Do not change accepted Web alpha DTOs or schema.

- [ ] Generate a short synthetic source with known FPS, frame count, edge target, visible padding and a scored best shot. Decode the `mp4v` output and assert 720×1280, source FPS/frame count, and best-shot dimensions; test a writer unavailable on the host. Keep generated media in a temporary directory.
- [ ] Run one real YOLO video in normal and fast mode when weights/hardware are available; inspect selected-person positioning, whole-box fit, panel legibility and audio omission. If unavailable, record **not run**; do not turn mock results into a real-video claim. An actual phone playback check is required before claiming phone compatibility.
- [ ] Rebase after Issue #37 merges; resolve changed track-eligibility wording in the specs and rerun selection/render tests. Confirm #23 remains a separate default-crop issue, or revise its relationship if that issue is independently fixed.
- [ ] Run `git diff --check`, inspect changed files and acceptance criteria, seek independent code/spec review, then create a PR using `.github/pull_request_template.md`. Record exact checks and unverified hardware. Use the repository's gitmoji commit rules.

## Handoff status

All tasks are pending. This document specifies how to implement and verify the CLI slice; it does not authorize treating Web export, H.264, audio preservation or phone playback as delivered.
