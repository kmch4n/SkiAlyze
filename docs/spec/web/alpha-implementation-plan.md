# Windows Local Alpha Implementation Plan

> **For agentic workers:** Implement tasks in order. Read [the outsourcing boundary](alpha-outsourcing-handoff.md), [the accepted alpha contract](alpha-implementation-contract.md), [the UI contract](alpha-ui-contract.md), [the API schema](alpha-openapi.yaml), [the SQLite schema](alpha-schema.sql), [the change protocol](../change-protocol.md), and current source before changing behavior. Keep specification changes before code in each task.

**Goal:** Deliver a personal Windows browser UI for durable YOLO26 video analysis and exact-frame pose review without a terminal during routine use.

**Architecture:** FastAPI serves a built React UI and owns the SQLite workspace. A spawned Python worker decodes immutable media, runs the existing detection/tracking and pose backend through an extracted pose-only engine, and stages artifacts. The supervisor validates and publishes; the browser plays the original video and uses persisted JPEGs for exact review.

**Tech stack:** Python 3.11, current PyTorch/Ultralytics/OpenCV/Deep SORT, FastAPI/Pydantic, SQLite, external FFmpeg 8.0 reference build, React/TypeScript/Vite, pnpm, Playwright. Pin exact resolved package versions in lockfiles; document the tested Windows build and model weight digests. Do not add a hosted service or desktop shell.

## Global constraints

- Alpha supports only the input and mode in [WEB-ALPHA-01–04](alpha-implementation-contract.md); other controls are absent.
- Source files and preparations are immutable; `frame_index` and frame map own identity.
- `metrics`, `score` and `scoring_contract_id` are null; the Web pose-only engine never invokes scoring.
- Supervisor alone writes SQLite and publishes files; worker uses a CUDA-safe spawned process.
- API requests and responses must match [alpha-openapi.yaml](alpha-openapi.yaml), storage migration must match [alpha-schema.sql](alpha-schema.sql), and unknown JSON fields/nonfinite values fail.
- The CLI remains compatible. Reuse the target/zoom decoupling from merged PR #33 and test the Web-specific no-target rule against the CLI's current `largest` fallback. Merged #29 and #31 cover CLI scoring and writer fixes; neither enables alpha scoring/export.
- The implementation agent must not label tests or real footage unrun as Verified. Do not commit local clips, model weights or tokens.

## Review focus

1. A duplicate or nonmonotonic PTS file fails its preparation job without a published run result or mismatched frame; the probed asset remains with an actionable error.
2. A second person or lost/reassigned track never silently changes the reviewed skier.
3. Fast frame selections never combine one JPEG with another frame's pose record.
4. Worker cancellation/death, disk full and service restart never publish a partial success.
5. Foreign websites, missing session/CSRF, path escape and unauthenticated media reads are rejected.

## Task 1: Media fixture and preparation contract

**Files:** Create `src/skialyze/media/probe.py`, `src/skialyze/media/decode.py`, `src/skialyze/media/frame_map.py`, `tests/test_web_media.py`, `tests/fixtures/web_media/README.md`; modify the affected `docs/spec/web/` contract before code if a tested FFmpeg behavior forces a change.

- [x] Generate small numbered MP4 fixtures for CFR 30/60, monotonic VFR, 4K short, duplicate PTS, rotation, non-SDR color, extra video/audio, truncation and a long GOP with its final frame. Commit the generator, not the media. A reversed-PTS file could not be made with the reference FFmpeg build; the validator rejects a reversed list in a deterministic test and this limitation is recorded in the fixture README.
- [x] Test format/stream duration including longer audio, missing stream ticks despite a decimal duration, exact rational ceiling at 300 seconds, adjacent PTS intervals equal to and shorter than `1/60` second, last relative PTS beyond duration, 1-pixel edges, untagged and malformed aspect/color fields, and missing/partial `showinfo` output. VFR is never classified using average FPS.
- [x] Pin decode policy `"1"` and test accepted/rejected media classes and the source-size, duration, dimension, frame-count and source-pixel bounds at their exact boundaries. Workspace quota and free-space enforcement belong to Task 2.
- [x] Implement bounded source stream copy/hash and probe plus presentation-order preparation to canonical JPEGs, exact PTS agreement, frame map validation, failure cleanup and 4K-to-1080p transform. Registration, job failure state and artifact publication belong to Tasks 2–4; the later selection and pose passes reading persisted JPEGs belong to Task 3.
- [x] Verify ffprobe/showinfo PTS and count agreement, source/map/JPEG digests and numbered pixels on generated fixtures. Measure the short 4K fixture's memory, disk and time on the Windows reference host; record FFmpeg path/version/build and commands/results in [Task 1 evidence](evidence/2026-12-02-task1-media.md). These measurements do not establish a worst-case resource bound.

## Task 2: Workspace, migrations and publication

**Files:** Create `src/skialyze/storage/workspace.py`, `src/skialyze/storage/migrations/0001_alpha.sql` (copy the accepted DDL exactly), `src/skialyze/storage/repository.py`, `src/skialyze/storage/publication.py`, `tests/test_web_storage.py`.

- [ ] Test a fresh database, restart, foreign keys, future `user_version` refusal, exclusive writer lock, path containment, quota, no source deletion on failed probe, and confirmation-backed tombstone cleanup of a probe-validated asset with no jobs or an invalid asset with failed/cancelled jobs. Active or succeeded dependencies return 409.
- [ ] Import identical bytes as two assets and assert separate `(asset_id, policy_version)` preparations and paths; rerunning the same asset/policy reuses its immutable preparation.
- [ ] Implement UUID paths under `%LOCALAPPDATA%\SkiAlyze`, one supervisor-owned SQLite connection, transactions, staging and immutable artifact validation.
- [ ] Validate every `FrameMapRow`, `FrameIndex` byte offset, `Frame` line and `RunManifest` against the accepted schemas before success. Simulate crash before rename, after rename/before DB commit, and after commit; on restart quarantine unreferenced files and expose only committed succeeded runs.

## Task 3: Pose-only engine and worker

**Files:** Create `src/skialyze/engine/web_pose.py`, `src/skialyze/application/worker.py`, `src/skialyze/application/jobs.py`, `tests/test_web_pose.py`, `tests/test_web_jobs.py`; modify `src/skialyze/backends/yolo11_backend.py` and `src/skialyze/main.py` only after accepted spec and regression tests for the needed extraction/selection change.

- [ ] Test that the pose-only path returns all 17 COCO slots without calling `analyze_ski_pose()` and with null score/metrics. Test 5% median matched-height eligibility just below/at the boundary, tiny-only clips with `no_eligible_target` and no CLI fallback, `longest_min_height_ratio=0.05` snapshot, and an equal matched-count fixture where coasting changes the #36 area/center tie-break but never enters the Web bbox map. Test off-frame clipping, same-ID return, different-ID candidate and multi-person warning. CLI #37 is closed by PR #42; the stricter Web no-coasting bbox map remains a separate acceptance requirement.
- [ ] Override CLI `.env` values in a fixture and prove the Web worker still passes the accepted detector, Deep SORT, pose-instance, visibility and ROI values, snapshots every value in `EffectiveRequest` and the manifest, and preserves the CLI's independently configured behavior.
- [ ] Test frame status precedence for zero detections, other-person-only detections, selected box without pose and selected box with nullable COCO-17 slots, including a run with no eligible target.
- [ ] Extract the minimum shared backend/detection/track functions needed to run the selected track on preparation frames; retain legacy CLI adapter and its output behavior.
- [ ] Test two FIFO jobs, no duplicate claim, browser disconnect, queued/running cancel, cancellation vs final commit, worker kill, child FFmpeg cleanup, hard timeout and recovery. Use a fake CPU backend in CI and a real CUDA smoke run separately.
- [ ] Ensure the worker cannot write SQLite or publish; supervisor validates staged map/manifest/frame records before transactional success.

## Task 4: Local HTTP API and session

**Files:** Create `src/skialyze/web/app.py`, `src/skialyze/web/routes.py`, `src/skialyze/web/schemas.py`, `src/skialyze/web/session.py`, `tests/test_web_api.py`, `tests/test_web_security.py`; update generated `web/src/api/types.ts` from the accepted OpenAPI schema.

- [ ] Test OpenAPI schema generation against [alpha-openapi.yaml](alpha-openapi.yaml), exact DTO fields/nullability, all status/error branches, idempotent create after response loss and same-key/different-body conflict.
- [ ] Test one running plus three queued analyses, a fourth transactional admission returning 409 without a run/job, concurrent submissions for the final slot, and an identical idempotency replay while full. Assert condition-specific `retryable` and `details.reason` values.
- [ ] Implement only alpha routes, including the narrow invalid-asset cleanup route. An unfinished later route must be absent, not a success-shaped placeholder.
- [ ] Test bootstrap reuse/expiry, restart, Host and Origin validation, CSRF on unsafe calls, session on every protected read, Range 206/416, filename/path attacks and no unbounded upload buffering.
- [ ] Test complete/explicit/open-ended/suffix media ranges, end clamping, zero suffix, reversed/start-beyond-end, malformed/multiple ranges and exact 416 `Content-Range`; test invalid asset detail pagination and the HTTP/error-code/retryability table in the alpha contract.
- [ ] Verify `/health` does not initialize the model and that importing the API process does not initialize CUDA.

## Task 5: Windows launcher and browser UI

**Files:** Create `src/skialyze/web/launcher.py`, `src/skialyze/web/control_pipe.py`, `scripts/setup-web.ps1`, `scripts/stop-web.ps1`, `web/package.json`, `web/pnpm-lock.yaml`, `web/src/` views/components and `web/tests/alpha.spec.ts`; add a pinned Python Web dependency lock and a Windows quick-start section to both README language variants.

- [ ] Implement and test one source-based setup, Start/Stop shortcuts, free loopback pre-bind, visible startup errors, authenticated AF_PIPE reopen/stop control, current-user-only control-key ACL, second launch after session expiry, stop rejection while jobs are active, no runtime Node, offline launch and default workspace outside the repository/OneDrive.
- [ ] Build Library, Import/Configure, Jobs and Review screens using `ja-JP` copy and the exact routes, tokens, layout and interaction rules in [alpha-ui-contract.md](alpha-ui-contract.md). Show target and multi-person warnings; never show numeric scoring.
- [ ] Test import/progress/reload/cancel/review on synthetic fixtures. Exact frame selection must pause/hide video, load matching JPEG and record atomically, reject stale requests, render canonical-pixel geometry, and restore plain video on resume.
- [ ] Run typecheck, unit, build and fixture-backed Playwright at 1440×900, 1280×720, 960×720 and 720×450 CSS viewport; test keyboard-only and 200% zoom behavior plus manual accessibility review.

## Task 6: Reference host acceptance and handoff

**Files:** Update `docs/spec/verification-matrix.md`, `docs/spec/web/delivery-and-verification.md`, README/operational guides, and add a dated evidence report under `docs/spec/web/evidence/` without private media.

- [ ] Run the full existing `unittest` suite, docs links and compile checks, frontend checks, and Windows launch/security/restart tests; record commands and exact results.
- [ ] Exercise one consented supported ski clip and the synthetic frame fixtures on the reference RTX 4060; record model/checkpoint digest, driver, FFmpeg build, browser, latency, RAM/VRAM, disk and known target mistakes. Measure the WEB-ALPHA-06 p95 UI/seek/status targets under inference and cold/4K separately. Test the repository's local sample metadata classes without publishing private content.
- [ ] Verify every WEB-ALPHA requirement against evidence and record unimplemented or failed cases. A green static check is insufficient for release.
- [ ] Review the final PR against current main and concurrent Issue fixes; merge only after any spec conflict and regression is reconciled.
