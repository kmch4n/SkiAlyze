# Delivery sequence and Web acceptance gates

**Status: Proposed (to-be); all Web implementation and verification pending.** This plan supplements [change-protocol.md](../change-protocol.md) and [verification-matrix.md](../verification-matrix.md). A docs PR establishes a reviewable target, not runtime evidence.

## Sequenced delivery (WEB-V01)

| Stage | Deliverable | Exit gate |
| --- | --- | --- |
| 0: Contract review | Approve product, scope, data/media, job/security and UI direction; resolve open decisions | No ambiguous accepted behavior; link approved requirements to implementation issues/PRs |
| 1: Risk spikes | Browser playback vs exact decoding, representative source codecs/VFR/rotation, FFmpeg licensing/availability, GPU worker/cancellation, local launch/security | Record platform/version, fixture, measurements and limitations; select supported media, quotas and packaging; revise spec before code intended for release |
| 2: Core extraction | Typed config, frame result/events, independent selection/crop, cleanup and errors; shared CLI adapters | Mock golden/regression tests; resolve #15, #12, #17 and legacy parity; no scoring threshold change by accident |
| 3: Local service | Workspace, migrations, jobs, API/capabilities, media access, launcher | Deterministic integration tests, crash/restart/disk/security cases, one worker/one GPU job; no browser required |
| 4: Review UI | Library, configuration, jobs, video/image review, exact stepping, timeline, overlays and export | Browser E2E with synthetic engine, visual/accessibility review, correct frame identity; no placeholders represented as real results |
| 5: Release hardening | Installer/bootstrap, local diagnostics, offline operation, real hardware/footage and benchmark report | All release gates below; unsupported combinations documented and disabled |

These are dependency stages, not a promise of dates. Stage 1 may use throwaway prototypes; prototypes must not be merged as production contracts without tests. Keep PRs focused; use a separate accepted contract change before each behavior-changing PR. No speculative model research or desktop wrapper blocks Web delivery. Stage 2 may separate existing bug fixes into independent PRs.

## Acceptance matrix (WEB-V02)

All rows are planned, not executed. Mock tests run without model weights or GPUs; real-model tests are separate opt-in jobs.

| ID | Requirement(s) | Reproducible acceptance test |
| --- | --- | --- |
| WEB-T01 | P01, D01, A06 | Import synthetic valid image/video; reject corrupt, disguised executable, oversized, path traversal, Unicode filename edge cases; original digest matches; existing items survive failure. |
| WEB-T02 | P02, A02/A03 | Capability and validation matrix over video/image, normal/fast, longest/largest, YOLO26/11/SAM3D, device unavailable; no hidden high/unsupported engine; config immutable across two runs. CLI golden tests preserve grammar, .env, output and behavior except explicitly accepted bug fixes. |
| WEB-T03 | P03, A04/A05 | Submit same key twice including lost response; payload mismatch 409; serialize two jobs; reload/close tab during processing; stage progress monotonic; cancel queued and running, race cancel vs commit; restart service/kill worker and recover without duplicate execution. Verify resources close and no orphaned success. |
| WEB-T04 | P04/P05, D02/D03, U03/U04 | Numbered frame fixture with known landmarks: playback, exact step, rapid seeks, last frame, long GOP, rotated/VFR accepted or explicit rejection; overlay/angle corresponds to displayed ID, crop/letterbox/fullscreen transform within tolerance; stale responses never overwrite selection. |
| WEB-T05 | P05/P06, D03/D04 | Null vs true zero, NaN/nonfinite/degenerate input, missing/unsupported joint, all-missing frame, lost target, differing coverage, 2D/3D provenance; timeline preserves extrema/gaps, bounded payload, candidate tie deterministic and no cross-backend ranking. |
| WEB-T06 | P07, D01/D05 | Export with mocked engine (assert no inference); unavailable encoder, disk-full, truncated output, wrong frame count/audio cause failure; successful file decodes and matches settings; ranges and safe downloads; delete conflicts and crash-safe tombstone cleanup. |
| WEB-T07 | A05/A06 | Reject non-loopback Host, foreign Origin, missing/expired session, missing CSRF, malicious filenames, unauthorized media and symlink escape; confirm no CDN or remote requests during offline routine use; bound import/decoder/queue resources. |
| WEB-T08 | U01–U05 | Playwright keyboard-only flow, loading/empty/error/reconnect/cancel states, screenshot reviews at both desktop sizes and browser zoom; accessible names/focus/contrast, no generic KPI layout or misleading labels; manual accessibility review. |
| WEB-T09 | A01, P03/P04 | Mock worker under CPU contention and real GPU inference: UI remains usable, status polling works, playback uses no inference, no unbounded memory growth; record latency/RAM/VRAM and environment. |
| WEB-T10 | V01, D01 | Fresh Windows NVIDIA setup and Linux dev setup; missing Python/FFmpeg/weights/device errors actionable; offline launch after setup; upgrade and workspace backup/restore; CLI still runs. |
| WEB-T11 | A03, D03 | Representative actual ski footage (distant/near, occlusion, multiple skiers, camera direction, bright snow, deep angulation) on YOLO26 and other enabled engines; document target association, score limitations, latency and actual CUDA/CPU/MPS coverage. No accuracy claims without expert-labelled study #19. |

## Test strategy and CI

Keep existing stdlib compilation/relative link checks. Add deterministic Python unit/contract tests with fake backends (existing unittest remains valid; choose pytest only if explicitly justified), SQLite integration tests in temp workspaces, frontend typecheck/lint/unit/build and Playwright E2E in Linux CI. Generated TypeScript schema drift is a CI failure. Run mock tests without network or ML model downloads; cache dependencies, not secret weights or private videos. Use synthetic time-coded media and known landmark fixtures with stable seeds, small resource use and redistribution rights. Separate slow/hardware tests; Windows CI validates launcher/process/filesystem semantics, while actual GPU tests run on an authorized workstation. Do not claim Windows GPU validation from Linux mocks. WebView/Tauri tests are out of scope.

## Performance and reliability budgets (WEB-V03)

These are proposed acceptance targets, not measurements. Stage 1 must record a reference machine (CPU, GPU/VRAM, RAM, OS, browser, drivers), 1080p 30/60 fps representative clips and workload. Define additional limits for 4K/VFR or reject transparently. Proposed targets on that reference host:

- Local UI navigation/ordinary control response p95 <= 200 ms during inference; job state becomes visible within two seconds of a persisted transition under healthy local conditions.
- Exact-frame selection p95 <= 500 ms on a warm indexed 1080p proxy for a representative seek set; verify cold random seek separately and show pending state. Overlay alignment error <= 1 source pixel for synthetic transform fixtures; no wrong-frame overlay is acceptable even when slower.
- Playback of supported 1080p media at 1x has no persistent UI-caused stalls; measure presented/dropped frames against playback without overlays on the same host. Memory bounded by declared cache/window sizes, not clip length.
- Cooperative cancellation acknowledged at the next bounded safe checkpoint; report actual p95 and worst case for preparation, scan, inference, encode. Native calls may not be preemptible; specify timeout/escalation and recovery before release. Never promise instant GPU cancellation.
- Benchmark analysis wall time, throughput, peak RAM/VRAM and disk expansion with exact settings; compare with current CLI on identical footage/model/device. No arbitrary speedup claim. A second GPU job must wait; OOM fails clearly, with worker recovery tested.

If budgets are not met, revise the accepted contract or improve implementation; do not mark the gate verified. Define absolute bytes/duration/pixels/quota and job timeout limits after measurement. Publish test artifacts/logs without private footage or secrets.

## Remaining decisions and release blockers

| Decision | Resolution required |
| --- | --- |
| Supported media & timeline | Spike ordinary phone media, H.264 playback/export, VFR/rotation/audio; choose decoder/encoder and timestamp mapping; license and distribution review for FFmpeg, model dependencies/weights (including Ultralytics and gated SAM3D). |
| Distribution | Dev launch plus local production launcher first; choose reproducible Python/Node lockfiles, dependency/driver checks, workspace path and port strategy; no single EXE commitment. |
| Core correctness | #15 target/zoom decoupling, #12 angle folding, #17 writer checks, still-image cleanup; versioned scoring and missing-data contract before display. #4 and #16 disabled, #9/#3 benchmark deferred, #19 scientific validation separate. |
| UI | Confirm initial locale and actual design tokens/contrast, screenshot review and exact-frame interaction. |
| Security & limits | Implement and test bootstrap/session/CSRF, bounded imports, single-host locking, worker recovery, storage quota and retention; no remote exposure. |

The reviewer should reject a plan that requires rewriting all ML backends, introduces a cloud dependency, hides unsupported modes, or publishes an apparent success before data integrity checks. A release is complete only when P01–P07 and all applicable T01–T11 are verified with recorded evidence or an explicitly approved scope change.
