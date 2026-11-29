# Local Web architecture and service contract

**Status: Proposed (to-be).** Web-first direction is accepted; implementation details are reviewable proposals. See [product.md](product.md) and the [observed system](../system-overview.md).

## Decisions and boundaries (WEB-A01)

- React + TypeScript for the presentation layer; Vite for development/build, accessible composable primitives (prefer shadcn/ui/Radix where useful), Tailwind for shared tokens. No dependence on a hosted UI framework or server-side rendering. Production serves built static assets from the Python service on the same origin.
- FastAPI for a versioned HTTP API; Pydantic request/response schemas and generated TypeScript API types. Existing Python/PyTorch/OpenCV inference remains the core. FFmpeg/ffprobe are proposed media-tool dependencies subject to packaging and license review; do not assume an installed executable or encoder.
- A supervised, separately spawned Python worker executes one GPU analysis at a time (including model setup, target scan and export). Use a cross-platform spawn-compatible boundary, not fork after CUDA initialization. HTTP request handlers never run inference or own CUDA models. No Redis/Celery/Docker requirement for the initial single-host product.
- SQLite holds transactional metadata and queue state; media and immutable run artifacts live in a managed workspace outside the source tree. A storage adapter owns paths. No browser localStorage as the authoritative job database.
- CLI and Web share an explicit engine contract. Browser, HTTP and persistence layers must not import heavy models during UI startup. Preserve existing backend interfaces through adapters; extract orchestration incrementally rather than rewriting scoring and inference together.
- Tauri, Electron, native C#/Rust UI, remote GPU hosting and a mobile client are deliberately deferred. A future client may reuse the API but is not guaranteed by v1.

Proposed layout (not a mandate to move all existing files at once):

```text
web/                         React UI, generated API types, browser tests
src/skisense/
  application/               commands, job state, capabilities
  engine/                    reusable analysis orchestration and frame events
  storage/                   workspace, transactions, artifacts
  web/                       FastAPI routes, static assets, local launcher
  backends/                  existing pose adapters
  pose_analyzer.py           existing scoring logic
run.py                       existing CLI adapter
compare.py                   existing comparison CLI
```

```mermaid
flowchart LR
    UI[Browser UI] -->|same origin HTTP| API[FastAPI]
    CLI[CLI adapter] --> ENGINE[Analysis engine]
    API --> STORE[SQLite and managed files]
    API --> QUEUE[Persistent jobs]
    QUEUE --> WORKER[Supervised Python worker]
    WORKER --> ENGINE
    ENGINE --> MODEL[Pose backends]
    WORKER --> STORE
    API -->|read-only results and range media| UI
```

The CLI need not run through HTTP. Both adapters invoke common engine contracts. For migration, legacy CLI rendering remains available until parity is verified.

## Engine boundary (WEB-A02)

Define typed, serializable requests and results rather than parse console logs or monkeypatch imported configuration constants. A request carries source identity, requested backend/device, processing mode, target strategy, effective visibility thresholds, model/checkpoint identifiers, inference options, and destination controlled by the caller. Configuration is resolved once per run and immutable. GUI application preferences are separate from run options and render preferences; editing them never mutates an existing analysis. Explicit request values override validated application defaults; the legacy CLI retains its current environment rules. Capture both requested and resolved device/model. No global environment mutation between jobs.

The engine emits structured stage/progress and per-frame records and returns a structured outcome; it accepts cooperative cancellation at bounded safe checkpoints. It must not call `cv2.imshow`, `waitKey`, or write to shared global stdout/stderr as its only status interface in Web mode. Existing process-wide stderr suppression must be isolated to the worker and diagnostic logs must remain useful. Resource release (capture, writer, model, temporary files) must occur for success, errors and cancellation.

## Capability and mode matrix (WEB-A03)

| Input / mode | YOLO26 / YOLO11 | SAM3D | RTMW3D |
| --- | --- | --- | --- |
| Video standard | Eligible on supported resolved devices | CUDA + source + authorized weights | Not a runtime engine |
| Video fast | Eligible; display actual target-scan behavior | Disabled in Web v1 pending #16 or a separately accepted constrained contract | Not eligible |
| Still image | Largest detected person; no video target mode | Same, with CUDA prerequisites | Not eligible |
| High precision | Disabled; placeholder #4 | Disabled | Not eligible |
| Model comparison | Separate comparison CLI remains available | Same prerequisites | Comparison only |

Expose the backend's capability and unavailable reason; unsupported combinations return a validation error before enqueuing. No silent switch of a user-selected backend. In Web mode explicit unavailable device selections fail with guidance; auto selection may select an available supported device and must disclose it. Legacy CLI device fallback remains unchanged.

For video, target selection must not depend on review zoom. Preserve longest-track tie-break semantics from [video-processing.md](../video-processing.md) for the standard path; maintain sticky largest-track selection rather than inventing a per-frame largest-person contract for standard mode. Fast-mode target association requires a separate explicit regression contract for longest and largest (including pre-scan and missing-target behavior). A target cannot be silently replaced by an unrelated person; absence is recorded. Resolve [#15](https://github.com/kmch4n/SkiSense/issues/15) before enabling affected Web modes. [#16](https://github.com/kmch4n/SkiSense/issues/16) and [#4](https://github.com/kmch4n/SkiSense/issues/4) are not closed by hiding options.

## Job protocol (WEB-A04)

Durable states: `queued -> running -> succeeded | failed | cancelled`; queued cancellation goes directly to cancelled. A running cancel request sets a persisted `cancel_requested` flag; the UI shows cancelling until the worker acknowledges cleanup. Terminal states are immutable; retry creates a new job with an explicit link to the previous one. Stage values for analysis: preparing, scanning (conditional), inferring, finalizing; export: preparing, rendering, finalizing. Stage-local processed/total counts are monotonic when known; unknown total is indeterminate. Do not fabricate an overall percentage or ETA. Progress events carry a persisted monotonic revision; reads are authoritative. Bounded log retention avoids unbounded writes.

A transactional claim and single-instance workspace lock prevent duplicate execution across server restarts. Persist state before acknowledging submission, use heartbeat/worker identity, and reconcile a dead worker's running jobs as failed with WORKER_INTERRUPTED after exclusive ownership is established; never auto-requeue partially executed jobs. A live worker cannot be replaced based only on a stale timestamp. Recover queued jobs in submission order. Graceful service shutdown requests cancellation and waits for cleanup; abnormal shutdown is reconciled on restart. Browser disconnection is not cancellation. Cancellation and final success race through one atomic terminal transition: if cancellation was accepted before publication, no success; otherwise cancellation returns the already terminal state. Final success requires validated artifacts and committed metadata (see data contract). Use a job-scoped staging directory and quarantine orphaned files on recovery.

## HTTP surface (WEB-A05)

Prefix `/api/v1`. JSON unless stated. IDs are opaque server-issued UUIDs, not file paths. Times are UTC RFC 3339 strings; frame timestamps use integer microseconds. Return appropriate 2xx, 4xx or 5xx status and stable application codes; do not expose Python traces or arbitrary OS paths in responses. Validate all request fields, reject unknown fields, and apply bounded pagination (default 50, max 200). Return request_id in errors/logs. Use a typed error envelope:
```json
{"error":{"code":"MODEL_UNAVAILABLE","message":"Selected model is not available.","retryable":false,"request_id":"opaque-id","details":{}}}
```

| Method and path | Contract |
| --- | --- |
| GET /health | Process readiness and API/schema versions; no model initialization. |
| GET /capabilities | Backend/device eligibility, model readiness, media limits, supported modes, defaults and export formats. |
| POST /assets | Multipart single file + client request ID; stream to bounded staging; 201 only after validation and registration; 413 limit, 415 unsupported, 422 corrupt. |
| GET /assets | Cursor-paginated library with run summaries. |
| GET /assets/{id} | Metadata and available media, never absolute paths. |
| PATCH /assets/{id} | Update display name only. |
| DELETE /assets/{id} | 409 while active jobs reference asset or dependent runs; inactive dependencies require explicit cascade=true. |
| POST /analyses | asset_id, validated run config and client request ID; 202 with run_id/job_id and resolved request snapshot. |
| GET /analyses/{id} | Run status, effective configuration, provenance, capabilities and completed manifest if present. |
| GET /analyses/{id}/frames | Bounded exact frame window by start_index/limit; no unbounded full-result payload. |
| GET /analyses/{id}/frames/{frame_index}/image | Exact decoded oriented frame image; require succeeded run, validate index, bounded decode; no inference. |
| GET /analyses/{id}/timeline | Bounded time range and requested point budget; extrema/missing spans preserved; never used for exact per-frame values. |
| DELETE /analyses/{id} | 409 while active or dependent export job is active; otherwise delete run and its exports, not asset. |
| GET /jobs | Cursor-paginated states, including queued/running jobs. |
| GET /jobs/{id} | Latest durable state, revision, stage, counts, sanitized error, timestamps and result ID. |
| POST /jobs/{id}/cancel | Idempotent cancellation request; returns current job state. |
| POST /jobs/{id}/retry | New job if failed/cancelled and source/options still valid; same request deduplication policy. |
| POST /analyses/{id}/exports | 202; validated render settings, frame or video selection, format, client request ID. No inference. |
| GET /media/{artifact_id} | Authorized registered immutable media, byte ranges, Content-Type, Content-Length; 206/416 as appropriate. |
| GET /artifacts/{artifact_id}/download | Validated file only; safe Content-Disposition filename. |

Mutating create/retry requests use client-generated idempotency keys scoped to operation and a canonical payload fingerprint; return original result for an exact retry, 409 for different payload with the same key. Import deduplication includes streamed content digest. Specify retention of idempotency records with the owning resource; deleted keys are not reused automatically. On HTTP timeout the UI must reconcile rather than blindly create another job. Initial client polls active jobs with bounded backoff (normally about one second) and resumes after reconnect; SSE is an optional optimization, not a correctness dependency. Frame/timeline reads require succeeded analysis, otherwise 409. OpenAPI schemas must be defined and contract-tested before route implementation; this table is not a substitute for exact field schemas.

## Error and security boundaries (WEB-A06)

Codes include INVALID_REQUEST, UNSUPPORTED_MEDIA, CORRUPT_MEDIA, LIMIT_EXCEEDED, MODEL_UNAVAILABLE, DEVICE_UNAVAILABLE, OUT_OF_MEMORY, ENCODER_UNAVAILABLE, STORAGE_FULL, WORKER_INTERRUPTED, CONFLICT and INTERNAL_ERROR. No automatic model fallback or retry loop on OOM. Distinguish no person/no pose (valid analysis outcome) from infrastructure failure. Keep detailed local diagnostics with job ID, not raw access tokens or unrestricted paths in UI.

Bind only to 127.0.0.1 by default (do not expose 0.0.0.0). Single-origin production; no permissive CORS, no remote CDN/assets. Validate Host against the chosen loopback host and port, reject foreign Origin for unsafe requests, use a per-launch unguessable bootstrap token exchanged for a same-origin HttpOnly SameSite=Strict session plus CSRF protection for writes; require authorization on media and reads too. Validate Origin/Host and credentials even on loopback: malicious websites and DNS rebinding are realistic. Deliver the bootstrap token through a launcher-controlled browser URL fragment (not an HTTP query); exchange it once via a same-origin POST, remove the fragment from browser history immediately, and provide a local re-bootstrap flow for a new session. Do not log or retain the token. Never use query credentials for ordinary media URLs; avoid token logging/referrers. No arbitrary paths, shell commands or URL imports from the browser. Stream with size/time/resource limits, identify media by decoding/probing not extension alone, never interpolate filenames into shell commands, reject symlink/path escape and use opaque storage IDs. Prevent uploaded HTML/SVG from being served as executable content. Use CSP and nosniff, no secrets in client bundles. Logs are local; no telemetry. Treat the workstation OS user as trusted; local malware and multi-user isolation are out of scope.

Exact limits (bytes, duration, pixel count, frame count, concurrent imports, storage quota and timeouts) must be chosen from the media/GPU spike, exposed by capabilities and tested at boundaries before release; no unlimited defaults. Untrusted media decoding runs under bounded resources. Public remote binding requires a new threat model and explicit user authorization, not a configuration toggle.
