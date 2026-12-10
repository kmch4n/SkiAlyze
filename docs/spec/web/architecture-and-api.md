# Local Web architecture and service contract

**Status: Proposed (to-be) for the broader release; first Windows alpha Accepted (to-be) in [its implementation contract](alpha-implementation-contract.md).** The alpha HTTP and database contracts are [machine-readable](alpha-openapi.yaml) and [versioned](alpha-schema.sql). See [product.md](product.md) and the [observed system](../system-overview.md).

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
src/skialyze/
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
    API --> STORE[SQLite and published files]
    API --> QUEUE[Persistent jobs]
    QUEUE --> WORKER[Supervised Python worker]
    WORKER --> ENGINE
    ENGINE --> MODEL[Pose backends]
    WORKER --> STAGING[Job-scoped staging files]
    WORKER -->|structured IPC| API
    STAGING -->|supervisor validates and publishes| STORE
    API -->|read-only results and range media| UI
```

The CLI need not run through HTTP. Both adapters invoke common engine contracts. For migration, legacy CLI rendering remains available until parity is verified.

## Engine boundary (WEB-A02)

Define typed, serializable requests and results rather than parse console logs or monkeypatch imported configuration constants. A request carries source identity, requested backend/device, processing mode, target strategy, effective visibility thresholds, model/checkpoint identifiers, inference options, and destination controlled by the caller. Configuration is resolved once per run and immutable. GUI application preferences are separate from run options and render preferences; editing them never mutates an existing analysis. Explicit request values override validated application defaults; the legacy CLI retains its current environment rules. Capture both requested and resolved device/model. No global environment mutation between jobs.

The engine emits structured stage/progress and per-frame records and returns a structured outcome; it accepts cooperative cancellation at bounded safe checkpoints. Stage 2 must expose pose inference separately from legacy scoring: the pose-only Web path returns landmarks, topology, target/ROI boxes and geometric centers without calling `analyze_ski_pose()`. The existing CLI `estimate()` behavior remains behind its adapter until a separately accepted compatibility change. A mock regression test must assert that a pose-only run never invokes the scoring function and never persists a numeric angle or score. The engine must not call `cv2.imshow`, `waitKey`, or write to shared global stdout/stderr as its only status interface in Web mode. Existing process-wide stderr suppression must be isolated to the worker and diagnostic logs must remain useful. Resource release (capture, writer, model, temporary files) must occur for success, errors and cancellation.

## Capability and mode matrix (WEB-A03)

| Input / mode | YOLO26 / YOLO11 | SAM3D | RTMW3D |
| --- | --- | --- | --- |
| Video standard | Eligible on supported resolved devices; only YOLO26 in the first alpha | CUDA + source + authorized weights; later slice | Not a runtime engine |
| Video fast | Later slice after target-scan regression evidence | Disabled in Web v1 pending #16 or a separately accepted constrained contract | Not eligible |
| Still image | Later release slice; largest detected person, no video target mode | Later slice with CUDA prerequisites | Not eligible |
| High precision | Disabled; placeholder #4 | Disabled | Not eligible |
| Model comparison | Separate comparison CLI remains available | Same prerequisites | Comparison only |

Expose the backend's capability and unavailable reason; unsupported combinations return a validation error before enqueuing. No silent switch of a user-selected backend. In Web mode explicit unavailable device selections fail with guidance; auto selection may select an available supported device and must disclose it. Legacy CLI device fallback remains unchanged.

For video, target selection must not depend on review zoom. The first alpha uses standard YOLO26 video with the `longest` pre-scan and its tie-break semantics from [video-processing.md](../video-processing.md); no eligible track means no automatic fallback to `largest` in Web mode, unlike the observed CLI fallback. Store the selected run-scoped track ID and selection method. A frame without that track has no target pose or score; if the same pre-scan track returns, resume it and record the gap. If its ID expires or cannot be associated again, do not assign a new ID to the same person by spatial guesswork. Later `largest` support must be sticky to its selected track ID under the same loss rule rather than choosing a new largest person each frame. Target changes require the separately specified manual-selection feature; rerunning identical automatic settings does not offer a target choice. More than one detected person anywhere in the clip flags the run as requiring target verification, including when the automatic selection is stable. Fast-mode target association requires a separate regression contract for longest and largest (including pre-scan and missing-target behavior). Merged [#15](https://github.com/kmch4n/SkiAlyze/issues/15) decouples current CLI target selection from zoom but does not test this new Web no-fallback rule. [#16](https://github.com/kmch4n/SkiAlyze/issues/16) and [#4](https://github.com/kmch4n/SkiAlyze/issues/4) are not closed by hiding options.

## Job protocol (WEB-A04)

Durable states: `queued -> running -> succeeded | failed | cancelled`; queued cancellation goes directly to cancelled. A running cancel request sets a persisted `cancel_requested` flag; the UI shows cancelling until the worker acknowledges cleanup. Terminal states are immutable; retry creates a new job with an explicit link to the previous one. Stage values for analysis: preparing, scanning (conditional), inferring, finalizing; export: preparing, rendering, finalizing. Stage-local processed/total counts are monotonic when known; unknown total is indeterminate. Do not fabricate an overall percentage or ETA. Progress events carry a persisted monotonic revision; reads are authoritative. Bounded log retention avoids unbounded writes.

A transactional claim and single-instance workspace lock prevent duplicate execution across server restarts. Persist state before acknowledging submission, use heartbeat/worker identity, and reconcile a dead worker's running jobs as failed with WORKER_INTERRUPTED after exclusive ownership is established; never auto-requeue partially executed jobs. A live worker cannot be replaced based only on a stale timestamp. Recover queued jobs in submission order. Graceful service shutdown requests cancellation and waits for cleanup; abnormal shutdown is reconciled on restart. Browser disconnection is not cancellation. Cancellation and final success race through one atomic terminal transition: if cancellation was accepted before publication, no success; otherwise cancellation returns the already terminal state. Final success requires validated artifacts and committed metadata (see data contract). Use a job-scoped staging directory and quarantine orphaned files on recovery.

The service supervisor is the sole owner of SQLite writes, job state transitions, progress revisions, and publication of validated artifacts. The worker receives an immutable request over a structured IPC boundary, writes only to its job-scoped staging directory, and reports progress, cancellation acknowledgement, and a structured result over IPC. It never opens the metadata database or moves files into published locations. The supervisor validates the worker result and staged artifacts before the atomic terminal transition. A broken IPC channel is a worker failure, not a successful analysis.

## HTTP surface (WEB-A05)

Prefix `/api/v1` except for the minimal `GET /health`. Paths in the table omit that prefix. JSON unless stated. IDs are opaque server-issued UUIDs, not file paths. Times are UTC RFC 3339 strings; frame timestamps use integer microseconds. Return appropriate 2xx, 4xx or 5xx status and stable application codes; do not expose Python traces or arbitrary OS paths in responses. Validate all request fields, reject unknown fields, and apply bounded pagination (default 50, max 200). Return request_id in errors/logs. Use a typed error envelope:
```json
{"error":{"code":"MODEL_UNAVAILABLE","message":"Selected model is not available.","retryable":false,"request_id":"opaque-id","details":{}}}
```

| Method and path | Contract |
| --- | --- |
| GET /health | Unauthenticated minimal process readiness and API/schema versions only; no paths, model availability or user data, and no model initialization. |
| POST /session/bootstrap | Exchange one single-use launcher token for a host-only HttpOnly SameSite=Strict session; no pre-existing session or CSRF token required, but validate token, Host and Origin. |
| GET /session | Return authenticated session state and its CSRF token for the in-memory UI client, including after reload. |
| POST /session/logout | Invalidate the session; require its CSRF token. |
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

For the first alpha, the analysis submission body fixes `asset_id`, `backend: "yolo26"`, `mode: "standard"`, `target_mode: "longest"`, and `device: "auto" | "cpu" | "cuda"`; unsupported values fail before queuing. The UI does not expose threshold or checkpoint editing. The Web `longest_min_height_ratio` is fixed at `0.05`, independent of CLI `.env`, and appears in capabilities, effective request and manifest; no eligible track produces no target, never CLI fallback. The Web frame map excludes all coasting predictions; CLI [#37](https://github.com/kmch4n/SkiAlyze/issues/37) now permits a bounded coasting grace, so this remains a distinct Web rule. The service snapshots effective values and resolved model/device in the run manifest. [The accepted OpenAPI contract](alpha-openapi.yaml) fixes exact fields, nullability, status codes and the implemented route subset; the broader table above remains Proposed for later slices. In particular, alpha does not implement rename/general delete/retry/timeline/export/download routes; limited unused/invalid import cleanup is defined separately. The same operation/key/payload returns the original result and a changed payload returns 409. The exact-frame endpoint returns the persisted JPEG for the requested index, never a neighboring frame.

## Error and security boundaries (WEB-A06)

Codes include INVALID_REQUEST, UNSUPPORTED_MEDIA, CORRUPT_MEDIA, LIMIT_EXCEEDED, MODEL_UNAVAILABLE, DEVICE_UNAVAILABLE, OUT_OF_MEMORY, ENCODER_UNAVAILABLE, STORAGE_FULL, WORKER_INTERRUPTED, MEDIA_TIMEOUT, CONFLICT and INTERNAL_ERROR. No automatic model fallback or retry loop on OOM. Distinguish no person/no pose (valid analysis outcome) from infrastructure failure. Keep detailed local diagnostics with job ID, not raw access tokens or unrestricted paths in UI.

Bind only to 127.0.0.1 by default (do not expose 0.0.0.0). Single-origin production; no permissive CORS, no remote CDN/assets. Validate Host against the chosen loopback host and port and reject foreign Origin for unsafe requests. The launcher generates an unguessable, single-use bootstrap token that expires after five minutes; the issuer retains it in process memory only until exchange or expiry, never in logs, SQLite, or persistent files. Deliver it through a launcher-controlled browser URL fragment (not an HTTP query); the UI exchanges it once by same-origin POST and removes the fragment from browser history immediately. The bootstrap POST is the sole unauthenticated write exception and validates token, Host and Origin before issuing a host-only HttpOnly SameSite=Strict session. The session and its CSRF token expire on service restart or after 12 hours of inactivity; the UI retrieves the CSRF token through authenticated `GET /session` and holds it in memory, not localStorage. Every other API read, media request and write requires the session; every other unsafe request also requires the CSRF token. Provide a launcher-based re-bootstrap flow. Validate Origin/Host and credentials even on loopback: malicious websites and DNS rebinding are realistic. Never use query credentials for ordinary media URLs; avoid token logging/referrers. No arbitrary paths, shell commands or URL imports from the browser. Stream with size/time/resource limits, identify media by decoding/probing not extension alone, never interpolate filenames into shell commands, reject symlink/path escape and use opaque storage IDs. Prevent uploaded HTML/SVG from being served as executable content. Use CSP and nosniff, no secrets in client bundles. Logs are local; no telemetry. Treat the workstation OS user as trusted; local malware and multi-user isolation are out of scope.

Exact limits (bytes, duration, pixel count, frame count, concurrent imports, storage quota and timeouts) must be chosen from the media/GPU spike, exposed by capabilities and tested at boundaries before release; no unlimited defaults. Untrusted media decoding runs under bounded resources. Public remote binding requires a new threat model and explicit user authorization, not a configuration toggle.
