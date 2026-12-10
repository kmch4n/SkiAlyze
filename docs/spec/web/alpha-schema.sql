-- SkiAlyze single-user Windows alpha workspace schema, version 1.
-- Open only after acquiring the workspace's exclusive supervisor lock.
-- The worker must not open this database. Application code must reject any
-- PRAGMA user_version greater than 1 rather than trying a downgrade.
-- Timestamps are UTC RFC 3339 strings; digests are lowercase SHA-256 hex.
-- Validate JSON fields against alpha-openapi.yaml before writing.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

BEGIN IMMEDIATE;

CREATE TABLE assets (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL CHECK (length(display_name) BETWEEN 1 AND 255),
    original_filename TEXT NOT NULL CHECK (length(original_filename) BETWEEN 1 AND 255),
    source_relpath TEXT NOT NULL UNIQUE,
    source_sha256 TEXT NOT NULL CHECK (length(source_sha256) = 64),
    byte_length INTEGER NOT NULL CHECK (byte_length > 0),
    container TEXT NOT NULL,
    video_codec TEXT NOT NULL,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    duration_us INTEGER NOT NULL CHECK (duration_us > 0),
    validation_state TEXT NOT NULL DEFAULT 'probe_validated'
        CHECK (validation_state IN ('probe_validated', 'fully_validated', 'invalid')),
    invalid_code TEXT,
    invalid_message TEXT,
    invalid_retryable INTEGER CHECK (
        invalid_retryable IS NULL OR invalid_retryable IN (0, 1)
    ),
    created_at TEXT NOT NULL,
    deleted_at TEXT,
    CHECK (
        (validation_state = 'invalid') =
        (invalid_code IS NOT NULL AND invalid_message IS NOT NULL
            AND invalid_retryable IS NOT NULL)
    )
);

CREATE INDEX assets_created_desc ON assets (deleted_at, created_at DESC, id DESC);

CREATE TABLE media_preparations (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    policy_version TEXT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK (length(source_sha256) = 64),
    source_width INTEGER NOT NULL CHECK (source_width > 0),
    source_height INTEGER NOT NULL CHECK (source_height > 0),
    canonical_width INTEGER NOT NULL CHECK (canonical_width > 0),
    canonical_height INTEGER NOT NULL CHECK (canonical_height > 0),
    scale_filter TEXT NOT NULL,
    frame_map_relpath TEXT NOT NULL UNIQUE,
    frame_map_sha256 TEXT NOT NULL CHECK (length(frame_map_sha256) = 64),
    exact_frames_relpath TEXT NOT NULL UNIQUE,
    frame_count INTEGER NOT NULL CHECK (frame_count > 0),
    duration_us INTEGER NOT NULL CHECK (duration_us > 0),
    created_at TEXT NOT NULL,
    -- Reuse within one asset only; equal source digests on distinct assets do
    -- not share preparation directories or ownership.
    UNIQUE (asset_id, policy_version)
);

CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    preparation_id TEXT REFERENCES media_preparations(id) ON DELETE RESTRICT,
    request_json TEXT NOT NULL,
    request_sha256 TEXT NOT NULL CHECK (length(request_sha256) = 64),
    effective_request_json TEXT NOT NULL,
    backend TEXT NOT NULL CHECK (backend = 'yolo26'),
    model_id TEXT NOT NULL,
    model_sha256 TEXT CHECK (model_sha256 IS NULL OR length(model_sha256) = 64),
    resolved_device TEXT NOT NULL CHECK (resolved_device IN ('cpu', 'cuda')),
    selected_track_id INTEGER,
    multiple_people_detected INTEGER NOT NULL DEFAULT 0
        CHECK (multiple_people_detected IN (0, 1)),
    manifest_artifact_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (manifest_artifact_id) REFERENCES artifacts(id)
        DEFERRABLE INITIALLY DEFERRED
);

CREATE INDEX runs_asset_created_desc ON runs (asset_id, created_at DESC, id DESC);

CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE REFERENCES runs(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL CHECK (kind = 'analysis'),
    state TEXT NOT NULL CHECK (
        state IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
    ),
    stage TEXT CHECK (
        stage IS NULL OR stage IN (
            'preparing', 'scanning', 'inferring', 'finalizing'
        )
    ),
    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
    processed INTEGER NOT NULL DEFAULT 0 CHECK (processed >= 0),
    total INTEGER CHECK (total IS NULL OR total >= 0),
    cancel_requested INTEGER NOT NULL DEFAULT 0
        CHECK (cancel_requested IN (0, 1)),
    worker_id TEXT,
    heartbeat_at TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    CHECK (total IS NULL OR processed <= total),
    CHECK (state <> 'queued' OR (stage IS NULL AND started_at IS NULL)),
    CHECK (state NOT IN ('succeeded', 'failed', 'cancelled')
        OR finished_at IS NOT NULL),
    CHECK (state <> 'failed' OR error_code IS NOT NULL)
);

CREATE INDEX jobs_state_created ON jobs (state, created_at, id);
CREATE INDEX jobs_created_desc ON jobs (created_at DESC, id DESC);

CREATE TRIGGER jobs_terminal_immutable
BEFORE UPDATE ON jobs
WHEN OLD.state IN ('succeeded', 'failed', 'cancelled')
BEGIN
    SELECT RAISE(ABORT, 'terminal job is immutable');
END;

CREATE TRIGGER jobs_success_requires_manifest
BEFORE UPDATE OF state ON jobs
WHEN NEW.state = 'succeeded' AND (
    SELECT manifest_artifact_id IS NULL OR preparation_id IS NULL
        OR model_sha256 IS NULL FROM runs WHERE id = NEW.run_id
)
BEGIN
    SELECT RAISE(ABORT, 'succeeded job requires preparation, model digest and manifest');
END;

CREATE TABLE artifacts (
    id TEXT PRIMARY KEY,
    asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
    preparation_id TEXT REFERENCES media_preparations(id) ON DELETE RESTRICT,
    run_id TEXT REFERENCES runs(id) ON DELETE RESTRICT,
    kind TEXT NOT NULL CHECK (
        kind IN ('source_video', 'playback_video', 'frame_map',
                 'frame_records', 'frame_index', 'manifest')
    ),
    mime_type TEXT NOT NULL,
    relpath TEXT NOT NULL UNIQUE,
    byte_length INTEGER NOT NULL CHECK (byte_length > 0),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    created_at TEXT NOT NULL,
    CHECK (
        (asset_id IS NOT NULL) + (preparation_id IS NOT NULL)
            + (run_id IS NOT NULL) = 1
    )
);

CREATE INDEX artifacts_asset ON artifacts (asset_id);
CREATE INDEX artifacts_preparation ON artifacts (preparation_id);
CREATE INDEX artifacts_run ON artifacts (run_id);

CREATE TABLE idempotency (
    operation TEXT NOT NULL CHECK (operation IN ('import_asset', 'create_analysis')),
    key TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64),
    response_json TEXT NOT NULL,
    status_code INTEGER NOT NULL CHECK (status_code IN (201, 202)),
    resource_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (operation, key)
);

PRAGMA user_version = 1;
COMMIT;

-- Publication invariant (enforced by the supervisor in one transaction):
-- only after validating and renaming all job-scoped staged files may it
-- insert their artifact rows, set runs.preparation_id/manifest_artifact_id,
-- and transition jobs.state to succeeded. Reconcile any unreferenced final
-- files after crash; never expose them through API. No filesystem operation
-- is globally atomic with a SQLite commit.
--
-- The original source video is registered as a source_video artifact owned
-- by the asset and served for ordinary playback. The frame map belongs to
-- the preparation and contains the ordered PTS, canonical dimensions, and
-- exact JPEG relative path and SHA-256 for every frame. exact_frames_relpath
-- names its immutable directory; never infer a frame path from client input.
-- Frame records, index, and manifest belong to the run. No mutable file is
-- published as an artifact.
-- Run status is derived from its one job, never duplicated in runs.
-- Import only probes and creates a probe_validated asset. A successful full
-- decode/preparation changes it to fully_validated; a late decode failure
-- changes it to invalid with sanitized reason and leaves a failed job but no
-- preparation. Limited cleanup sets deleted_at only for probe_validated
-- assets with no jobs, or invalid assets with only failed/cancelled jobs.
-- Active or succeeded dependent jobs prevent cleanup. Library reads exclude tombstones;
-- media reads reject them. Delete source artifacts and bytes idempotently,
-- including after a crash. Keep failed job rows and idempotency tombstones.
