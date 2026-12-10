# Project identity and rename contract (ID-01)

**Status:** Accepted and implemented, 2026-12-10; verified by the CPU/mock and documentation checks in [ID-01](verification-matrix.md). **Observed before implementation:** the GitHub repository was already `kmch4n/SkiAlyze`, while the code still used `src.skisense`, `SKISENSE_`, `SkiSenseError`, and old product copy. The Web workspace and API are specified but not yet implemented.

## Identity and scope

The product is **SkiAlyze** (Ski + AI + analyze). The project was formerly called **SkiSense**; the rename distinguishes it from similarly named projects and does not assert a trademark finding. The canonical GitHub URL is `https://github.com/kmch4n/SkiAlyze`.

The existing local checkout may retain the `SkiSense` directory name so Codex and Claude Code can still discover sessions associated with that working directory. This local path is not a programmatic or published product identifier and can be moved later under a separate session-continuity plan.

Current user documentation is English-only: `README.md` is the single introduction and links to the English engineering and operational guides. `README_ja.md` and its current links were removed. Existing Japanese historical or operational documents remain in the repository but are not current introductions and were outside this translation task.

## Programmatic and configuration names

- `src.skisense` was renamed to `src.skialyze`, including all submodules and internal imports. `SkiSenseError` became `SkiAlyzeError`; subclass behavior and CLI exit codes are unchanged. No Python import alias is added: callers must update their imports. The repository has no package distribution manifest, but the import surface is public and this is a documented breaking change.
- Every `SKISENSE_*` setting was renamed to `SKIALYZE_*` without changing its default, type, bounds, parse order, runtime effect, or CLI override. The example `.env`, CLI help, error hints, diagnostics, CI, and active specifications show the new names.
- Migration: an old `SKISENSE_*` key remains accepted for the corresponding setting when its new key is unset or blank. One deprecation warning per used old setting is appended to `CONFIG_WARNINGS`. If both are nonblank, the new key wins even if its value is invalid; parsing follows the existing default/error rules and the old key is ignored. Process environment still overrides `.env` for the same exact key, as provided by `python-dotenv`; namespace precedence is applied after dotenv loading. Import remains silent and logs warnings only when a run starts. Old-key support has no automatic expiration in this rename; removing it requires a separate accepted compatibility change.
- `SKIALYZE_POSE_BACKEND` uses the existing invalid-backend behavior: `POSE_BACKEND_ERROR` preserves the selected key's name, the stored default remains `yolo26`, and a run without an explicit backend raises `ConfigurationError` before input/model loading. A valid explicit backend bypasses that error. Comparison still uses explicit models.

## Outputs and future Web contract

`run.py`, `compare.py`, argument names, model choices, scores, coordinate systems, tracking, performance modes, generated media filenames, and `results.json` keys/values remain unchanged. Only product text in the comparison HTML title and heading changes. The rename requires no new checkpoint or model inference.

The not-yet-implemented Web alpha contract uses `%LOCALAPPDATA%\SkiAlyze` as its future workspace root and `skialyze_session` as its session cookie. No Web storage or server implementation exists at this baseline, and neither `%LOCALAPPDATA%\SkiSense` nor `%LOCALAPPDATA%\SkiAlyze` was found on the reference host on 2026-12-10. If an old workspace is later found, its data requires an explicit migration plan before the new root is used; it must not be hidden by silently creating an empty new workspace. SQLite v1 tables and API DTO field names remain otherwise unchanged.

## Acceptance and evidence

1. New-only, old-only, both, blank-new, invalid-new, and `.env`/process environment combinations produce the specified values, warnings, and backend error behavior for every setting type.
2. `src.skialyze` retains lightweight lazy exports; the CLIs catch `SkiAlyzeError` and preserve exit codes. Old Python imports are not promised to work.
3. Normal/fast video, still-image, comparison, all backends, zoom and target modes retain their existing behavior and output schema. Deterministic unit/mock tests and import smoke tests establish the rename's namespace and orchestration behavior, not model or skiing-form accuracy.
4. README links and documented commands resolve, the Web contracts agree on the new workspace/cookie/product text, and active references to the old name remain only in migration or historical context.
5. Run the full unittest suite, compile check, Markdown link and traceability tests; record exact results and any real-model runs not performed in `verification-matrix.md`.
