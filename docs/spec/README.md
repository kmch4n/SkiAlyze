# SkiAlyze: canonical engineering specifications

**Specification policy:** Accepted for all future repository changes.
**Implementation baseline:** `main@f95d68c2927de3fe8af5232fdd817f4d80a9380d` (inspected 2026-11-20).
**Rename overlay:** [ID-01](project-identity.md) updates current names as of 2026-12-10; the original baseline used the SkiSense name and `SKISENSE_` settings.
**Evidence level:** Source-inspected; not a claim of successful model execution or scientific validation.

## Read this first

These English documents are the authoritative **description of the current system**, the required **specification-first development process**, and explicitly labelled future product contracts. They are designed to let a developer or coding agent understand the project's architecture, behavior, contracts, dependencies, and known deviations without inspecting every source file. Source code remains the final evidence of what actually executes; any disagreement is a defect to reconcile, never permission to silently invent expected behavior.

| File | Responsibility |
| --- | --- |
| [system-overview.md](system-overview.md) | Product scope, architecture, component ownership, mode matrix, data flow |
| [project-identity.md](project-identity.md) | SkiAlyze name, compatibility migration, English introduction, and rename acceptance (ID-01) |
| [cli-and-configuration.md](cli-and-configuration.md) | CLI grammar, precedence, every configuration variable, device selection |
| [video-processing.md](video-processing.md) | Standard/fast video flows, tracking, target choice, per-frame state |
| [image-processing.md](image-processing.md) | Still-image path and differences from video |
| [pose-backends-and-data-contracts.md](pose-backends-and-data-contracts.md) | Backend factories, ROI/full-frame inference, landmark and topology contracts |
| [pose-scoring.md](pose-scoring.md) | Exact angle calculations, thresholds, missing data, score semantics |
| [zoom-and-rendering.md](zoom-and-rendering.md) | Zoom state machine, transforms, overlays and UI rendering |
| [mobile-video-and-centering.md](mobile-video-and-centering.md) | Accepted CLI portrait/strict-center contract and implementation evidence (merged in PR #44) |
| [sns-export.md](sns-export.md) | Accepted optional H.264/AAC portrait export contract and acceptance plan (SNS-03) |
| [portrait-default-and-score-retirement.md](portrait-default-and-score-retirement.md) | Accepted new portrait default and aggregate-score retirement (SNS-01/02); supersedes legacy defaults and score output when implemented |
| [mobile-video-implementation-plan.md](mobile-video-implementation-plan.md) | Ordered tests, implementation record and remaining acceptance work |
| [ski-trajectory.md](ski-trajectory.md) | Per-ski trails, lines, camera-motion segments and panoramas (`--ski-trajectory`) |
| [edge-angle.md](edge-angle.md) | Per-leg edge-angle indicator from the shin tilt, shown in the information panel |
| [model-comparison.md](model-comparison.md) | Comparison CLI, sampling, artifact/JSON schema, interpretation |
| [output-and-failure-semantics.md](output-and-failure-semantics.md) | Paths, generated artifacts, error paths and resource handling |
| [verification-matrix.md](verification-matrix.md) | Requirement identifiers, implementation owners, evidence and gaps |
| [change-protocol.md](change-protocol.md) | Binding document-first workflow, acceptance criteria and review requirements |

Read [system-overview.md](system-overview.md) for orientation; follow links into the relevant contract. To change behavior, begin at [change-protocol.md](change-protocol.md), **before editing code**.

## Web-first target design

The owner selected a local Web interface as the next product direction on 2026-11-29. The broader Web documents describe the proposed release at the source baseline `main@d3d2a32efdad9ac4b6f307392bdf8334c0e76d48`. The [Windows local alpha contract](web/alpha-implementation-contract.md) is the accepted first implementation slice and the [implementation plan](web/alpha-implementation-plan.md) is its handoff. These do not describe an implemented Web application. Evidence remains necessary for verification and release. See [staged contract acceptance](web/delivery-and-verification.md#contract-acceptance-by-implementation-slice).

| File | Responsibility |
| --- | --- |
| [web/product.md](web/product.md) | Product purpose, release scope, user workflow and non-goals |
| [web/architecture-and-api.md](web/architecture-and-api.md) | Shared engine, service, configuration, jobs, API and security |
| [web/analysis-data-and-media.md](web/analysis-data-and-media.md) | Workspace, provenance, per-frame data, timing, playback and export |
| [web/review-workspace.md](web/review-workspace.md) | Ski-specific UI, accessibility, visual hierarchy and interactions |
| [web/delivery-and-verification.md](web/delivery-and-verification.md) | Delivery stages, test IDs, risk spikes and release gates |
| [web/alpha-implementation-contract.md](web/alpha-implementation-contract.md) | Accepted first Windows alpha behavior and limits |
| [web/alpha-outsourcing-handoff.md](web/alpha-outsourcing-handoff.md) | Fixed scope, authority and acceptance package for the first external GUI implementation |
| [web/alpha-ui-contract.md](web/alpha-ui-contract.md) | Exact first-alpha routes, controls, visual tokens, responsive layout and UI checks |
| [web/alpha-openapi.yaml](web/alpha-openapi.yaml) | Exact alpha HTTP schema |
| [web/alpha-schema.sql](web/alpha-schema.sql) | Exact alpha SQLite v1 schema |
| [web/alpha-implementation-plan.md](web/alpha-implementation-plan.md) | Ordered coding tasks and acceptance checks for the implementation agent |

Existing observed contracts remain in place; the Web documents own the new target contracts until implementation reconciles the corresponding observed documents. Do not duplicate or silently supersede those contracts. For Web work, start with the product document, then read the relevant Web and existing engine specifications.

## Authority and status

The **change protocol is normative now**. The original engineering documents describe the **observed implementation baseline**, including current defects and limitations. The Web direction and first Windows alpha contract are accepted; broader Web release contracts remain proposed unless explicitly marked accepted. An observation is *not* automatically an approved target design. When behavior is to change, propose and accept the new requirement in these documents *first*, then write tests and implementation.

Use these labels precisely in Issues, specs, and PRs:

- **Observed (as-is):** justified by a cited source path and behavior inspection; runtime reproduction may be absent.
- **Proposed (to-be):** suggested future contract, not yet accepted.
- **Accepted (to-be):** approved contract, ready for implementation.
- **Implemented:** implementation is present, but this alone does not prove its correctness.
- **Verified:** accompanied by specific reproducible test or real-model evidence, with scope, environment, and result.
- **Known deviation:** current code does not meet the intended behavior; link to an Issue rather than rewriting history.
- **Retired:** a contract whose behavior was removed. Its verification-matrix row stays, marked `**Retired**` in the status column, so the ID is never reused, and no test may declare it ([change-protocol.md §6](change-protocol.md#6-test-lifecycle)).

This baseline was prepared from the tracked Python, tests, configuration, and documentation at the stated commit. It is not a runtime acceptance report. The historical 0–100 heuristic was not a validated skiing grade and is retired by [SNS-02](portrait-default-and-score-retirement.md). SAM 3D Body produces estimated monocular 3D joints, not ground-truth angles. Do not compare angle estimates across backends without defining a common measurement and calibration procedure.

## Scope and source of truth

- Contract and module ownership: this directory.
- Developer and AI-agent obligations: [AGENTS.md](../../AGENTS.md), which must point here.
- User quick start: [README.md](../../README.md). Existing Japanese historical and operational documents remain informational, not current introductions.
- Operational references: [pose_backends.md](../pose_backends.md), [pose_comparison.md](../pose_comparison.md), [sam3d_setup.md](../sam3d_setup.md).
- Historical rationale and research are informational rather than authoritative specifications.
- Actual run behavior and measurable accuracy require tests. The [verification matrix](verification-matrix.md) records the present evidence boundaries.

## Rules for maintaining this suite

1. Every feature, behavior, default, public schema, error contract or processing change starts with a **specification change**. Do not edit executable code first and backfill the spec afterward.
2. Make the proposed outcome, edge cases, compatibility implications and acceptance criteria explicit before implementing.
3. Update the relevant named specification(s), traceability matrix and tests in the same PR. Do not rely on a README-only change.
4. Keep definitions in **one canonical location**: link to them elsewhere rather than maintaining competing copies.
5. Write all files under `docs/spec/` in **English only**; do not recreate `*_ja.md` specification duplicates. Existing Japanese user-facing/history documents may remain, with links redirected here.
6. Mark unverified inference behavior, scoring validity, platform compatibility and performance as unverified. Never promote code inspection or Python compilation into evidence of model accuracy.
7. If an existing defect blocks the proposed change, link the Issue, specify its acceptance criteria and separate remediation from unrelated refactoring.

No semantic version of the scoring algorithm, validated pose-quality ranking, reproducible model benchmark, or production support guarantee is currently established. Do not infer one from the package's `__version__ = "1.0.0"`.
