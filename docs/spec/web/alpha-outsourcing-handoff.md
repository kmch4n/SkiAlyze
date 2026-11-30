# Windows alpha outsourcing handoff

**Status: Accepted (to-be) for the first commissioned GUI deliverable.** This document fixes the contract boundary for an external implementer. It does not mark Web behavior implemented or verified. The source baseline for this handoff is `main@f252860` (2026-11-30); inspect current main and reconcile any later Issue fix before changing behavior.

## Contract authority and deliverable

Deliver **one locally usable Windows browser alpha**, not the broader P01–P07 release. The mandatory normative set is [WEB-ALPHA-01–06](alpha-implementation-contract.md), [OpenAPI 3.1](alpha-openapi.yaml), [SQLite v1](alpha-schema.sql), the [alpha UI contract](alpha-ui-contract.md), and the ordered [implementation plan](alpha-implementation-plan.md). The [change protocol](../change-protocol.md) governs every modification. General [product](product.md), [architecture](architecture-and-api.md), [media](analysis-data-and-media.md), [review](review-workspace.md), and [delivery](delivery-and-verification.md) documents supply context only where the alpha contract expressly adopts them. A broader Proposed clause cannot add an alpha feature or override an alpha-specific rule.

The accepted result has four routes: Library, Import/Configure, Jobs, and Review. It imports one eligible H.264/AAC-or-silent MP4 per request; submits durable YOLO26 standard/`longest` analysis; persists exact-frame JPEG/pose records; supports ordinary original-video playback and paused exact-frame geometry review; survives browser close and service restart; and starts from Windows shortcuts after setup. The alpha has no numeric score/angle, still image, alternate backend, fast/high mode, live overlay, timeline, export, rename, general deletion, manual target choice or cloud service. The narrow invalid/unused asset cleanup in the alpha contract is included. Do not implement hidden or partial versions of excluded controls or routes.

This milestone is **complete** only when each WEB-ALPHA-01–06 requirement passes its documented deterministic tests, the full CLI regression suite passes, and the reference Windows PC checks in [Task 6](alpha-implementation-plan.md#task-6-reference-host-acceptance-and-handoff) are recorded. A functional page or green static CI alone is not completion. The owner accepts the resulting user workflow after seeing the real Windows run and the evidence report; no scientific skiing-form accuracy claim is part of this milestone.

## Implementation decisions and stop conditions

| Topic | Fixed instruction |
| --- | --- |
| Scope | Implement only the accepted alpha. The broader release remains a separate procurement milestone with separate accepted, versioned contracts. |
| Compatibility | Preserve existing CLI entry points, options, source-size output and scoring behavior; independently accepted Issue fixes on main take precedence after regression review. |
| Media | Use the alpha input limits, FFmpeg/PTS/JPEG policy and reject unsupported inputs. Do not silently add a proxy, transcode, rotation support or audio removal. |
| Identity | Use only the selected `longest` track and Web no-fallback/no-coasting rules. Never substitute another visible person to fill a missing interval. |
| Data | Store canonical preparation-pixel geometry and null numeric scoring fields; follow OpenAPI and SQLite exactly. Do not infer schema fields from illustrative broader-release prose. |
| Availability | Do not replace an unavailable model, device, encoder or browser with an unrequested alternative. Show the specified failure or setup action. |
| UI | Use the routes, controls, layout tokens, keyboard and empty/error states in the alpha UI contract. No optional controls or placeholder pages. |
| Dependencies | Pin resolved Python and frontend dependency versions in committed lockfiles; list license/source and tested Windows versions. A library or model swap that changes a public contract requires a spec revision first. |
| Deviations | If a fixture contradicts FFmpeg/browser behavior, a required library is unavailable, a security/performance gate fails, or the current code conflicts with the accepted contract, stop that affected task. Record exact input, command, environment, observed result and proposed contract change. Continue independent tasks only; never invent a fallback or label the failed gate Verified. |

Internal code organization may vary only where behavior, persistence, security, accessibility, performance limits and tests remain identical to this contract. The implementer may make routine coding choices; they do not decide product scope, media support, target identity, score meaning, output compatibility or acceptance criteria.

## Delivery package and review order

1. Submit the Task 1 media fixtures and measured policy evidence before any dependent decoder behavior. Keep private videos, weights, tokens and generated media out of Git.
2. Submit the accepted specification delta, failing acceptance tests, implementation, and verification evidence in that order for each task. Use focused PRs or reviewable commits rather than a single unreviewable rewrite.
3. Deliver pinned dependency/FFmpeg provenance, migration and rollback notes, source-based Windows setup/start/stop instructions, API/schema drift tests, frontend build and browser tests, security tests, and a dated reference-host report.
4. Record every WEB-ALPHA-01–06 result in [verification-matrix.md](../verification-matrix.md), distinguishing mock, Windows CPU, Windows CUDA, browser and real footage evidence. List any failed/unrun criterion; a criterion does not pass by being omitted.
5. Request review against current main, resolve conflicts from parallel Issue work, and merge only after the change protocol's gates pass. No production deployment, remote binding or general release is authorized by this handoff.

The later P01–P07 release is deliberately **not** in this outsourcing deliverable. Its current Proposed clauses, including scoring, timeline, export, still images, alternate backends and custom workspace paths, require separate versioned API/schema/UX contracts and evidence before another implementer can start them without product decisions.
