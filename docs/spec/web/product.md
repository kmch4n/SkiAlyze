# SkiAlyze Web: product requirements

**Direction: Accepted** (owner selected Web-first, 2026-11-29).
**Broader release requirements: Proposed for review. First Windows alpha: Accepted (to-be) in [its implementation contract](alpha-implementation-contract.md) and [outsourcing handoff](alpha-outsourcing-handoff.md).** See [staged contract acceptance](delivery-and-verification.md#contract-acceptance-by-implementation-slice). No Web functionality exists at the inspected source baseline `main@f252860` (2026-11-30).

**Updated direction:** [SNS-01/02](../portrait-default-and-score-retirement.md) accepts portrait video as the CLI default and retires the unvalidated aggregate score. The broader proposed score, score timeline, and highest-score candidate requirements below are withdrawn; a future numeric aggregate requires a new accepted contract. The pose-only alpha remains score-free.

## Purpose

SkiAlyze is a local-first video review tool for technical skiing (kihon skiing). It helps skiers and coaches examine posture, identify frames worth discussing, and review joint-angle estimates alongside the original evidence. The footage, rather than a numerical grade, is the primary object of attention. It is neither an automated instructor nor a competition judge. A camera-plane angle is not a physical edge angle; estimated 3D joints are not motion-capture ground truth.

The first installation is for the repository owner on one Windows workstation with an NVIDIA GPU. The interface must require no terminal for routine use after setup. Other skiers and coaches remain a later distribution audience; development and automation users retain the CLI. This personal-use scope does not relax media integrity, local security, or reproducibility requirements.

## Scope and priorities

| ID | Priority | User-visible outcome |
| --- | --- | --- |
| WEB-P01 | Release | Import one local video or still image, inspect media metadata, and recover from unsupported or corrupt input without losing earlier work. |
| WEB-P02 | Release | Select a supported pose engine and processing mode, understand actual device/model availability, and submit a reproducible analysis. |
| WEB-P03 | Release | See queued/running/failed/cancelled/completed status, current stage and meaningful progress; close/reload the browser without stopping a job; cancel explicitly. |
| WEB-P04 | Release | Open a completed analysis from a local library; play, pause, seek, change playback rate, and step to exact analyzed frames. |
| WEB-P05 | Release | Toggle skeleton, target box and analysis-driven crop independently; inspect the selected frame's angle estimates and missing metrics. |
| WEB-P06 | Release | Review a time-aligned angle and turn/edge timeline without rerunning inference; jump to an exact frame. |
| WEB-P07 | Release | Download validated annotated media, stills and structured analysis data; rename and delete local items with explicit confirmation for destructive operations. |
| WEB-P08 | Follow-up | Choose a tracked skier manually, review multiple clips side by side with independent time offsets, annotate/bookmark frames, and compare model outputs. |
| WEB-P09 | Research only | Turn-phase segmentation, ski-specific calibration, 3D mesh review, scientifically validated evaluation, real-time capture. |

A release is not a thin wrapper around a rendered MP4: WEB-P04 through WEB-P06 must consume independently stored frame data. The [first Windows alpha](alpha-implementation-contract.md) is a separately accepted milestone: one supported video, YOLO26 standard mode, durable analysis job, ordinary original-media playback and exact JPEG-backed pose review while paused. It is not a completed P01–P07 release. Still images, other eligible backends, live playback overlays, timeline/candidate review, export, rename, general deletion and numerical scoring follow in separately accepted slices before the full release; alpha allows only cleanup of invalid imports.

The first alpha is intended for clips with one clearly identifiable skier. If more than one person is detected, keep the automatic selection method, selected run-scoped track ID and an explicit "verify target" warning visible; draw its bbox only on frames where that target is present. The result must not claim reliable person identity. Losing the target creates a target-missing interval, never an automatic, silent switch to a different track. Manual target selection remains WEB-P08. The exact loss/reacquisition policy and test cases are in [architecture-and-api.md](architecture-and-api.md#capability-and-mode-matrix-web-a03).

## Primary workflow

1. Library: select a file with a file picker or drop it into the import area. Validate and stage a managed copy, then show a thumbnail, duration, resolution and original filename. Import is not inference.
2. Configure: default to YOLO26 and the supported standard video path; show target strategy, optional advanced controls, actual compute capabilities and model prerequisites. Still images hide video-only options. Do not silently select a different model.
3. Analyze: submit a job; show separate model preparation, target scan, frame inference and finalization stages. Cancel and navigate away independently. On failure give a short reason and a recovery action.
4. Review: open the original or normalized playback media, select frames, inspect angles and visibility, toggle overlays and zoom. Mark no-person/no-pose intervals as missing.
5. Export: choose view options and output format; generate a separate artifact without invoking the model again. Keep the original and saved analysis immutable. A new analysis with different inference settings is a new run.

A clip can have multiple analyses; the library must distinguish them by backend, configuration and date. Deleting a run does not delete the clip or other runs. Deleting a clip with dependent runs requires explicit cascade confirmation and must not race with active work.

## Compatibility and safety

The initial deployment is a single user, on a single machine, via a loopback HTTP origin. Windows with an NVIDIA GPU is the primary validation target; Linux is the development/CI target. CPU inference is supported where the selected engine supports it; macOS/MPS compatibility and distributing an installer to other users are separate validation milestones. The initial UI locale is `ja-JP`; preserve model names and diagnostic identifiers in their original form, keep strings outside components, and defer an English UI until a later slice. No remote access, cloud inference, accounts, telemetry, external CDN assets, payment, live streaming or native desktop shell is required. A future remote service or Tauri shell is a separate product decision, not an implied capability of the Web MVP.

Preserve the existing CLI grammar, .env precedence and legacy output names/semantics until an explicitly approved compatibility migration. Web-specific changes must not silently alter score thresholds or claim that scores from different models or different valid-metric sets are comparable.

## Success criteria

A user can import and analyze an ordinary skiing clip, close and reopen the UI while analysis runs, return to the result, navigate individual frames, inspect the actual estimates with correct overlay alignment, and export a usable video without the terminal or a second inference. A failed or cancelled job is never presented as completed. No network connection is required for routine use once dependencies and weights are present. The release requires the evidence in [delivery-and-verification.md](delivery-and-verification.md).

The detailed layout is defined in [review-workspace.md](review-workspace.md), service boundaries in [architecture-and-api.md](architecture-and-api.md), and persistent data/media semantics in [analysis-data-and-media.md](analysis-data-and-media.md).
