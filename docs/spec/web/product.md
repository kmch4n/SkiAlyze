# SkiSense Web: product requirements

**Direction: Accepted** (owner selected Web-first, 2026-11-29).
**Detailed requirements: Proposed for review.** Approval of product scope and the investigation plan does not accept all implementation details; see [staged contract acceptance](delivery-and-verification.md#contract-acceptance-by-implementation-slice). No Web functionality exists at the source baseline `main@d3d2a32efdad9ac4b6f307392bdf8334c0e76d48`.

## Purpose

SkiSense is a local-first video review tool for technical skiing (kihon skiing). It helps skiers and coaches examine posture, identify frames worth discussing, and review joint-angle estimates alongside the original evidence. The footage, rather than a numerical grade, is the primary object of attention. It is neither an automated instructor nor a competition judge. A camera-plane angle is not a physical edge angle; estimated 3D joints are not motion-capture ground truth.

The initial audience is a skier or coach reviewing previously recorded clips on a GPU-equipped workstation, including a user without Python or command-line experience. Development and automation users retain the CLI.

## Scope and priorities

| ID | Priority | User-visible outcome |
| --- | --- | --- |
| WEB-P01 | Release | Import one local video or still image, inspect media metadata, and recover from unsupported or corrupt input without losing earlier work. |
| WEB-P02 | Release | Select a supported pose engine and processing mode, understand actual device/model availability, and submit a reproducible analysis. |
| WEB-P03 | Release | See queued/running/failed/cancelled/completed status, current stage and meaningful progress; close/reload the browser without stopping a job; cancel explicitly. |
| WEB-P04 | Release | Open a completed analysis from a local library; play, pause, seek, change playback rate, and step to exact analyzed frames. |
| WEB-P05 | Release | Toggle skeleton, target box and analysis-driven crop independently; inspect the selected frame's angle estimates, missing metrics and heuristic score. |
| WEB-P06 | Release | Review a time-aligned angle/score timeline and candidate highest-scoring frames without rerunning inference; jump to a valid frame from the timeline. |
| WEB-P07 | Release | Download validated annotated media, stills and structured analysis data; rename and delete local items with explicit confirmation for destructive operations. |
| WEB-P08 | Follow-up | Choose a tracked skier manually, review multiple clips side by side with independent time offsets, annotate/bookmark frames, and compare model outputs. |
| WEB-P09 | Research only | Turn-phase segmentation, ski-specific calibration, 3D mesh review, scientifically validated evaluation, real-time capture. |

A release is not a thin wrapper around a rendered MP4: WEB-P04 through WEB-P06 must consume independently stored frame data. An engineering alpha may temporarily expose fewer functions, but must not be labelled a complete review product.

## Primary workflow

1. Library: select a file with a file picker or drop it into the import area. Validate and stage a managed copy, then show a thumbnail, duration, resolution and original filename. Import is not inference.
2. Configure: default to YOLO26 and the supported standard video path; show target strategy, optional advanced controls, actual compute capabilities and model prerequisites. Still images hide video-only options. Do not silently select a different model.
3. Analyze: submit a job; show separate model preparation, target scan, frame inference and finalization stages. Cancel and navigate away independently. On failure give a short reason and a recovery action.
4. Review: open the original or normalized playback media, select frames, inspect angles and visibility, toggle overlays and zoom. Mark no-person/no-pose intervals as missing rather than scoring them zero. A highest heuristic score is a candidate for review, not proof of correct technique.
5. Export: choose view options and output format; generate a separate artifact without invoking the model again. Keep the original and saved analysis immutable. A new analysis with different inference settings is a new run.

A clip can have multiple analyses; the library must distinguish them by backend, configuration and date. Deleting a run does not delete the clip or other runs. Deleting a clip with dependent runs requires explicit cascade confirmation and must not race with active work.

## Compatibility and safety

The initial deployment is a single user, on a single machine, via a loopback HTTP origin. Windows with an NVIDIA GPU is the primary validation target; Linux is the development/CI target. CPU inference is supported where the selected engine supports it; macOS/MPS compatibility is a separate validation milestone. No remote access, cloud inference, accounts, telemetry, external CDN assets, payment, live streaming or native desktop shell is required. A future remote service or Tauri shell is a separate product decision, not an implied capability of the Web MVP.

Preserve the existing CLI grammar, .env precedence and legacy output names/semantics until an explicitly approved compatibility migration. Web-specific changes must not silently alter score thresholds or claim that scores from different models or different valid-metric sets are comparable.

## Success criteria

A user can import and analyze an ordinary skiing clip, close and reopen the UI while analysis runs, return to the result, navigate individual frames, inspect the actual estimates with correct overlay alignment, and export a usable video without the terminal or a second inference. A failed or cancelled job is never presented as completed. No network connection is required for routine use once dependencies and weights are present. The release requires the evidence in [delivery-and-verification.md](delivery-and-verification.md).

The detailed layout is defined in [review-workspace.md](review-workspace.md), service boundaries in [architecture-and-api.md](architecture-and-api.md), and persistent data/media semantics in [analysis-data-and-media.md](analysis-data-and-media.md).
