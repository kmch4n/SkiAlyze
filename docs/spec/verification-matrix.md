# Specification-to-code-to-evidence matrix

**Status:** Source-inspection baseline at `main@f95d68c` (2026-11-20).
**Evidence vocabulary:** `Code` = supported by reading implementation; `Unit` = named test exists but has **not been executed in this documentation review**; `CI` = configured CI workflow, either the static checks or the CPU unit-test suite (configuration alone is not proof of a successful current run); `Model` = actual model/hardware evidence (not established here); `Gap` = missing requirement or known defect; `**Retired**` = behavior removed, row kept so the ID is never reused, and no test may declare it ([change-protocol.md §6](change-protocol.md#6-test-lifecycle)).

This document maps important behavioral claims to ownership, existing evidence and remaining acceptance work; it **does not assert that all tests passed**. The named test suite is `unittest`. CI runs a stdlib-only static job (compilation, `test_docs_links.py` and `test_traceability.py`) and a CPU unit-test job that installs the runtime dependencies and runs the whole suite without model weights or a GPU ([#28](https://github.com/kmch4n/SkiSense/issues/28)).

| ID | Observed contract or intended correction | Main implementation | Existing evidence / status | Follow-up |
| --- | --- | --- | --- | --- |
| SYS-01 | Local video/image/compare pipelines, no server | `run.py`, `compare.py`, `src/skisense/` | Code | Validate supported host setup |
| SYS-02 | Importing `src.skisense` is lightweight and resolves public names lazily; `src.skisense.main` is the submodule | `src/skisense/__init__.py` | Unit: `tests/test_package_imports.py` | — |
| CLI-01 | Explicit backend > env > `yolo26` | `config.py`, `backends/__init__.py`, `run.py` | Code; `tests/test_backend_selection.py` exists | Runtime package/device selection |
| CLI-02 | `--high` currently logs only, no interpolation | `run.py`, `main.py` | Code; known deviation | [#4](https://github.com/kmch4n/SkiSense/issues/4) |
| CFG-01 | Config rooted at source path; env type validation/default fallback | `config.py` | Code | Test parsing, invalid values and external CWD |
| DEV-01 | Auto MPS > CUDA > CPU; SAM3D requires CUDA | `main.py`, `sam3d_backend.py` | Code; no GPU evidence | Device-specific integration |
| VID-01 | Normal video: YOLOv8x → per-bbox pose → zoom-independent target selection (§3.1) → target match → overlay | `main.py`, `target_selection.py` | Unit: `tests/test_target_selection.py`, executed 2026-11-29 (mocked detector/backend/capture); Unit: `tests/test_video_pipeline.py` (mocked smoke) | Real footage with several skiers |
| VID-02 | Longest track chosen by frames seen, mean area and center distance | `main.py` | Code | Mock pre-scan/tracker tests |
| VID-03 | Fast YOLO pose does full-frame inference; the `longest` pre-scan runs regardless of zoom, and a planned frame without a target has no analysis (no substitute person) | `main.py`, `yolo11_backend.py` | Code; Unit: `tests/test_target_selection.py` (fast `longest` missing target) | [#9](https://github.com/kmch4n/SkiSense/issues/9) |
| VID-04 | Fast SAM3D has no configured detector; full-frame fallback not reliable for multiple people | `sam3d_backend.py`, `main.py` | Code; upstream-dependent behavior unverified locally | [#16](https://github.com/kmch4n/SkiSense/issues/16) |
| VID-05 | Zoom changes only the crop. Normal and fast video select the same target with zoom on or off (`longest` plan; sticky tracked `largest` in normal mode; largest pose in fast mode), draw its bbox, skeleton and panel, and never substitute another person for a missing target | `main.py`, `target_selection.py`, `zoom_tracker.py` | Unit: `tests/test_target_selection.py`, executed 2026-11-29. Model (one 435-frame clip, YOLO26, CUDA): with zoom on, normal `longest`/`largest` traces match `main@1286218` except for differences that also appear between two baseline runs (fp16 nondeterminism). After the fix, zoom on and off select the identical bbox on 435/435 frames. Fast `longest` no longer scores the 54 substituted frames | Real footage with several skiers |
| IMG-01 | Largest-person still image, bbox if pose missing, identity coordinates | `image_processor.py` | Unit: `tests/test_image_processing.py` (mocked detector and backend: multi-person, no-person, pose failure, corrupt file) | Real-image regression |
| BACK-01 | YOLO11/26 COCO-17 normalization and ROI person association | `yolo11_backend.py`, `pose_topology.py` | Code; `tests/test_pose_comparison.py` includes ROI association | Real footage, edge cases |
| BACK-02 | SAM3D 63 MHR landmarks, 3D estimates, synthetic visibility | `sam3d_backend.py`, `pose_topology.py` | Code; no current CUDA execution evidence | Gated model integration, occlusions |
| SCORE-01 | Angle evaluators and 100/50/0 mean over available metrics | `pose_analyzer.py` | Code; no dedicated scoring-boundary tests | [#19](https://github.com/kmch4n/SkiSense/issues/19) |
| SCORE-02 | Shoulder tilt is the folded undirected line angle in [−90°, 90°], positive when the right shoulder is higher on screen (scoring revision 2) | `pose_analyzer.py` | Unit: `tests/test_pose_analyzer.py`, executed 2026-11-29 (Windows, `.venv`, CPU path). Model: `input/skier.jpg` re-check on CUDA, where revision 1 read −166.7° / −173.1° / −163.8° and revision 2 reads 13.3° / 6.9° / 16.2° (YOLO26 / YOLO11 / SAM3D). Video `IMG_4460.mp4` (YOLO26, normal `largest`, zoom on, CUDA): of 380 analyzed frames, |tilt| > 90° fell from 363 to 0, shoulder grades went from 10 good / 368 bad to 180 good / 143 warning / 55 bad, the best shot moved from frame 112 (score 80, −135°) to frame 422 (score 100), and the 17 frames with |raw| ≤ 90° kept their grade with an inverted sign | [#12](https://github.com/kmch4n/SkiSense/issues/12); degenerate geometry [#25](https://github.com/kmch4n/SkiSense/issues/25) |
| SCORE-03 | COCO ankle N/A; 0.0 output sentinel distinct from grade | `pose_analyzer.py`, `main.py` | Code | Missing-data/boundary test |
| ZOOM-01 | Immediate area-based crop; reuse last target up to 29 missing frames | `zoom_tracker.py` | Code | Edge crop and timeout tests |
| ZOOM-02 | Rendering transforms ROI→source→crop and uses per-topology edges | `main.py` | Code | Deterministic image/zoom tests |
| CMP-01 | Samples same frames, largest detector target, sequential backends | `pose_comparison.py` | Code; `tests/test_pose_comparison.py` exists | End-to-end comparison footage |
| CMP-02 | RTMW3D projected 2D comparison only; no score | `compare_rtmw3d.py` | Code; `tests/test_compare_rtmw3d.py` exists | 3D coordinate validation |
| CMP-03 | Comparison JSON records metadata, selected bbox, per-model statuses and estimate-call timing (including lazy RTMW3D setup when triggered) | `pose_comparison.py`, `compare_rtmw3d.py` | Code; serialization unit tests exist | Schema snapshot and timing-boundary tests |
| OUT-01 | The video writer is checked before the input copy and inference; a writer that fails to open, zero written frames or a missing/empty file raise `VideoOutputError` (`run.py` exits 1), and completion is logged only on success | `main.py`, `run.py` | Unit: `tests/test_video_output.py`, executed 2026-11-29 (Windows, `.venv`, mocked capture/backend, real `mp4v` writer for the success case). Model: a real `run.py IMG_4460.mp4 --fast` run (YOLO26, CUDA) exited 0 with a non-empty `video_pose_fast.mp4`; a real OpenCV writer with an unsupported fourcc raised `VideoOutputError` and left no output directory | Frame-loop exception safety, interrupts, `imwrite` and exit codes for other failures: [#24](https://github.com/kmch4n/SkiSense/issues/24) |
| OUT-02 | Run outcomes, exceptions and exit codes (§3.2): input validated before backend construction; resources released in `finally`; input-copy and `imwrite` failures raise `OutputError`; interrupts finalize outputs and exit 130; unexpected errors keep partial outputs and exit 1 | `errors.py`, `main.py`, `image_processor.py`, `run.py` | Unit: `tests/test_run_outcomes.py`, executed 2026-11-29 (mocked capture/backend, real writer). Model: real `run.py` exits 1 for a missing video and a corrupt image without loading a model, and 0 for `IMG_4460.mp4 --fast` (YOLO26, CUDA) | [#24](https://github.com/kmch4n/SkiSense/issues/24); Ctrl+C was not exercised on a real terminal |
| DOC-01 | Relative Markdown links are checked automatically | `tests/test_docs_links.py`, `.github/workflows/static-checks.yml` | CI configured; no runtime imports | Anchor links and drift checks not yet covered |
| TEST-01 | Core video/zoom/scoring behavior regression coverage; the full `unittest` suite runs in CI on CPU with mocked models, and `tests/fakes.py` provides the shared capture/backend/pipeline harness | `tests/`, `tests/fakes.py`, `.github/workflows/unit-tests.yml` | CI: `unit-tests` job (Ubuntu, Python 3.11, CPU torch, no weights). Coverage of scoring bounds, zoom geometry and failure paths remains partial | [#28](https://github.com/kmch4n/SkiSense/issues/28); per-defect tests in [#23](https://github.com/kmch4n/SkiSense/issues/23), [#24](https://github.com/kmch4n/SkiSense/issues/24), [#25](https://github.com/kmch4n/SkiSense/issues/25) |
| TEST-02 | Test lifecycle: every test module declares existing, non-retired contract IDs; matrix test-file references exist; skips link an Issue | `tests/test_traceability.py`, `docs/spec/change-protocol.md` §6, `.github/workflows/static-checks.yml` | Unit: `tests/test_traceability.py` (stdlib only), added to the static CI job | Rules on changing tests with contracts and on temporary files rely on review |
| PROC-01 | Specification updated **before** runtime behavior changes | `AGENTS.md`, `docs/spec/change-protocol.md`, PR template | Policy established here; manual review required | Add enforceable PR drift checks if valuable |

## Web-first target traceability (not implemented)

The broader Web release contract families remain Proposed. The [Windows local alpha contract](web/alpha-implementation-contract.md) is **Accepted (to-be)** under the owner's explicit delegated specification choice, with exact [HTTP](web/alpha-openapi.yaml), [SQLite](web/alpha-schema.sql), and [implementation tasks](web/alpha-implementation-plan.md). Its acceptance tests are **planned / not run**; no existing static CI result verifies Web behavior. Accept later contract slices as defined in [staged contract acceptance](web/delivery-and-verification.md#contract-acceptance-by-implementation-slice).

| Contract IDs | Owner specification | Planned verification |
| --- | --- | --- |
| WEB-ALPHA-01–06 | [Accepted Windows alpha](web/alpha-implementation-contract.md), [API](web/alpha-openapi.yaml), [SQLite](web/alpha-schema.sql), [handoff](web/alpha-implementation-plan.md) | Task 1 media fixtures; Tasks 2–5 integration/GUI tests; Task 6 real-host release evidence; all pending |
| WEB-P01–P09 | [Product](web/product.md) | WEB-T01–T11 as applicable; P08 follow-up, P09 research |
| WEB-A01–A06 | [Architecture and API](web/architecture-and-api.md) | WEB-T02, T03, T07, T09–T11 |
| WEB-D01–D05 | [Analysis data and media](web/analysis-data-and-media.md) | WEB-T01, T04–T06, T10–T11 |
| WEB-U01–U05 | [Review workspace](web/review-workspace.md) | WEB-T04, T05, T08, T09 |
| WEB-V01–V03 | [Delivery and verification](web/delivery-and-verification.md) | All applicable release gates; reference host and limits pending risk spikes |

Existing IDs and Issue links above remain active. Merged PRs #29, #31 and #33 address the CLI shoulder, writer and target/zoom defects with the evidence recorded above; they do not verify the accepted Web alpha policy, media mapping or pose-only path. Score-validation work #19 remains distinct from UI correctness.

## Existing test commands

```bash
# Current GitHub Actions static job:
python -m compileall -q run.py compare.py src tests
python -m unittest discover -s tests -p 'test_docs_links.py' -v
python -m unittest discover -s tests -p 'test_traceability.py' -v

# Current GitHub Actions CPU unit-tests job (also the broader local suite);
# requires project ML dependencies but no model weights or GPU:
python -m unittest discover -s tests -v
```

The current tests cover backend factory selection and mock YOLO checkpoint construction, target matching in a YOLO ROI, comparison frame index/target selection, serialization and draw behavior, RTMW3D association, shoulder-tilt folding and its grading thresholds, lazy package imports, mocked orchestration of the still-image flow and a normal-video smoke run through `tests/fakes.py`, the writer contract and zoom-independent target selection, relative Markdown links, plus test-to-contract traceability (`test_traceability.py`). They **do not** exercise real-model orchestration runs, the full scoring boundary matrix, zoom timeouts or real model accuracy. No full suite, CUDA model run, media-generation smoke test or expert-judged footage validation was executed while authoring this baseline.

## Traceability maintenance

When changing a contract, preserve the ID, revise its statement, specify new expected results and update its evidence status **after actual execution**. Test modules declare the IDs they protect, and retired IDs stay in the table as `**Retired**` ([change-protocol.md §6](change-protocol.md#6-test-lifecycle)). Add IDs for new public behavior; do not mark `Verified` from a mere source-code scan, CI configuration or historical Issue closure. Keep the issue state and remaining work distinct: a closed tracker item does not erase an untested requirement. See [change-protocol.md](change-protocol.md).
