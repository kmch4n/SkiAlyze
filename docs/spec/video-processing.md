# Video processing specification

**Status:** Observed as-is, except where a section is marked Accepted. **Code:** `src/skialyze/main.py`, `zoom_tracker.py`, backend implementations. **Entry:** `process_video(video_file=None, high_precision=False, fast_mode=False, target_mode=None, pose_backend_name=None, video_format="source", center_person=False)`. `video_format` (`"source"` or `"portrait"`) and `center_person` change only the rendered canvas ([mobile-video-and-centering.md](mobile-video-and-centering.md)).

## 1. Run initialization

1. Resolve default input name `video.mp4`, then target mode from config (default `longest`); invalid programmatic target modes raise `ValueError`.
2. Resolve CPU/MPS/CUDA preference; CUDA enables `torch.backends.cudnn.benchmark`.
3. **Accepted ([#24](https://github.com/kmch4n/SkiAlyze/issues/24)):** validate the input **before** constructing the pose backend. Check that `input/<video_file>` exists, open it with OpenCV, and read FPS, width, height and total frame count. FPS must be finite and > 0, and width and height must be > 0. Any failure raises `InputError` without loading a model ([output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes)). Total frame count is **not required positive**.
4. Construct the chosen pose backend. Backend initialization may load/download weights and can fail for inaccessible SAM3D dependencies or a non-CUDA device. In fast mode, a backend without `estimate_full_frame` raises `UnsupportedModeError` here, before any output exists.
5. From here on, the capture, the writer, the backend and GUI windows are released in `finally` on every path (§3.2).

   **Observed before #24:** the backend was constructed before the input was opened, failures returned with exit status 0, and FPS was not checked for finiteness.
6. Create a unique `output/YYYYMMDD_HHMMSS[_N]/` ([output-and-failure-semantics.md §1.1](output-and-failure-semantics.md#11-run-directories-and-source-copies-out-03)) and construct a `mp4v` `VideoWriter` for the original FPS and dimensions. **Accepted ([#17](https://github.com/kmch4n/SkiAlyze/issues/17)):** check `isOpened()` immediately, **before** copying the input and before any pre-scan or inference. If the writer did not open, follow the writer-failure contract in [output-and-failure-semantics.md §3.1](output-and-failure-semantics.md#31-annotated-video-writer-contract). Otherwise copy the input to `video<ext>` (`video.mp4` for an `.mp4` source).
7. When zoom is enabled (or a portrait/center option is set), construct a `VideoRenderer` ([zoom-and-rendering.md §8](zoom-and-rendering.md#8-default-zoom-framing-zoom-01-accepted-to-be)); configure YOLO device/precision and load a person detector only when needed.
8. When `target_mode=longest`, perform a full-video target-selection pre-scan **regardless of zoom state** (§3.1). If it finds no confirmed tracks, switch the active mode to `largest`.
9. For normal video with active `largest` (including a failed `longest` pre-scan fallback), initialize Deep SORT for per-frame tracking regardless of zoom state. Begin the rendering loop.

`high_precision=True` is deprecated and has no effect: it logs a deprecation warning, and the frame iteration, sampling, output FPS and estimation behavior are unchanged ([cli-and-configuration.md §1.1](cli-and-configuration.md#11-deprecated---high-cli-02), [#4](https://github.com/kmch4n/SkiAlyze/issues/4)).

## 2. YOLOv8x person detection

`load_yolo_model` loads `models/yolov8x.pt` using Ultralytics YOLO. `run_yolo_detection` requests class ID 0 (person), confidence `SKIALYZE_YOLO_CONFIDENCE`, CUDA half precision when applicable (`quantize=16`, [cli-and-configuration.md §5.1](cli-and-configuration.md#51-ultralytics-inference-precision-dev-02)), and returns a list of integer `(x, y, w, h)` original-frame bboxes. Width/height <= 0 detections are skipped. Input bbox coordinates are not comprehensively clipped at this stage; ROI backends clamp their padded crop.

Deep SORT receives `([x,y,w,h], 1.0, 'person')` for each bbox, uses MobileNet embedding, configured `max_age`/`n_init` and CUDA embedding only on CUDA. It returns tracks with stable IDs *subject to the tracker model's behavior*, not guaranteed person identity.

**Track confirmation timing (observed and accepted documentation, [#69](https://github.com/kmch4n/SkiAlyze/issues/69)).** The installed `deep_sort_realtime` creates a track as *tentative* with one hit and checks confirmation only on a later matched update. With `n_init >= 1`, a track becomes confirmed on its **`max(2, n_init)`-th consecutive matched frame**, so `n_init=1` and `n_init=2` behave the same. Consequences: normal-mode target selection (sticky `largest` and the `longest` pre-scan) never uses a person's first visible frame, and a one-frame normal-mode video has no confirmed track, hence no analysis and no best shot. This issue documents the existing behavior; making the first matched frame eligible would change target selection, analyzed frames and best shots and needs a separate behavior-change issue with its own acceptance criteria.

## 3. Longest-track pre-scan

`build_longest_track_plan` reopens the entire video with a **separate** capture and fresh tracker, processes every readable frame, records each confirmed track's bbox (clipped to the frame) by **one-based frame number** on the frames where the track is **usable** (§3.2), and gathers per track:

- `frames_seen`: recorded frames, that is, matched frames plus predicted frames within the coasting grace (§3.2);
- `frames_matched`: frames where the track was matched to a detection (`time_since_update == 0`);
- the **median bbox height** over matched frames;
- mean bbox area, and mean distance from the frame center.

### 3.0 Eligibility and ranking

**Status:** Accepted ([#36](https://github.com/kmch4n/SkiAlyze/issues/36); owner decision: exclude tracks that are too small). `choose_longest_track` considers only **eligible** tracks: those whose median matched-frame bbox height is at least `SKIALYZE_LONGEST_MIN_HEIGHT_RATIO × frame height` (default `0.05`, range [0, 1]; `0` disables the filter). Among eligible tracks it selects the max of `(frames_matched, average_area, -average_center_distance)`.

- The selected track ID and its frame→bbox map become `TargetTrackPlan`. The map contains only the frames where the track was usable (§3.2, [#37](https://github.com/kmch4n/SkiAlyze/issues/37)); later predicted frames are absent, so they are missing-target frames.
- The log names the selected track, its matched frames and its median height as a percentage of the frame height. **Accepted ([#68](https://github.com/kmch4n/SkiAlyze/issues/68)):** matched frames are reported as a count and percentage of the frames the pre-scan actually **decoded**, never of `CAP_PROP_FRAME_COUNT`, which may be approximate or nonpositive (§1 item 3); the percentage therefore never exceeds 100% and never divides by zero. *Observed before #68:* the denominator was `CAP_PROP_FRAME_COUNT`, so approximate or zero metadata could print more than 100% or `N/0`. The progress-bar total still uses the metadata.
- If no confirmed track exists, or none is eligible, the plan is `None`. A warning reports the tallest track's median height against the threshold, and normal/fast processing falls back to `largest`.
- **Compatibility.** The default `longest` target can change on clips where a small, long-visible person (a bystander, a distant skier) outranked the filmed skier. Ranking now counts matched frames rather than frames that include predictions. Setting the ratio to `0` disables only the size filter, not the matched-frame ranking. Scoring semantics are unchanged.
- **Evidence for the default.** On `IMG_4460.mp4` (720p), the long-visible bystanders measured 2.6–3.6% of the frame height, and the previously selected track had pose estimates on roughly 10% of its matched frames. The intended skier measured 11.8% and had estimates on almost every matched frame. The default `0.05` leaves a margin on both sides (about 1.4× the bystanders and 0.4× the skier). An initial `0.10` was rejected because it sat within 1.2× of the skier. On `video2.mp4` and `S1040007.MP4`, the selected tracks measured 17.1% and 24.9%.

**Observed before #36 (`main@df0768e` and earlier):** the ranking was `(frames_seen, average_area, -average_center_distance)` over all confirmed tracks, with no size filter, so frame count dominated and a 15×23 px bystander could win. IDs from pre-scan are used only through that recorded bbox map; there is **no second-pass track-ID association** to the pre-scan tracker.

The pre-scan incurs a full separate detection/tracking pass, even in fast mode and with zoom disabled.

**Observed before [#15](https://github.com/kmch4n/SkiAlyze/issues/15) (`main@1286218` and earlier):** the pre-scan ran only if zoom was enabled, so `longest` lost its meaning with zoom disabled.

### 3.1 Target selection contract

**Status:** Accepted ([#15](https://github.com/kmch4n/SkiAlyze/issues/15)). Zoom controls only the crop. It never changes **which** person is selected, and it never suppresses that person's overlay.

| Active mode | Normal video | Fast video |
| --- | --- | --- |
| `longest` (plan exists) | That frame's bbox from the pre-scan plan | That frame's bbox from the pre-scan plan |
| `largest` | Sticky tracked target: keep the current Deep SORT track while it is **usable** (§3.2), otherwise switch to the largest track **matched in this frame** | The full-frame pose with the largest `detection_bbox` in each frame (no tracker runs in fast mode) |

- The selected bbox is matched to a pose with the target-to-pose association rule of §3.4. The info panel, the bbox and the skeleton all describe that one matched pose. *Observed before #71:* exact `detection_bbox` equality, otherwise the highest IoU **> 0.05**, on every frame with a selected box.
- **Missing target.** When the mode yields no bbox for a frame (the planned track is absent, or no confirmed track exists), or no pose matches the bbox, the frame has **no analysis**: no panel, no skeleton, and it is not considered for the best shot. Another person is **never** substituted. With zoom enabled, the crop follows the existing lost-target rule (hold the last target for up to 29 frames).
- If a bbox was selected but no pose matched, that bbox is still drawn and still drives the zoom.
- **Compatibility.** With zoom enabled, normal-video output is unchanged. Fast `longest` changes on frames where the planned track is absent: those frames previously fell back to the largest visible person. With zoom disabled, the selected person, the panel and the best shot can change, the overlay is now drawn, and `longest` adds the pre-scan cost. Scoring semantics are unchanged.

### 3.2 Usable tracks and coasting grace

**Status:** Accepted ([#37](https://github.com/kmch4n/SkiAlyze/issues/37); owner decision: keep a lost target for a short grace period, then switch). Deep SORT keeps an unmatched track *confirmed* for up to `SKIALYZE_DEEPSORT_MAX_AGE` frames and reports a Kalman-predicted box for it (`time_since_update > 0`, called *coasting*). A confirmed track is **usable** in a frame when its box, clipped to the frame, is non-empty and either:

- it was matched to a detection in this frame (`time_since_update == 0`); or
- it is coasting for at most `SKIALYZE_TARGET_COAST_FRAMES` frames (default `5`, integer ≥ 0; `0` means matched frames only) **and** the centre of its predicted box lies inside the frame.

Rules:
1. **Sticky `largest`** (`StickyLargestTargetSelector`) keeps the current track only while it is usable, and returns its **clipped** box. Otherwise it selects the largest track **matched in this frame** (by clipped area) and remembers it. If no track is matched, the result is `None` (missing target, §3.1). A coasting track is never selected as a *new* target.
2. **`longest` pre-scan** records a track's box only on its usable frames (§3, §3.0). Ranking still counts matched frames only.
3. A **coasting** box whose predicted centre is outside the frame is never selected, recorded or used for zoom, even within the grace period. A matched box may have its original centre outside the frame; it is usable only when clipping leaves a non-empty box (§3.2 definition above).
4. **Compatibility.** Normal `largest` now switches to a visible person after the grace period, instead of following a prediction for up to 30 frames. It never targets a box outside the frame. `longest` plans lose predicted frames beyond the grace period; those frames become missing-target frames, so zoom holds the last target (§3.1). Scoring semantics are unchanged.

**Observed before #37 (`main@5bb6157` and earlier):** any confirmed track was eligible. The selector returned unclipped predicted boxes for up to 30 frames and could switch to a coasting track whose box lay entirely outside the frame. On `IMG_4460.mp4` (normal `largest`) the chosen track was coasting on 50 frames while another person was matched, 44 of those frames had no analysis, and 18 boxes lay fully outside the frame.

### 3.3 Selected box geometry: matched detection or prediction

**Status:** Accepted ([#70](https://github.com/kmch4n/SkiAlyze/issues/70); owner decision, 2026-12-08). `usable_box` returns, before clipping to the frame:

- on a **matched** frame (`time_since_update == 0`): that frame's original detection box, `track.to_ltrb(orig=True, orig_strict=True)`, which is the YOLOv8x box Deep SORT matched to the track;
- on an eligible **coasting** frame (§3.2): the Kalman-predicted box, `track.to_ltrb()`, because no detection exists.

The same box is used everywhere a selected box is used: sticky `largest` selection and its area comparison, the `longest` pre-scan statistics (median matched height, mean area, centring) and its frame→bbox plan, pose association (§3.1) and zoom framing ([zoom-and-rendering.md §8](zoom-and-rendering.md#8-default-zoom-framing-zoom-01-accepted-to-be)). Clipping, the centre check for coasting boxes and the non-empty rule of §3.2 are unchanged. A matched track that unexpectedly reports no original detection is treated as not usable in that frame rather than falling back to the prediction.

**Rationale.** The overlay draws the matched pose's `detection_bbox`, while framing used the Kalman box; when a skier crouched or widened, the two differed and the drawn box and skeleton could fall outside the 5% safe margin of #23. With the original detection, the framed box and the drawn box are the same rectangle on matched frames, and normal-mode pose association compares a detection with itself.

**Observed before #70 (`main@4736373` and earlier):** `usable_box` returned the Kalman-predicted `to_ltrb()` on every frame, matched or coasting. A deep_sort_realtime simulation of a skier who crouches and widens showed a 60 px deviation from the detection, still 35 px five frames later.

**Compatibility.** Matched-frame target boxes, and therefore crops, change by the Kalman smoothing that was previously applied; coasting frames are unchanged. Sticky `largest` can choose a different person when two matched tracks are close in area. `longest` eligibility and ranking statistics change slightly because they now use detection boxes; on matched frames pose association (still the §3.1 rule) finds the exact detection more often. Scoring semantics are unchanged.

### 3.4 Target-to-pose association

**Status:** Accepted ([#71](https://github.com/kmch4n/SkiAlyze/issues/71); owner decision, 2026-12-08: resolve in favor of truthful output and target identity). Another person's pose never fills a missing selected target.

1. **Coasting target.** When the selected target is a coasting track (§3.2) in sticky `largest`, or a frame the `longest` plan recorded from a prediction, it has no detection of its own in that frame. The frame has **no pose and no score**; its predicted box is still drawn and still drives zoom (§3.1). This applies in normal and fast mode. `TargetTrackPlan` records which planned frames were matched.
2. **Normal mode (matched target).** The pose is the one the backend estimated **for that very detection**: the entry whose `detection_bbox`, clipped to the frame, equals the selected box (the matched original detection, §3.3). There is no IoU fallback. If that detection produced no pose, the frame has no analysis.
3. **Fast mode (full-frame poses, matched `longest` plan frame).** The poses come from the backend's own full-frame detection, so boxes never coincide exactly. Compute the IoU of every pose's clipped `detection_bbox` with the plan box. The best pose is used only when its IoU is **at least 0.5** and exceeds the second-best IoU by **at least 0.3**; otherwise the match is uncertain and the frame has no analysis. Fast `largest` (no plan) is unchanged: the pose with the largest `detection_bbox`.

**Evidence for the fast-mode thresholds (YOLO26, CUDA, fast `longest`, after #70).** On 588 planned frames of two private multi-person clips (`IMG_4460.mp4`, `video2.mp4`), every frame whose best IoU was above 0.05 but below 0.2 (4 frames) showed a different, closer person on manual inspection of the crops; the old rule scored them. Correct matches of the planned skier had a best IoU of at least 0.53 (0.56–0.67 when the pose box included the skis); with two overlapping skiers, correct matches had a margin of at least 0.36 over the neighbour, while the two frames with margins of 0.16 and 0.24 could not be attributed reliably. On `S1040007.MP4` (one skier) the best IoU was at least 0.61 on all 1,040 planned frames. The thresholds rest on these three private clips, not on a labelled benchmark.

**Compatibility.** Frames lose their analysis when the target is coasting, when a normal-mode detection has no pose, or when a fast-mode match is uncertain; the best shot can change. Measured before → after on the three clips is recorded in VID-08. Scoring semantics are unchanged.

## 4. Normal per-frame algorithm

For each successfully decoded frame (`current_frame` starts at 1):

1. Run YOLOv8x detection. If the active mode is `largest`, update Deep SORT on every frame, even with zoom disabled.
2. Compute `timestamp_ms = int(current_frame * 1000 / fps)`. This is based on the **one-based** frame index, not media presentation timestamps.
3. Call `pose_backend.estimate(frame, detection_bbox, timestamp_ms=...)` once **per detected person**. Retain only non-`None` `(entry, analysis)` pairs.
4. Select the target bbox for the frame (§3.1), independently of zoom, and match retained poses to it with the §3.4 rule (a coasting target has none; a matched target takes the pose estimated for its own detection). No match yields `None` analysis.
5. With zoom **enabled**, compute the frame transform with `VideoRenderer.next_transform` from the clipped target bbox, centred on the selected entry's torso center converted to full-frame coordinates, if available ([zoom-and-rendering.md §8](zoom-and-rendering.md#8-default-zoom-framing-zoom-01-accepted-to-be)). With zoom **disabled**, use the uncropped frame and the identity transform.
6. Draw the selected target's overlay and the info panel if an analysis is available; update `latest_pose_analysis` to the **current frame's** analysis or `None`.
7. If this frame has an analysis with score **strictly greater** than the best seen so far, retain a **copy of the annotated frame**.
8. Call `out.write(output_frame)`; optionally show GUI and stop if user presses `q`.

**Observed before #15:** with zoom disabled, the analysis of the **first** pose in YOLOv8x detection order was used, no target bbox or skeleton was drawn, and Deep SORT tracks in active `largest` mode were computed but unused.

A person can be detected but have no usable pose; in that case its bbox may still drive zoom, while the panel is absent. Score zero can be remembered as a candidate but will **not be saved as best_shot.jpg** by final export.

## 5. Fast per-frame algorithm

`process_fast_frame` calls `pose_backend.estimate_full_frame(frame)`. It does not invoke per-frame YOLOv8x, Deep SORT or the ROI `estimate` method.

- With an active `longest` plan, select the pose for that frame's plan bbox with the full-frame rule of §3.4 (IoU ≥ 0.5 and a margin ≥ 0.3 over the second-best pose; a predicted plan frame has no pose). If no pose qualifies, the target bbox is still zoomed/drawn but no pose score is available. *Observed before #71:* exact equality or IoU > 0.05. If the plan has **no bbox for the frame**, the frame has no analysis (§3.1). Before #15 it fell back to the largest pose.
- With active `largest`, choose the pose with the largest `detection_bbox` area. Ties follow the backend's result order. Under SAM3D this is normally the only person returned (§5.1).
- If zoom is enabled, pass the chosen bbox (or the selected pose's bbox in `largest` mode) and the selected torso center to `VideoRenderer.next_transform`.
- If zoom is disabled, use identity coordinates and draw the selected full-frame pose.
- Only the selected primary person's bbox/skeleton/panel is drawn, although the backend may return multiple people.

YOLO26/YOLO11 pose models detect people during full-frame inference. SAM3D has **no person detector** in this path and runs as the constrained single-person mode of §5.1. The base class does not formally declare `estimate_full_frame`; `process_video` checks for its presence at runtime.

### 5.1 Full-frame strategy and the SAM3D single-person whole-image mode (VID-04)

**Status:** Accepted ([#16](https://github.com/kmch4n/SkiAlyze/issues/16); owner-delegated decision: a deliberately constrained single-person whole-image mode, not an extra detector pass).

**Motivation.** SAM3D fast mode never had a person detector, but it reported the image bounds as the detected person box. The constrained mode keeps fast-mode cost unchanged, stops presenting image bounds as a person box, and states the single-person limit in the log.

1. **Strategy label.** Every backend that implements `estimate_full_frame` exposes two class attributes: `full_frame_strategy` (a short description) and `full_frame_multi_person` (bool).

   | Backend | `full_frame_strategy` | `full_frame_multi_person` |
   | --- | --- | --- |
   | `yolo26`, `yolo11` | `full-frame multi-person pose detection` | `True` |
   | `sam3d` | `whole-image single-person box (no person detector; use single-person clips)` | `False` |

   In fast mode, the component banner logs `  - Full-frame strategy: <full_frame_strategy>` after the `Fast mode:` line. When `full_frame_multi_person` is `False`, `process_video` logs exactly one `Warning:` line after the banner. The line names the backend, states that multi-person scenes are unsupported in fast mode, and points to normal mode (run without `--fast`) and Issue #16. A backend without these attributes (for example a test fake) logs the strategy as `unspecified` and no warning. Normal mode logs neither line.
2. **No detector pass.** `Sam3dBackend.estimate_full_frame` calls the upstream estimator once per frame without `bboxes`, and no detector is configured. Upstream then infers from one image-sized box ([pose-backends-and-data-contracts.md §5](pose-backends-and-data-contracts.md#5-sam-3d-body-inference)). Fast-mode per-frame cost is unchanged. The `longest` pre-scan (§3) is unchanged.
3. **Person box from keypoints.** Each entry's `bbox` and `detection_bbox` are the same box, derived from the person's projected 2D keypoints and never from the upstream box ([pose-backends-and-data-contracts.md §5.1](pose-backends-and-data-contracts.md#51-full-frame-keypoint-box-vid-04)). The entry carries `bbox_source = "keypoints"`. A person without at least 2 usable keypoints produces no entry.
4. **Multi-person scenes are unsupported.** With one whole-image box, upstream normally estimates **one** person per frame. Other skiers are ignored, or their joints may be blended into that estimate. SkiAlyze does not detect, separate or reject such scenes; the warning in item 1 is the only signal. Target choice is limited accordingly:
   - `largest` picks the largest keypoint box among the people upstream returned, normally the only one.
   - `longest` matches the pre-scan plan bbox to the keypoint box with the full-frame rule of §3.4 (IoU ≥ 0.5 and a margin ≥ 0.3; before #71, exact equality or IoU > 0.05). The plan identifies the intended skier, but the estimated pose may belong to whoever dominates the image. A pose that does not overlap the planned bbox is not scored, and another person is never substituted.
5. **Unchanged.** YOLO fast mode, normal SAM3D video, still images, `compare.py`, scoring semantics and output files are unchanged. 3D knee/hip/ankle angles do not depend on the box. 2D measurements (shoulder tilt, centers) are computed in the same full-frame pixel geometry, only re-based to the new box origin, so scores are unchanged for the same upstream output.

**Non-goals.** No extra person detector, no per-person boxes supplied to SAM3D in fast mode, and no automatic multi-person detection or rejection. A future option (A), real person boxes from an explicit detector, needs its own specification and performance evidence.

**Compatibility.** On fast SAM3D runs, the drawn box now surrounds the skier instead of the image border, and zoom follows that box instead of the whole image. `largest` zoom therefore crops onto the skier. Fast `longest` frames can now match: before, the IoU of the planned bbox with the whole-image box equalled the target's share of the frame area, so a skier covering 5% or less of the frame was never matched and had no analysis. The analyzed frame count and best shot of fast SAM3D runs can change. Fast YOLO runs are unchanged apart from the extra banner line.

**Acceptance tests** (CPU, no weights; `tests/test_sam3d_fast.py`): zero upstream outputs return `[]`; `process_one_image` is called without `bboxes`; with an image-sized upstream box, the entry box is the padded keypoint extent, `bbox_source == "keypoints"` and landmarks are normalised to it; two outputs give two entries; NaN and outside-frame keypoints are ignored; fewer than 2 usable keypoints skip the person; the fast-mode banner logs the strategy, and a single-person backend logs one warning while a multi-person or attribute-less backend logs none. **Real-model evidence** (CUDA, gated weights): one fast SAM3D run on a real clip, recorded in VID-04 of the [verification matrix](verification-matrix.md).

**Observed before #16 (`main@2dd88fc` and earlier):** `estimate_full_frame` copied upstream's per-person `bbox`, which in this path is the whole image, into both `bbox` and `detection_bbox`, and its docstring claimed a bundled detector. The log did not state the strategy.

## 6. Exit, best shot and lifecycle

On loop termination, GUI `q` or a `KeyboardInterrupt` in the loop, release the capture, writer and pose backend and destroy OpenCV windows (if the GUI is enabled), all in `finally`. Then save `best_shot.jpg` only if a best frame exists **and `best_score > 0`**; a failed write raises `OutputError`. The first frame attaining the maximum wins (strict `>` comparison). The file is rendered/cropped exactly as the output video frame, not a clean source frame. An interrupted run raises `ProcessingInterrupted` (exit 130) unless finalizing an expected output failed ([interrupt finalization](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes), rule 5). An unexpected exception keeps the partial outputs, logs `Error:` and is re-raised ([output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes)). Beyond the writer-open and non-empty-file checks of [§3.1](output-and-failure-semantics.md#31-annotated-video-writer-contract), there is no MP4 validation, no measured inference quality criterion and no per-frame CSV/JSON score history.

Output definitions and failure behaviors: [output-and-failure-semantics.md](output-and-failure-semantics.md). Zoom tracking and crop mathematics: [zoom-and-rendering.md](zoom-and-rendering.md).

**Accepted and implemented on main (PR #44):** Optional portrait output and strict selected-person centering are rendering-only extensions in [mobile-video-and-centering.md](mobile-video-and-centering.md). They keep selection, analysis and frame count in source coordinates. When either option is active, `process_normal_frame` and `process_fast_frame` take a `VideoRenderer` and replace steps 5–6 of §4 with one source-to-output transform. Since #23, default zoomed output uses the same renderer with a scale floor of 1 and no padding. The implementation includes the merged coasting-track correction [#37](https://github.com/kmch4n/SkiAlyze/issues/37) from `main@72ed32a`; default output keeps source dimensions and filenames.

## 7. Mode-specific acceptance considerations

Every future video behavior change must define behavior for normal vs fast, zoom on vs off, `longest` vs `largest`, no detector bboxes, zero pose results, disappearing target, multi-person collisions, target bbox/pose mismatch, invalid video metadata, missing weights and failed writer creation. Declare whether frame numbering, track identity, score history, GUI and best-shot tie handling change. Add mock/CPU tests first and retain separate real-footage acceptance criteria.

## 8. Two-pass rendering (VID-09)

**Accepted (to-be), 2026-12-08.** Ski trails need the whole clip before the first frame is drawn (they are smoothed with past and future samples), and stabilized framing smooths the crop over time. Both therefore use a two-pass run. Owners: [ski-trajectory.md](ski-trajectory.md) and [zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01).

**When.** A normal-mode video run is two-pass when `--ski-trajectory` is given or the framing is stabilized: `--stabilize`, or portrait video without `--no-stabilize`, `--fast` and `--center-person` ([zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01)). Every other run keeps the one-pass loop of §4 unchanged.

**Pass 1 (analysis).** Decode every frame with the run's capture and perform steps 1–4 of §4 exactly as in a one-pass run: detection, Deep SORT, pose per detected box, target selection and pose association. The `longest` pre-scan (§3) runs before pass 1 as usual. Pass 1 also estimates camera motion on every frame ([ski-trajectory.md §4](ski-trajectory.md#4-camera-motion-and-segments-ski-03)) and, with `--ski-trajectory`, observes the skis. It keeps one record per frame: the selected box (clipped where it is used), whether it was matched, the target identity, the selected pose's landmarks, boxes and torso centre (no mesh or other backend payload), the analysis, the motion estimate and the ski observation. The frame's detection boxes are used for the motion estimate in the same frame and are not kept. It writes no video frame. The progress bar is labelled `Analyzing`.

**Between the passes.** Smooth the ski tracks ([ski-trajectory.md §5](ski-trajectory.md#5-smoothing-and-trails-ski-04)) and compute the stabilized crops when requested. An interrupt here behaves like one in pass 1; an unexpected error is reported as occurring between the analysis and render passes.

**Pass 2 (render).** Open the input again with a new capture and decode frames in order. Frame `n` is rendered from record `n` only: the same output transform rules as §4 step 5 (or the stabilized crop), the target overlay and panel from the stored pose and analysis, plus the ski overlay. Frames are written, the best shot is chosen (same strict-`>` rule on the stored scores, from the pass-2 rendered frame) and the GUI preview is shown in this pass. The progress bar is labelled `Rendering`.

- Selection, analysis, scores and the best-shot frame number are identical to the one-pass run of the same input and options without `--ski-trajectory` / `--stabilize`. Only the rendered pixels differ.
- If pass 2 decodes fewer frames than pass 1, the run logs a warning with both counts and finishes with the frames rendered; extra frames decoded in pass 2 are not rendered. Zero rendered frames raise `VideoOutputError` as in [output-and-failure-semantics.md §3.1](output-and-failure-semantics.md#31-annotated-video-writer-contract).
- The writer is opened and the input copied before pass 1, as for one-pass runs.
- An interrupt (`KeyboardInterrupt`) in pass 1 ends the run with zero written frames and raises `ProcessingInterrupted` (exit 130); pass 2 does not run. An interrupt in pass 2 finalises the frames written so far and writes the ski sidecar; the same interrupt-finalization outcome rules as one-pass rendering apply. The GUI `q` key exists only in pass 2.
- Unexpected exceptions report the stage as `analysis pass` or `render pass` with the frame number, keep partial outputs and exit 1. Both captures are released in `finally`.
- Cost: every frame is decoded twice; `--ski-trajectory` adds one segmentation inference per matched frame; camera motion adds optical flow on a ≤ 960 px image. Memory grows linearly with the frame count by one small record per frame. These costs are not yet measured on the product path.

**Acceptance.** Mocked CPU tests: a two-pass run opens a second capture, writes as many frames as a one-pass run, keeps the same per-frame analyses and best-shot frame number, renders frame `n` from record `n`, handles a shorter second decode, and finalises on an interrupt in either pass.
