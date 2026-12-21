# Per-ski trajectory overlay

**Status:** Accepted (to-be), requested by the repository owner on 2026-12-08 after reviewing a proof of concept on branch `poc/ski-tracking`. **Source baseline:** `main@4530ae0`. **Code:** `src/skialyze/ski_lines.py`, `ski_tracking.py`, `camera_motion.py`, `trajectory_smoothing.py`, `two_pass.py`, `main.py`, `run.py` (mocked CPU tests only; real-footage acceptance pending, §8). **Scope:** `run.py` normal-mode video. Still images, fast mode, `compare.py` and the Web alpha are unchanged.

## 1. Purpose and non-goals (SKI-01)

The user wants to see **where each of the two skis travelled** through a run: one smooth trail per ski, drawn into the analysed video, plus one stitched still image per camera shot. There is deliberately no combined "centre of both skis" track, because it hides the left/right difference that matters.

Non-goals: metric slope coordinates (the reference frame is the camera's first frame of a shot, not the snow surface), speed, turn radius or any other number derived from the trails, edge angle (a pose-based per-leg indicator is specified separately in [edge-angle.md](edge-angle.md)), ski tip/tail keypoints, and any change to detection, target selection, pose estimation, scoring or the best-shot ranking. No accuracy claim is made: the trails are a visualisation of tracked image positions.

## 2. Public options and mode matrix (SKI-01)

| Option | Default | Effect |
| --- | --- | --- |
| `--ski-trajectory` | off | Enables this contract. The run becomes a two-pass run ([video-processing.md §8](video-processing.md#8-two-pass-rendering-vid-09)). |
| `--no-ski-trails` | trails on | Omits the trails and the current tracked ski points. |
| `--no-ski-lines` | lines on | Omits the per-ski lengthwise lines. |
| `--no-ski-panorama` | panoramas on | Skips `ski_panorama_segNN.jpg`. |

- Video only: any of these with `--image` is an argparse error (exit 2).
- `--ski-trajectory` with `--fast` is an argparse error (exit 2). Fast mode has no per-person boxes for the ski search and no per-frame pose association for every frame.
- The three `--no-ski-*` options without `--ski-trajectory` are an argparse error (exit 2).
- Both target modes, every pose backend, every device, `--video-format source|portrait`, `--center-person`, zoom on/off and `--stabilize` ([zoom-and-rendering.md §9](zoom-and-rendering.md#9-stabilized-framing-stab-01)) combine with it. The overlay follows the same source-to-output transform as the target overlay.
- Without `--ski-trajectory` a run is unchanged: one pass, no extra model, no extra file.

Settings (`.env`, parsed per [cli-and-configuration.md §3.1](cli-and-configuration.md#31-value-parsing-and-diagnostics-cfg-01)):

| Variable | Default | Range / effect |
| --- | --- | --- |
| `SKIALYZE_SKI_SEG_MODEL` | `yolo26x-seg.pt` | Ultralytics segmentation checkpoint filename under `models/`; downloaded on first use like the pose weights |
| `SKIALYZE_SKI_SEG_CONFIDENCE` | `0.15` | Float [0,1]; instance confidence for the `skis` class |
| `SKIALYZE_SKI_SMOOTH_SEC` | `0.07` | Float [0,1]; trail smoothing time scale (§5); `0` draws the outlier-filtered points joined by straight lines |

The segmentation model is loaded only when `--ski-trajectory` is given, after the input and writer checks, with the same device and `quantize` rule as the other Ultralytics models ([cli-and-configuration.md §5.1](cli-and-configuration.md#51-ultralytics-inference-precision-dev-02)). A missing checkpoint that cannot be downloaded fails the run like a missing pose checkpoint (exit 1).

## 3. Ski observation per frame (SKI-02)

Ski observation runs in pass 1 on frames whose selected target is **matched** and has an associated pose ([video-processing.md §3.4](video-processing.md#34-target-to-pose-association)). Coasting and missing frames have no ski observation.

1. **Ankles.** The pose topology's `left_ankle` / `right_ankle` landmarks, converted to source pixels, when their visibility reaches `SKIALYZE_POSE_VISIBILITY_THRESHOLD_LEGS`. Left and right are the pose model's anatomical labels.
2. **Search region.** The selected box `(x, y, w, h)` expanded by `0.8·w` left and right, `0` up and `0.35·h` down, clipped to the frame. Skis reach well past the person box, mostly sideways and down.
3. **Masks.** The segmentation model runs on that region for COCO class 30 (`skis`) at `SKIALYZE_SKI_SEG_CONFIDENCE`. Masks of fewer than 15 pixels are dropped. A mask is kept only if the centre of its principal axis lies within `0.6·h` of the anchor: the ankle midpoint (or the one visible ankle), otherwise the bottom centre of the box. This ignores other skiers' skis.
4. **One line per ski.** Each pixel set is reduced by principal-component analysis to a centre, unit axis, length (2nd–98th percentile extent along the axis) and elongation `sqrt(λ1/λ2)`.
   - If two or more kept masks have at least 15 pixels and elongation ≥ 3, the two largest are the two skis.
   - Otherwise the kept pixels are pooled and split by a two-line k-means (8 iterations). The split is accepted only if every condition holds: each part has ≥ 20 % of the pixels; each line is ≥ 40 % of the pooled length and has elongation ≥ 3; the lines are within 35° of parallel; they are ≥ 2 px apart; and ≤ 5 % of the pixels lie in the middle third between them. A rejected split yields one shared line labelled `both`.
5. **Left/right labels** for two lines, in order:
   1. both ankles visible and their separation across the ski direction exceeds half of the lines' separation: the order of the ankles across the ski direction must match the order of the lines (the common height offset of ankles above skis cancels);
   2. both previous tracked points known: the assignment with the smaller summed point-to-segment distance;
   3. one ankle visible: that ankle's side goes to the nearer line;
   4. otherwise the line with the smaller centre x is `left`.
6. **Tracked point per ski.** The ankle of that side projected onto its own line (clipped to the segment). With a shared `both` line, each visible ankle is projected onto it. A side without a visible ankle has **no point**; there is no fallback to the line midpoint, whose position jumps as tips and tails appear and disappear. The previous tracked points (rule 5.2) are reset when the selected target identity changes.

## 4. Camera motion and segments (SKI-03)

Ski trails must stay attached to the snow while a handheld camera pans and zooms. Each frame's motion relative to the previous frame is estimated in pass 1 on every decoded frame:

- Work image: the frame scaled to at most 960 px wide, greyscale, CLAHE (clip 3.0, 8×8 tiles).
- Every detected person box is masked out, dilated by 40 % of its size on each side and a further 30 % of its height below (skis and snow spray).
- Up to 1200 Shi–Tomasi corners (quality 0.005, min distance 7 px) on the previous frame are tracked with pyramidal Lucas–Kanade (21×21 window, 4 levels) and kept when the forward–backward error is below 1 px and the point does not land in a mask.
- A 4-DOF similarity (`cv2.estimateAffinePartial2D`, RANSAC 2 px) maps current to previous pixels. A full homography is not used: chained over hundreds of frames its perspective terms diverge.
- The estimate is valid with at least 30 inliers and when it is plausible: it changes the frame area by at most a factor of `1.25²` either way and moves the frame centre by at most 25 % of the frame width.

The per-frame transforms are chained into `H_to_ref`, which maps the current frame into the reference frame of its **segment**. The first frame starts segment 0 with the identity. An invalid or implausible estimate (scene cut, blank snow, motion blur) starts a new segment with the identity. Trails, smoothing and panoramas never cross a segment boundary.

This model assumes a camera that rotates and zooms in place. A walking camera operator or a very long shot drifts; drift is not corrected.

## 5. Smoothing and trails (SKI-04)

After pass 1 the whole clip is known. Each ski's tracked points are moved into the reference frame with `H_to_ref` and grouped per **(segment, target identity)**. Target identity is the planned track for `longest`, the sticky selector's track for `largest`. Each group is smoothed on its own:

1. Split wherever consecutive samples are more than `0.5 s` apart; a curve never bridges a long dropout.
2. Drop Hampel outliers: a sample whose x or y differs from the rolling median over `±0.25 s` by more than `3 × 1.4826 × MAD` (MAD floored at 1 px). This removes short left/right label swaps.
3. Split the surviving observations again at gaps strictly greater than `0.5 s`. An exact `0.5 s` gap remains connected, even after outlier rejection. Never interpolate across a larger gap in a trail, panorama, or stabilized chest path.
4. Pieces with fewer than 6 remaining samples are dropped. Each remaining piece is fitted by a cubic smoothing spline on x(t) and y(t) separately with `λ = (SKIALYZE_SKI_SMOOTH_SEC × fps)⁴` (time in frames), and evaluated 4 times per frame for drawing.

**Observed before [#98](https://github.com/kmch4n/SkiAlyze/issues/98):** rejecting the only observation bridging a dropout could leave the fit connected across more than `0.5 s`. **CPU acceptance:** a synthetic bridging outlier must leave two independently fitted runs and no interpolated samples in the gap. A gap of exactly `0.5 s` after rejection must still connect. This does not change flags, coordinate units, scores, model requirements, or output schemas.

`λ` makes the smoothing a time scale that behaves the same at 30 and 60 fps and does not depend on image size. Keep it small: the spline attenuates a turn of frequency `f` by about `1/(1 + λ(2πf/fps)⁴)`. In the proof of concept, 0.22 s moved the drawn point 0.1–0.67 person heights off the boots at turn apexes, while 0.07 s removed nearly all frame-to-frame jitter with a median offset of 0.014–0.022 person heights (§9). The spline follows the data; it does not force arcs.

Rendering of frame `n` in pass 2 (only for that frame's segment and target identity):

- **Trail:** each piece's dense curve up to time `n`, mapped by `H_to_ref⁻¹` of frame `n` into source pixels and then by the frame's output transform. Anti-aliased, sub-pixel polyline, `1×t` px wide, blended at 55 % opacity, where `t = max(1, round(output_width/1280))` for source-size output and `2` for portrait output.
- **Current point:** the smoothed value at frame `n`, a filled circle of radius `2×t`.
- **Ski lines:** only separated `left` / `right` lines, `2×t` px wide. A shared `both` line is never drawn: it spans both skis and reads as a bar joining them.
- Colours (BGR): left ski amber `(0, 170, 255)`, right ski blue `(255, 140, 30)`.
- Order: rendered frame, trails, target box and skeleton, ski lines, ski points, information panel. The trails therefore pass under the body and the panel stays readable.

## 6. Outputs and logging (SKI-05)

A `--ski-trajectory` run writes, in its run directory, in addition to the files of [output-and-failure-semantics.md §2](output-and-failure-semantics.md#2-normal-successful-output-behavior):

**`ski_trajectory.json`** (UTF-8, 4-space indent, non-ASCII kept), written after pass 2 also when the run is interrupted during pass 2, and before the best shot so that a best-shot write failure does not lose it:

```json
{
    "schema_version": 1,
    "fps": 59.94,
    "frame_size": [1920, 1080],
    "settings": {"smooth_sec": 0.07, "seg_model": "yolo26x-seg.pt", "seg_confidence": 0.15, "motion_model": "similarity"},
    "frames": [
        {
            "frame": 1,
            "segment": 0,
            "camera_ok": false,
            "h_to_ref": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "target_id": "3",
            "target_bbox": [812, 300, 120, 240],
            "ski_lines": [{"side": "left", "p1": [790.5, 560.0], "p2": [905.2, 571.3]}],
            "left": {"raw": [851.0, 566.1], "smoothed": [851.4, 566.0]},
            "right": {"raw": null, "smoothed": null}
        }
    ]
}
```

- One entry per frame decoded in pass 1, in order; `frame` is one-based like `current_frame`.
- All points are **source pixels of that frame**. `h_to_ref` (rounded to 6 decimals) maps them into the segment's reference frame. `camera_ok` is false on the first frame of each segment.
- `target_id` is a string or `null`; `target_bbox` is the clipped selected box `[x, y, w, h]` or `null`.
- `raw` is the tracked point of §3.6; `smoothed` is the spline value at that frame mapped back into the frame, or `null` where the point was an outlier, in a dropped piece or absent.
- This is a new sidecar, versioned by `schema_version`. It contains no score data and does not change any existing output.

**`ski_panorama_segNN.jpg`** (`NN` = two-digit segment number), unless `--no-ski-panorama`: for each segment of at least 30 frames, every 6th frame scaled to at most 960 px wide is warped by `H_to_ref` into one canvas (longest side at most 4000 px; later frames overwrite earlier ones), and every trail of that segment is drawn on top at 80 % opacity, 2 px. The panorama is built during pass 2, so memory holds one canvas at a time. The panorama is not metric: distances are foreshortened with depth.

The run log states that the ski trajectory is enabled, the segmentation model, and at the end: the number of camera segments, and the share of analysed frames with separated lines, with a shared line, and with a left and a right tracked point.

## 7. Errors, missing data and resources (SKI-05)

- No ski mask, no ankle, a coasting or missing target: no point for that frame; the trail continues after the frame if the gap is at most 0.5 s.
- A failed camera estimate starts a new segment; trails restart.
- The segmentation model is released with the other models in the run's `finally` cleanup. A JSON or panorama write failure raises `OutputError` (exit 1) after the video is finalised and the best shot is attempted, like a best-shot write failure.
- Interrupt and failure semantics of the two passes: [video-processing.md §8](video-processing.md#8-two-pass-rendering-vid-09).

## 8. Acceptance criteria

Deterministic CPU tests without weights (mocked models), each declaring the IDs above:

- SKI-01: `run.py` argument rules (image, fast, `--no-ski-*` without `--ski-trajectory`); a default run loads no segmentation model and writes no ski files.
- SKI-02: one bimodal mask splits into two lines with correct sides from ankles; a single elongated mask or two touching skis stay one `both` line; the label fallbacks; projected points; no point without an ankle.
- SKI-03: a synthetic textured frame shifted and scaled is recovered within 1 px; masked regions are ignored; an implausible jump starts a new segment.
- SKI-04: gap splitting, Hampel removal of a spike, `λ` scaling with fps, reduced jitter on a noisy circle with a small offset, trails limited to the frame's segment and identity, drawing order.
- SKI-05: a mocked `--ski-trajectory` run writes one JSON entry per frame with the schema above, a panorama only for segments of ≥ 30 frames, none with `--no-ski-panorama`, and the same number of video frames as a one-pass run.

Real-model evidence still required before claiming usability: visual review on handheld, broadcast and multi-skier clips on CUDA. The proof-of-concept numbers in §9 are not a regression baseline.

## 9. Proof-of-concept evidence (informational)

Measured on 2026-12-08 with the PoC (RTX 4060, CUDA FP16, YOLO26x pose and seg, PoC target heuristic instead of Deep SORT) on five handheld or broadcast clips of 255–1260 frames. There is no ground truth; the numbers describe coverage and internal consistency only.

| Clip | Ski mask found | Two lines separated | Shared line | Jitter raw → smoothed (median, person heights/frame) | Smoothed-point offset (median) |
| --- | --- | --- | --- | --- | --- |
| 1080p60 handheld, 1260 frames | 99.8 % | 8.6 % | 91.2 % | 0.023 → 0.003 | 0.017 |
| 720p handheld, 255 frames | 69.8 % | 14.5 % | 55.3 % | 0.042 → 0.024 | 0.015 |
| 720p60, two skiers, 400 frames | 72.5 % | 14.0 % | 58.5 % | 0.076 → 0.014 | 0.022 |
| 2160p gate close-up, 400 frames | 69.8 % | 7.2 % | 62.5 % | 0.036 → 0.008 | 0.014 |
| 1080p broadcast, 300 frames | 61.3 % | 10.3 % | 51.0 % | 0.041 → 0.015 | 0.019 |

Consequences for this contract: in about 90 % of frames the two trails differ only by the ankle positions projected onto a shared line, not by two detected skis; true per-ski geometry needs a ski tip/tail keypoint model (future work). Camera motion held over a full 42 s handheld run but drifted where the skier filled the frame over blank snow.
