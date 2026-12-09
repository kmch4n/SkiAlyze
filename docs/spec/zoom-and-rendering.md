# Zoom, target continuity and rendering

**Status:** Observed as-is; target selection and zoom-off overlays are Accepted under [#15](https://github.com/kmch4n/SkiSense/issues/15); default zoom framing (§8) is Accepted under [#23](https://github.com/kmch4n/SkiSense/issues/23). Since #23, `process_video` no longer uses `ZoomTracker`: §§2–5 describe that class, which remains as a compatibility API, and the drawing helpers used by still images and direct `process_*_frame` callers. **Code:** `src/skisense/zoom_tracker.py`, `target_selection.py`, drawing helpers in `main.py`, `pose_topology.py`.

## 1. Responsibilities and coordinate spaces

The render path has three distinct coordinate systems:

1. **ROI-local pixel coordinates**: `landmark.x*bbox.width` and `landmark.y*bbox.height`, relative to padded `entry["bbox"]`.
2. **Original source-frame pixels**: ROI-local points plus that bbox's `x/y` offset.
3. **Output-frame normalized coordinates**: `((source_x-crop_x1)/crop_width, (source_y-crop_y1)/crop_height)`, returned by `transform_point_to_zoom` if the point is inside crop.

The drawing helpers convert normalized output coordinates to output pixels by multiplying by current output `frame.width/height`. In the identity case with `zoom_info=None`, `transform_point_to_zoom` instead returns **absolute frame pixels**; the current call sites normally pass identity `zoom_info` rather than `None`. Do not change this implicit distinction without updating every caller and tests.

## 2. Target selection state

`ZoomTracker` holds `last_valid_target = (center_x,center_y,scale)`, `frames_since_detection`, and `smooth_center_x/y/scale`. Despite the historical names, **no exponential smoothing** is performed; each current valid bbox immediately sets the new center and scale.

The sticky `largest` rule lives in `StickyLargestTargetSelector` (`src/skisense/target_selection.py`). It keeps the previously selected track while that track is **usable** (matched this frame, or coasting within `SKISENSE_TARGET_COAST_FRAMES` with its predicted centre inside the frame), otherwise picks the largest track matched in this frame, and returns boxes clipped to the frame: the original detection on a matched frame, the prediction while coasting ([video-processing.md §3.2–§3.3](video-processing.md#32-usable-tracks-and-coasting-grace), [#37](https://github.com/kmch4n/SkiSense/issues/37)). The main pipeline owns one selector independently of zoom ([video-processing.md §3.1](video-processing.md#31-target-selection-contract), [#15](https://github.com/kmch4n/SkiSense/issues/15)) and passes only the selected bbox to `process_bbox`.

For compatibility, `ZoomTracker.select_main_target(tracks, rects)` delegates to its own selector instance (`rects` is ignored), and `main_track_id` is a read-only property that returns that selector's ID. Only the legacy `process_frame` uses this path. `reset()` clears the selector.

The `longest` pre-scan plan is implemented in `main.py`, **not** in `ZoomTracker`. See [video-processing.md](video-processing.md).

## 3. Dynamic scale and missing-target timeout

This section describes `ZoomTracker`. Default video output follows §8 instead.

Given a detected bbox `(x,y,w,h)`, frame size `W,H`, target area ratio `r`, and max scale `s_max`:

```text
bbox_area   = max(1.0, float(w*h))
target_area = W*H*r
scale       = clip(sqrt(target_area/bbox_area), 1.0, s_max)
```

The preferred center is the analysis `torso_center` converted to full-frame coordinates when a matched pose exists; otherwise the bbox midpoint. There is no temporal interpolation or velocity model.

When a target bbox is missing, `frames_since_detection` increments. For counts **1 through 29**, `ZoomTracker` reuses `last_valid_target` if set; on count **30** or later, it reverts to frame center and scale 1.0. A new valid detection resets the counter and saved target. This is **frame-count dependent**, not a fixed number of milliseconds. The `reset()` method clears smooth center/scale and the selected track ID, but does not clear `last_valid_target` or `frames_since_detection`; callers needing a pristine tracker must account for this.

Legacy `zoom_scale`, `smoothing` and `padding` constructor/config values are stored but **unused by the active zoom calculation**. Only `target_area_ratio` and `max_scale` control scale. Do not document legacy parameters as functional.

## 4. Crop and output frame

`apply_zoom(frame, center_x, center_y, scale)` computes an axis-aligned crop of size `(W/scale, H/scale)`, centered on the selected point, clamps it fully inside the input frame instead of padding with edge pixels, rounds start down/end up to integer pixel boundaries, and resizes the crop to exactly `(W,H)` with `cv2.INTER_LINEAR`. It returns the resized BGR frame plus the **rounded original-frame crop** `(x1,y1,x2,y2)`. Empty crops fall back to the original frame and the full-frame crop.

`process_bbox` is the normal processing entry for an already selected bbox and a full-frame center. `process_frame` accepts tracks and optionally a **ROI-relative** center; if it selects a track, it offsets that center by bbox position. Those center contracts differ and must not be confused.

## 5. Overlay behavior

- `draw_target_overlay` uses `entry["detection_bbox"]` for its rectangle if a pose entry exists, otherwise the selected target bbox. It renders only the **selected** target.
- `draw_bbox_on_zoomed_frame` computes transformed top-left and bottom-right corners; if **either corner is outside the crop**, the entire rectangle is omitted. Partial-clipping of a rectangle is not implemented.
- `draw_landmarks_on_zoomed_frame` uses `PoseTopology.connections` and visibility thresholds to draw green BGR lines and red BGR dots. Each connection is skipped if either endpoint is unavailable or outside the crop. Individual points outside the crop are skipped; other points may still render.
- `draw_info_panel` places a semitransparent black panel at top-left, scales dimensions/fonts by `frame_width/1280`, renders knees/hips/shoulder/ankles and the per-leg edge-angle indicator ([edge-angle.md §3](edge-angle.md#3-display-edge-02)), and places the score below. Metric status controls color: good green, warning yellow, bad red, unavailable white. The panel returns without drawing if `analysis is None`. Portrait output draws the two information columns of [§11](#11-portrait-information-columns-pnl-01) instead; the rest of this section describes the source-size and still-image panel.
- The panel displays **`N/A` from evaluations**, not the sentinel `0.0` stored in `angles`. Score text is green when >=70, yellow for 40..69 and red below 40; this **UI color threshold is separate from the per-angle good/warning/bad thresholds**.
- No timestamp, pose-confidence ribbon, loss-of-track label, turn-phase marker or per-person table is rendered.

With zoom disabled, normal and fast video render the selected target's bbox, skeleton and panel with the identity transform, exactly as with zoom enabled apart from the crop ([#15](https://github.com/kmch4n/SkiSense/issues/15)). Still images always use an identity crop and draw the largest detected target. Before #15, normal video with zoom disabled rendered the panel from the first pose and no bbox or skeleton.

## 6. Acceptance considerations

Any change to crop math must preserve testable correspondence between source pixels, padded ROI, output crop and panel position. Test targets at corners and boundaries, aspect-ratio extremes, scale=1 and scale=max, lost targets over 30 frames, partial bbox clipping, no pose, zoom on/off and frame dimensions. Define whether smooth motion, target switching and overlay persistence are required **before** coding. Never infer that `SKISENSE_ZOOM_SMOOTHING` works from its name.

## 7. Optional portrait and strict-center renderer

The separate [mobile-video-and-centering.md](mobile-video-and-centering.md) defines a new source-to-output transform with a 9:16 canvas and an independent strict-center policy, implemented in `video_render.py`. Since #23 the same renderer also draws default zoomed output (§8). Its crop clamp cannot fulfill strict centering with an edge target or a changed output aspect ratio. The new renderer uses one transform for image pixels, box and landmarks, with explicit black padding when needed.

## 8. Default zoom framing (ZOOM-01, accepted to-be)

**Accepted ([#23](https://github.com/kmch4n/SkiSense/issues/23)).** *Observed before #23:* `ZoomTracker` chose the scale from the bbox **area** only (§3). For an upright skier the crop height `H/scale` became smaller than the bbox height whenever `h/w > H/(r·W)` (about 1.61 for 16:9 at `r = 0.35`), so the head, boots and skis were cut off. `draw_bbox_on_zoomed_frame` then omitted the whole target rectangle because one corner lay outside the crop (§5). Measured on `main@a94b518`: bboxes of 200×400, 150×400 and 100×250 in a 1920×1080 frame did not fit their crops.

**Scope.** Video runs with `SKISENSE_ZOOM_ENABLED=true`, `--video-format source` (the default) and no `--center-person`, in normal and fast modes, both target modes and every backend. Zoom disabled keeps the uncropped identity render. Portrait and `--center-person` output keep [mobile-video-and-centering.md](mobile-video-and-centering.md) unchanged. Still images and `compare.py` are unchanged. Target selection, analysis, scores and the best-shot ranking are unchanged; only the rendered pixels of `video_pose*.mp4` and `best_shot.jpg` change.

**Rules.** `process_video` renders these runs with `VideoRenderer` (`video_render.py`) using the source-size base rectangle `W×H` and the following policy:

1. **Requested scale.** Unchanged area rule: `clip(sqrt(W·H·r/(bw·bh)), 1, s_max)` for the visible (clipped) selected box `bw×bh`.
2. **Centre.** The selected pose's torso centre when available, otherwise the visible box midpoint (unchanged). The selected box is the matched frame's original detection, or the Kalman prediction on a coasting frame ([video-processing.md §3.3](video-processing.md#33-selected-box-geometry-matched-detection-or-prediction), [#70](https://github.com/kmch4n/SkiSense/issues/70)), so on matched frames the framed box is the rectangle that the overlay draws.
3. **Per-axis fit with a 5% margin.** The scale is capped so that, measured from the chosen centre, every edge of the visible box maps inside the safe rectangle `[0.05·W, 0.95·W] × [0.05·H, 0.95·H]` of the output (the same cap as mobile-video-and-centering.md §3).
4. **No zoom-out and no padding.** The final scale is floored at **1**. When even scale 1 cannot keep the margin (a box larger than 90% of the frame on an axis, or an off-centre torso near the frame edge), the output shows the whole frame; the box can then touch the frame edge, but it is never cropped because the visible box lies inside the source. The crop is then shifted to lie fully inside the source frame, so no black padding is rendered. The shift can reduce the margin on the side of a frame edge to zero, but it keeps the whole visible box inside the crop.
5. **Overlays.** The image, target rectangle and skeleton use the same source-to-output transform. A target rectangle that extends beyond the output is clipped to the output and drawn, not omitted. Landmarks outside the source or output are skipped (unchanged). The information panel is the existing source-size panel.
6. **Target loss.** With no usable selected box, the last rendered crop rectangle (not only its centre and scale; #63) is reused for missing-frame counts 1–29, and count 30 resets to the frame centre at scale 1 (unchanged timing). A new usable box resets the count.
7. **Edge cases.** A selected box that is non-finite, empty or entirely outside the frame counts as missing and produces no analysis for that frame. This follows the existing selection contract ([video-processing.md §3.2](video-processing.md#32-usable-tracks-and-coasting-grace)), so a usable target is never dropped by this rule.

**Compatibility.** Framing of default zoomed output changes: upright and close skiers are shown smaller, with their whole box visible; short or wide boxes keep the area-based scale. Pixels are sampled with one affine warp instead of an integer crop and resize, so even unchanged crops can differ by interpolation rounding. Output dimensions, filenames, FPS, frame count and scores are unchanged. `ZoomTracker` and `transform_point_to_zoom` remain available for compatibility and still-image drawing, but default video no longer uses them.

**Acceptance.** Deterministic tests cover aspect extremes (the four #23 cases), scale 1 and scale `s_max`, frame-edge targets (no padding, box kept inside the crop), torso centres offset from the box centre, boxes larger than the safe rectangle, the 29/30-frame hold and reset, partially visible rectangles being drawn, and a `process_video` run proving that default zoomed output goes through the renderer while zoom-off output stays the identity. Visual review on real footage must confirm the framing before claiming usability.

## 9. Stabilized framing (STAB-01)

**Accepted (to-be), 2026-12-08.** *Observed:* the renderer of §8 and [mobile-video-and-centering.md](mobile-video-and-centering.md) recomputes the crop from scratch every frame. Pose and detection jitter therefore shake the whole picture, and the torso centre, although it is the requested crop centre, leaves the canvas centre whenever the crop is shifted or padded at a source edge. On five reviewed clips the portrait crop's zoom changed by 4–12 % per frame (p95) and, with in-source clamping, the chest sat a median 8–53 output pixels off centre.

**Option.** `--stabilize` (video only, normal mode). It is an argparse error (exit 2) with `--image`, `--fast` or `--center-person`. It makes the run two-pass ([video-processing.md §8](video-processing.md#8-two-pass-rendering-vid-09)). When the run has no renderer (source format with zoom disabled) it logs a warning that it has no effect and the run stays one-pass.

**Rules.** Let `a = output_width / output_height`, `W×H` the source, `base_w` the renderer's base width (§8 for source output, [mobile-video-and-centering.md §3](mobile-video-and-centering.md#3-geometry-and-target-loss-behavior-mob-02) for portrait).

1. **Product zoom.** The `VideoRenderer` crop of each frame, computed from the same selected box and torso centre as a one-pass run, gives the wanted width `want_w = min(crop_w, base_w)`. All rules of §8 or of the portrait contract, including the zoom options, the 29-frame hold and the 30th-frame reset, apply to it.
2. **Chest centre.** The torso centre of the selected pose is moved into the camera-compensated reference frame ([ski-trajectory.md §4](ski-trajectory.md#4-camera-motion-and-segments-ski-03)), smoothed per (segment, target identity) with the gap split, Hampel filter and spline of [ski-trajectory.md §5](ski-trajectory.md#5-smoothing-and-trails-ski-04) at time scale `SKISENSE_STABILIZE_CENTER_SEC`, and mapped back into each frame. Frames inside a smoothed piece use it as the crop centre `(cx, cy)`; other frames use the product crop's centre. Smoothing in the reference frame removes pose jitter but keeps the real camera shake, so the crop follows the actual chest. Smoothing in frame pixels instead lagged the chest; a long time scale removed the skier's side-to-side turns and lost the feet in up to half of the frames.
3. **Zoom in rather than pad.** `fit_w = min(2cx, 2(W−cx), 2cy·a, 2(H−cy)·a)` is the widest crop centred on the chest that stays inside the source. `feet_w = max(feet_y − cy, 0) / 0.45 · a`, where `feet_y` is the bottom of the selected box, is the narrowest crop that keeps the feet in the upper 95 % of the output with the chest centred (`0` without a box). The width target is `min(want_w, max(fit_w, want_w / SKISENSE_STABILIZE_MAX_EXTRA_ZOOM, feet_w))`.
4. **Smooth the zoom.** `log(width)` is smoothed per run of frames with the same segment and target identity (a missing target keeps the last identity) by the cubic smoothing spline with `λ = (SKISENSE_STABILIZE_ZOOM_SEC × fps)⁴`, for runs of at least 6 frames.
5. **Final crop.** `w = min(max(smoothed width, feet_w), base_w)`, `h = w / a`, centred on `(cx, cy)` and then clamped inside the source. No black padding is ever rendered. Only when rule 3's limits or the clamp bind does the chest move off centre.

**Settings.**

| Variable | Default | Range / effect |
| --- | --- | --- |
| `SKISENSE_STABILIZE_CENTER_SEC` | `0.07` | Float [0,1]; chest smoothing time scale |
| `SKISENSE_STABILIZE_ZOOM_SEC` | `0.5` | Float [0,5]; zoom smoothing time scale; `0` disables it |
| `SKISENSE_STABILIZE_MAX_EXTRA_ZOOM` | `1.5` | Float [1,4]; how far beyond the product zoom the crop may zoom in to keep the chest centred; `1` never zooms in |

**Unchanged.** Target selection, analysis, scores, output size, filename and frame count. The overlays use the stabilized crop as their transform.

**Evidence that motivated the defaults (PoC, 2026-12-08, portrait, five clips).** Zoom change per frame p95 fell from 3.9–12.0 % to 0.2–1.8 %; the second difference of the crop centre (p95) fell from 26–85 to 3.6–7.8 output pixels; the median chest offset fell to 4.2–6.1 px; the feet left the crop in 0 % of frames (0.7 % on a broadcast clip, equal to the unsmoothed product framing); the box edge (head or poles) was clipped in up to 12 % of frames, 33 % on the broadcast clip. These are PoC numbers, not a product regression baseline.

**Acceptance.** Deterministic tests: crops always lie inside the source with the output aspect; a chest-centred crop that fits is centred within 1 px; a chest near an edge zooms in up to the extra-zoom limit; the feet limit wins over extra zoom and over smoothing; zoom jitter is reduced; runs split at a segment or target change; frames without a chest fall back to the product centre; the option rules of the CLI.

## 10. Overlay visibility options (OVL-01)

**Accepted (to-be), 2026-12-08.** Video runs (one-pass and two-pass, normal and fast, every format) accept:

| Option | Effect when given |
| --- | --- |
| `--no-box` | The selected target rectangle is not drawn. |
| `--no-skeleton` | The skeleton bones and joints are not drawn. |
| `--no-info-panel` | The information panel is not drawn. |

They change rendered pixels of the video and `best_shot.jpg` only. Analysis, scores and best-shot choice are unchanged. All are video-only (argparse error with `--image`, exit 2). Without them the drawing is unchanged. Ski overlay options are in [ski-trajectory.md §2](ski-trajectory.md#2-public-options-and-mode-matrix-ski-01).

## 11. Portrait information columns (PNL-01)

**Accepted (to-be), 2026-12-09.** *Observed:* portrait video draws the information panel as a 696×204 black banner across the top (`draw_portrait_info_panel`), and the framing keeps the selected box below y = 232 so the banner never covers the skier. The left and right edges of the 9:16 frame stay empty while the banner takes the top. The owner chose a frosted column design from two mockups (design A), then asked for the content to be split between **two columns, one at each edge**, with the joint angles on the left and the edge angle on the right, and for the **score to be left out of portrait video** because it is not yet a useful reading (2026-12-09). This section replaces the banner for **portrait output only**. The source-size panel (§5) and still images are unchanged and still show the score.

**Geometry.** In 720×1280 output pixels the left column occupies `x ∈ [14, 188)` and the right column its mirror `x ∈ [532, 706)`, both starting at `y = 150`. Each column's height follows its rows. Outside the two columns no pixel changes.

**Ground.** The frame region under each column is blurred (a Gaussian of σ = 3.5 px at quarter resolution, about σ = 14 px at full resolution) and blended with glacier blue `#10283A` at 59 % opacity, inside a rectangle with 16 px rounded corners and a 1 px light rim (`#BEE1F0` at 27 %). The frosted ground keeps the columns legible over both sky and snow without a black box.

**Rows.** Every label is a plain English phrase in sentence case:

| Column | Label | Values | Status mark |
| --- | --- | --- | --- |
| left | `Knee bend` | `L` and `R` knee angles | per side |
| left | `Hip bend` | `L` and `R` hip angles | per side |
| left | `Ankle flex` | `L` and `R` ankle angles; the row is drawn only when at least one ankle has a value in that frame. COCO-17 backends never measure ankles, so the row never appears under `yolo26`/`yolo11`; SAM 3D Body measures both, so it always appears | per side |
| right | `Shoulder tilt` | the absolute shoulder tilt | one |
| right | `Edge angle` | `L` and `R` edge-angle indicators ([edge-angle.md §3](edge-angle.md#3-display-edge-02)) with a shin glyph each | none: not graded |

- **Values** are whole degrees with `°`. A value is unavailable when its evaluation has status `info` or label `N/A` (the `angles` sentinel `0.0` is never shown) or, for the edge indicators, when it is `None` or absent; it is drawn as an en dash `–` in a dim colour.
- **Status mark:** a 2 px wide, 24 px tall bar to the left of each graded value, in the status colour: good `#60D6A0`, warning `#F2C14E`, bad `#FF7060`, unavailable `#6E8796`. Value text is snow `#F4F8FA` and labels are mist `#A6C2D2`, whatever the status, so colour never carries the number.
- **Shin glyph (the one emphasis):** per leg, a dim 46 px ground line and a dim 44 px vertical reference, and a 4 px ice-blue (`#78D6FF`) line of 44 px from the base, tilted from the vertical by the measured angle, with a dot at its tip; the value is written below in the same blue. The value is unsigned, so both glyphs lean to the right: the lean shows the size of the angle, never its direction. A missing value draws the references and a dim `–` only.
- **No score.** Portrait video draws no score, score bar or score colour. The score is still computed, stored in the analysis and used for the best shot (`best_shot.jpg` is a portrait frame and therefore shows no score either).

**Type and rendering.** The columns are drawn with Pillow (declared as `Pillow>=10.1`, HPND licence, already installed with Ultralytics). The typeface is the first available of the system fonts Bahnschrift (Windows; SemiLight labels, Regular values), DejaVu Sans (Linux) and Arial (macOS), else Pillow's built-in scalable font. No font file is bundled or downloaded; the look therefore varies by host, and a bundled open-licence font is future work that needs its own provenance and licence review. Value text shrinks, when a font is wider, until `188°` fits its half of a column. Fonts are loaded once per process, and only the columns' pixels are converted per frame.

**Framing.** The portrait safe rectangle of [mobile-video-and-centering.md §3](mobile-video-and-centering.md#3-geometry-and-target-loss-behavior-mob-02) becomes `[200, 520] × [0.05·1280, 0.95·1280]`: each column's inner edge plus a 12 px gap. The skier stays at the canvas center. Target-following portrait output (no `--center-person`) never zooms below 1, so it renders no black padding; a box too wide for the free area at scale 1, or moved by the in-source shift, may pass under a column. `--center-person` may still zoom out and pad to keep the box inside the safe rectangle. The reservation depends only on the format, not on `--no-info-panel`, as the banner's did. Stabilized framing (§9) centres the chest and does not reserve the columns, as it did not reserve the banner.

**Unchanged.** Analysis, scores, `score_version` and best-shot choice; the panel's presence rules (§5, §10); source-size and still-image panels; output names and sizes.

**Compatibility.** Portrait videos made before this change show different panels, no score, and different framing: more room above the skier, less at the sides, and no black padding in target-following output. No numeric output changes.

**Superseded drafts, same day.** A single left column (with the score) and framing that kept a 200 px left bound around the canvas center while allowing zoom below 1 put black padding above and below the skier in 25–70 % of the frames of the owner's clips (`m.MP4` 70 %, `S1040007.MP4` 25 %), which the owner rejected; a follow-up that moved the skier right of center was replaced by these two columns before implementation.

**Acceptance (deterministic, CPU, no weights or fonts required).**

1. The left column draws `Knee bend` and `Hip bend`, with `Ankle flex` after them exactly when an ankle value exists; the right column draws `Shoulder tilt` then `Edge angle`. No `Form score`, score number or `/100` is drawn.
2. Values are drawn as `107°`; unavailable metrics and edge values as `–`.
3. Only pixels inside the two columns (`[14, 188)` and `[532, 706)` in x, `[150, 1216)` in y) change, the frame centre band is untouched, and `analysis is None` changes nothing.
4. The columns are drawn with Pillow's built-in font when no system font is found.
5. Framing: without `--center-person` the scale is never below 1 and the crop always lies inside the source (no padding), for wide, full-height and source-edge boxes with zoom on and off; a box that fits stays inside `[200 − 1, 520 + 1]` in x and `y ≥ 64 − 1`. With `--center-person` a centred box stays inside `[200, 520]` and a tall box may reach the top margin.

Model and visual checks: real portrait runs of the owner's clips, reviewed for column legibility over sky and snow and overlap with the skier, and measured for black padding. Evidence is recorded in [verification-matrix.md](verification-matrix.md) under PNL-01.
