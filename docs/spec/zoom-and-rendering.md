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
- `draw_info_panel` places a semitransparent black panel at top-left, scales dimensions/fonts by `frame_width/1280`, renders knees/hips/shoulder/ankles, and places the score below. Metric status controls color: good green, warning yellow, bad red, unavailable white. The panel returns without drawing if `analysis is None`.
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
