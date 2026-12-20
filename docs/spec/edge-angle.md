# Edge-angle indicator

**Status:** Accepted (to-be), 2026-12-09. The repository owner reviewed the proof of concept (§8), asked for **one value per leg** (`L n°  R m°`) and for the values to be part of the **standard output** rather than a separate mode. On the same day the owner asked for the **lean direction** to be visible, because the always-right-leaning glyphs looked wrong in turns to the other side, and for more tracking information in portrait video: the whole-body inclination, the angulation, a turn count with the turn side and a short edge-angle trace (§2 to §5). **Source baseline:** `main@990ba30`. **Code:** `src/skialyze/pose_analyzer.py`, `src/skialyze/main.py` (source panel), `src/skialyze/portrait_panel.py` (portrait columns), `src/skialyze/lean_history.py` (turn count and trace). **Scope:** every path that runs `analyze_ski_pose` and draws the information panel: video (normal and fast, zoom on or off, `source` and `portrait`, one-pass and two-pass) and still images. `compare.py` and the Web alpha are unchanged.

## 1. Purpose and non-goals (EDGE-01)

The owner wants to see **how far each ski is tilted onto its edge**. A rough, indicative number is enough, and some noise is expected because it is inferred from monocular video.

The edge angle is the rotation of a ski about its long axis relative to the snow. That rotation is not visible in a 2D ski mask, so the indicator uses a body proxy instead: the **lateral tilt of each lower leg** (knee to ankle). A ski boot is stiff laterally, so in a front or rear view the tilt of the shin follows the edge angle of that ski closely.

Non-goals:

- Measuring the ski's own roll from segmentation or the visible ski base.
- A slope-relative angle. The snow surface normal is unknown, so the angle is relative to the image vertical (§2), not to the snow.
- Facing direction, smoothing of the displayed values, camera-roll or camera-pitch correction, a separate CLI option or a JSON sidecar. These were explored in the PoC (§8) and remain future work (§7). The turn side of §5 is the **screen** direction of the lean, not the skier's own left or right.
- 3D angles from SAM 3D Body. Every backend uses the same 2D computation, so values stay comparable across backends.
- Any change to detection, target selection, pose estimation or the per-metric evaluations. The aggregate score and best-shot selection are retired by [SNS-02](portrait-default-and-score-retirement.md).
- Any accuracy claim before the domain validation of §6.

## 2. Measurement (EDGE-01)

`analyze_ski_pose` ([pose-scoring.md §5](pose-scoring.md#5-return-value-contract)) adds one key to its result:

```python
"edge": {"left": float | None, "right": float | None}   # degrees, -90..90
```

For each side, in the **2D ROI-pixel points** that the shoulder tilt also uses (also for 3D topologies, whose projected 2D keypoints are used):

1. The knee and ankle of that side must reach `visibility_threshold_legs`. Otherwise the value is `None`.
2. The value is the **signed** angle between the ankle→knee vector `(dx, dy)` and the image's up direction: `atan2(dx, −dy)` in degrees. It is positive when the knee is to the right of its ankle **on screen** and negative when it is to the left, so the sign is the screen direction of the lean, independent of which way the skier faces. A knee below its ankle (magnitude above 90°), a zero-length vector or a non-finite point gives `None`. *Before 2026-12-09 (PR #92):* the unsigned magnitude `|atan2(dx, −dy)|`, 0..90.
3. **View gate.** The lateral tilt is only readable when the camera looks roughly along the skis. When both hips and at least one hip–ankle pair are visible, `hip_width / leg_length` (hip-to-hip distance over the mean hip-to-ankle distance of the visible sides) below `EDGE_MIN_HIP_RATIO = 0.175` marks a profile view, and both values are `None`. When the gate cannot be computed (a hip or every hip–ankle pair is not visible), the values are kept.

Left and right are the pose model's anatomical labels: `left` is the skier's left leg and therefore the left ski.

The image vertical is the reference: the camera is assumed to be level. A camera held tilted adds its roll to every signed value (and so to one side's magnitudes while subtracting it from the other's); a camera looking down from above inflates every angle (`tan(measured) ≈ tan(true) / cos(pitch)`, so a true 55° reads about 63° at a 45° pitch).

`edge` is **not graded**: it adds no entry to `evaluations` or `angles`. It remains an independent turn/lean indicator.

## 3. Display (EDGE-02)

The information panel shows the two values rounded to whole degrees:

- **Source-size panel:** a row `L Edge: 52` / `R Edge: 61` below the ankle row in the two metric columns, in the panel's unavailable/informational colour (white), `N/A` for `None` or when the key is absent. The values are **magnitudes** (the sign is not shown).
- **Video columns:** the `Edge angle` row of the right information column ([zoom-and-rendering.md §11](zoom-and-rendering.md#11-portrait-information-columns-pnl-01), [§12](zoom-and-rendering.md#12-source-size-video-columns-pnl-02)): `L 52°` and `R 61°` (magnitudes) in ice blue, each below a shin glyph that **leans the same way as the shin on screen** by the measured angle, `–` for `None` or when the key is absent. *Before PR #92:* `Edge  L 52  R 61` at the right of the title row of the 696×204 portrait banner. *In PR #92:* both glyphs always leaned right.

The panel is drawn on video frames with an analysis and on annotated still images. `--no-info-panel` ([zoom-and-rendering.md §10](zoom-and-rendering.md#10-overlay-visibility-options-ovl-01)) hides it with the rest of the video panel. No new option, setting or output file is added.

## 4. Body lean (EDGE-03)

`analyze_ski_pose` adds a second ungraded key, computed from the same 2D ROI-pixel points and with the same sign convention as `edge` (positive = leaning right on screen):

```python
"lean": {"inclination": float | None, "angulation": float | None}   # degrees
```

The midpoints use both points of a pair: the **ankle** and **hip** midpoints need both ankles and both hips at `visibility_threshold_legs`, the **shoulder** midpoint both shoulders at `visibility_threshold`. `tilt(a→b)` is the signed angle of the vector from `a` to `b` from the image's up direction, `None` above 90° in magnitude, for a zero-length vector or a non-finite point (the rule of §2).

- **Inclination** = `tilt(ankle midpoint → shoulder midpoint)`: how far the whole body leans into the turn. `None` when either midpoint is missing.
- **Angulation** = `(leg − torso) × side`, where `leg = tilt(ankle midpoint → hip midpoint)`, `torso = tilt(hip midpoint → shoulder midpoint)` and `side = +1` when `leg ≥ 0`, else `−1`. Positive means the upper body is more upright than the legs (the legs are angulated into the turn); negative means the upper body leans further into the turn than the legs. `None` when any midpoint is missing.
- The **view gate** of §2 applies: a profile view gives `None` for both.

`lean` is not graded, like `edge`. Both video formats show it in the frosted columns ([zoom-and-rendering.md §11](zoom-and-rendering.md#11-portrait-information-columns-pnl-01), [§12](zoom-and-rendering.md#12-source-size-video-columns-pnl-02)): `Inclination` as a magnitude with a small glyph leaning the same way on screen, `Angulation` as a signed value (`-` for negative). Still images do not show it.

## 5. Turn count and edge trace (EDGE-04)

Both video formats keep a short per-run history of the edge indicator in `LeanHistory` (`lean_history.py`), created once per run with the source frame rate and updated **once per output frame** before the information columns are drawn, also on frames without an analysis. The history depends only on the analyses already rendered, so it does not change detection or target selection. Still images keep no history.

- **Lean signal:** the mean of the available signed `edge` values of the frame's analysis; `None` when there is no analysis or no edge value.
- **Turn side:** the lean signal is smoothed with an exponential moving average, `α = 1 − exp(−1 / (0.1 s · fps))`; a frame with `None` leaves the average unchanged, and a gap longer than 0.5 s clears it so that the next value starts it afresh. The side becomes `right` when the average reaches `+10°` and `left` when it reaches `−10°`, and stays otherwise (hysteresis). Every change to a side other than the current one, including the first, starts a new turn: the turn count increases by one. The side is the **screen** direction: in a front view a skier leaning to screen-left is turning to their own right.
- **Trace:** the last `round(3 s · fps)` (at least 2) raw lean-signal values, `None` included.
- **Display:** the right video column shows `Turn` with the count and the side word (`left` / `right`), `–` before the first turn, and an `Edge, last 3 s` trace whose horizontal position is the lean signal (`±60°` at the edges, clipped, `0°` on a centre line, faint lines at `±30°`) and whose vertical position is time, the newest value at the top. Gaps break the line.

**Accepted (to-be), 2026-12-20:** The right column places this turn and trace pair first, above `Edge angle` and `Inclination` ([PNL-01](zoom-and-rendering.md#11-portrait-information-columns-pnl-01)). This changes presentation order only. The history update cadence, three-second window, missing-data gaps and turn side/count rules above remain unchanged. Keep the trace at the same vertical position when edge or inclination is unavailable on adjacent frames; do not substitute a prior measurement.

## 6. Acceptance criteria and validation

Deterministic CPU tests without weights:

- EDGE-01: synthetic COCO-17 landmarks give 0° for a vertical shin, +30° for a shin whose knee is 30° to the right of its ankle on screen and −30° for one 30° to the left; each side is independent; an invisible knee or ankle, a knee below its ankle, a zero-length shin or a non-finite point give `None` for that side only; a profile below the hip ratio gives `None` for both, a missing hip keeps both; a 3D topology uses the 2D points; `evaluations` are identical with and without the edge measurement, and aggregate score keys are absent.
- EDGE-02: both video formats draw `Edge angle` with `°` magnitudes and `–` in the right column, and each glyph's tip lies on the side of its reference line that the sign gives; an analysis without the key still draws the unavailable state. Still images retain the historical `L Edge` / `R Edge` panel presentation.
- EDGE-03: a body leaning 20° to either side gives an inclination of ±20°; legs at +30° and an upright torso give an angulation of +30°, legs at −30° and a torso at −40° give −10°; a hidden shoulder, hip or ankle gives `None` for what needs it; the profile gate clears both; per-metric evaluations are unchanged.
- EDGE-04: a sequence of signed edge values crossing `±10°` counts turns with the right sides and ignores excursions between the thresholds; `None` frames hold the state and a gap over 0.5 s clears the average; the trace keeps the last `round(3 · fps)` values; both video formats draw `Turn`, the count and side, `–` before the first turn, and the trace.

**Domain validation** (required before the values may be called edge angles rather than an indicator): film rear follow-cam runs at the skier's height while recording shin roll with an IMU on each shin, or have an instructor annotate a few dozen frames; report per-leg mean absolute error, per-turn peak error and coverage by camera view. The recommended acceptance target is a per-turn peak error within ±8° and a per-frame mean absolute error within 10° on rear follow-cam footage. Inclination, angulation and the turn count have no ground truth either; the turn count should be checked against hand-counted turns on the owner's clips.

## 7. Future work

- Temporal smoothing of the displayed values (the other panel metrics are also unsmoothed).
- Camera-roll compensation in two-pass runs, which already estimate camera motion ([ski-trajectory.md §4](ski-trajectory.md#4-camera-motion-and-segments-ski-03)), and a camera-pitch correction.
- Turn side from the skier's point of view (needs a facing estimate) and per-turn peaks.
- A machine-readable per-frame record of the values.

## 8. Proof of concept (informational)

Run on 2026-12-09 by `poc/edge_angle/run_edge_poc.py` (git-ignored). It replays the cached pass-1 records of the ski-tracking PoC ([ski-trajectory.md §9](ski-trajectory.md#9-proof-of-concept-evidence-informational): YOLO26x-Pose COCO-17 keypoints, PoC target heuristic, similarity camera motion) through the earlier draft of this contract, so no model ran again. That draft showed **one** value (the mean of both shins), signed by the skier's facing, smoothed over 0.1 s and gated by the hip ratio; the owner then chose the per-leg display of §3. The median difference between the two shins below shows how much the per-leg values differ. There is **no ground truth**: the numbers describe coverage and internal consistency, not accuracy, and are not a regression baseline.

| Clip | Frames | Measured | Reliable | Facing (measured frames) | Turns, in order | Median turn peak of the mean, right / left turns | Jitter raw → smoothed (°/frame) | Median left–right shin difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 720p handheld, 30 fps | 255 | 92.9 % | 91.8 % | front 237 | L L R L R L R | 77° / 66° | 4.9 → 4.0 | 9.3° |
| 1080p60 handheld | 1260 | 100 % | 96.5 % | front 1222, rear 37 | R L R L R L R L R L R L R | 60° / 64° | 1.6 → 1.2 | 12.2° |
| 720p slalom gates | 400 | 98.5 % | 90.8 % | front 394 | R L R L R L R L R | 48° / 53° | 2.7 → 2.1 | 17.2° |
| 1080p broadcast | 300 | 71.0 % | 70.7 % | front 212 | L R L R R | 39° / 65° | 1.6 → 0.9 | 7.3° |
| 720p60, two skiers | 400 | 99.0 % | 98.0 % | front 396 | L R L R R L L R L R L | 64° / 63° | 4.0 → 2.7 | 10.9° |

Findings:

1. **Rhythm and sides.** The indicator follows each turn as a clean wave and the turns alternate as expected on the two longest clips. On the rendered frames, the gauge's lean direction and the R / L label matched the visible body lean in every frame inspected. Repeated sides (`L L`, `R R`) occur where the target switched or a gap split a turn.
2. **Facing.** All five clips were filmed from below or in front of the skier, and facing was `front` on 99–100 % of frames. The 37 `rear` frames at the start of the 1080p60 clip are an error that flipped the sign of the first 0.6 s. No rear follow-cam footage was available, so rear-view facing and the method's best view are **untested**.
3. **Magnitudes are high.** Median turn peaks of 48–77° exceed typical recreational edge angles. Two clips are filmed from above, where camera pitch inflates the tilt (§2); in occluded or small frames the knee keypoint drifts, which also inflates it (seen at the slalom gates). The absolute numbers are therefore not trustworthy yet; comparisons within one clip (left against right turns, turn against turn) are more meaningful.
4. **View from the skis fails.** Classifying the view by the skis' image angle labelled 96 % or more of the gated frames as side views, including clear front views: a camera low relative to the snow foreshortens skis that point at it. The hip-ratio gate of §2 is used instead; it is lenient and kept 71–98 % of frames.

Still needed: footage filmed from behind at the skier's height (follow-cam) and ground truth as in §6.
