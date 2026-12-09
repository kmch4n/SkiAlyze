# Edge-angle indicator

**Status:** Accepted (to-be), 2026-12-09. The repository owner reviewed the proof of concept (§6), asked for **one value per leg** (`L n°  R m°`) and for the values to be part of the **standard output** rather than a separate mode. **Source baseline:** `main@990ba30`. **Code:** `src/skisense/pose_analyzer.py`, `src/skisense/main.py` (source panel), `src/skisense/portrait_panel.py` (portrait columns). **Scope:** every path that runs `analyze_ski_pose` and draws the information panel: video (normal and fast, zoom on or off, `source` and `portrait`, one-pass and two-pass) and still images. `compare.py` and the Web alpha are unchanged.

## 1. Purpose and non-goals (EDGE-01)

The owner wants to see **how far each ski is tilted onto its edge**. A rough, indicative number is enough, and some noise is expected because it is inferred from monocular video.

The edge angle is the rotation of a ski about its long axis relative to the snow. That rotation is not visible in a 2D ski mask, so the indicator uses a body proxy instead: the **lateral tilt of each lower leg** (knee to ankle). A ski boot is stiff laterally, so in a front or rear view the tilt of the shin follows the edge angle of that ski closely.

Non-goals:

- Measuring the ski's own roll from segmentation or the visible ski base.
- A slope-relative angle. The snow surface normal is unknown, so the angle is relative to the image vertical (§2), not to the snow.
- Turn side, facing direction, smoothing, camera-roll or camera-pitch correction, a separate CLI option, gauge or JSON sidecar. These were explored in the PoC (§6) and remain future work (§5).
- 3D angles from SAM 3D Body. Every backend uses the same 2D computation, so values stay comparable across backends.
- Any change to detection, target selection, pose estimation, the graded metrics, the 0–100 score, `score_version` or the best-shot choice.
- Any accuracy claim before the domain validation of §4.

## 2. Measurement (EDGE-01)

`analyze_ski_pose` ([pose-scoring.md §5](pose-scoring.md#5-return-value-contract)) adds one key to its result:

```python
"edge": {"left": float | None, "right": float | None}   # degrees, 0..90
```

For each side, in the **2D ROI-pixel points** that the shoulder tilt also uses (also for 3D topologies, whose projected 2D keypoints are used):

1. The knee and ankle of that side must reach `visibility_threshold_legs`. Otherwise the value is `None`.
2. The value is the unsigned angle between the ankle→knee vector `(dx, dy)` and the image's up direction: `|atan2(dx, −dy)|` in degrees. A knee below its ankle (angle above 90°), a zero-length vector or a non-finite point gives `None`.
3. **View gate.** The lateral tilt is only readable when the camera looks roughly along the skis. When both hips and at least one hip–ankle pair are visible, `hip_width / leg_length` (hip-to-hip distance over the mean hip-to-ankle distance of the visible sides) below `EDGE_MIN_HIP_RATIO = 0.175` marks a profile view, and both values are `None`. When the gate cannot be computed (a hip or every hip–ankle pair is not visible), the values are kept.

Left and right are the pose model's anatomical labels: `left` is the skier's left leg and therefore the left ski.

The image vertical is the reference: the camera is assumed to be level. A camera held tilted adds its roll to one leg's angle and subtracts it from the other; a camera looking down from above inflates every angle (`tan(measured) ≈ tan(true) / cos(pitch)`, so a true 55° reads about 63° at a 45° pitch).

`edge` is **not graded**: it adds no entry to `evaluations` or `angles`, does not change `score` or `score_version`, and therefore cannot change the best shot.

## 3. Display (EDGE-02)

The information panel shows the two values rounded to whole degrees:

- **Source-size panel:** a row `L Edge: 52` / `R Edge: 61` in the two metric columns, between the ankle row and the score, in the panel's unavailable/informational colour (white), `N/A` for `None` or when the key is absent. The panel's size is unchanged.
- **Portrait columns:** the `Edge angle` row of the right information column ([zoom-and-rendering.md §11](zoom-and-rendering.md#11-portrait-information-columns-pnl-01)): `L 52°` and `R 61°` in ice blue, each above a shin glyph tilted by the value, `–` for `None` or when the key is absent. *Before 2026-12-09:* `Edge  L 52  R 61` at the right of the title row of the 696×204 portrait banner.

The panel is drawn wherever it is drawn today: video frames with an analysis, `best_shot.jpg` and still images. `--no-info-panel` ([zoom-and-rendering.md §10](zoom-and-rendering.md#10-overlay-visibility-options-ovl-01)) hides it with the rest of the panel. No new option, setting or output file is added.

## 4. Acceptance criteria and validation

Deterministic CPU tests without weights:

- EDGE-01: synthetic COCO-17 landmarks give 0° for a vertical shin and 30° for a shin tilted 30° to either side; each side is independent; an invisible knee or ankle, a knee below the ankle, a zero-length shin or a non-finite point give `None` for that side only; a profile below the hip ratio gives `None` for both, a missing hip keeps both; a 3D topology uses the 2D points; `evaluations`, `score` and `score_version` are identical with and without the edge measurement.
- EDGE-02: the source-size panel draws `L Edge` / `R Edge` with the rounded values and `N/A`; the portrait right column draws `Edge angle` with `°` values and `–`; an analysis without the key still draws in both.

**Domain validation** (required before the values may be called edge angles rather than an indicator): film rear follow-cam runs at the skier's height while recording shin roll with an IMU on each shin, or have an instructor annotate a few dozen frames; report per-leg mean absolute error, per-turn peak error and coverage by camera view. The recommended acceptance target is a per-turn peak error within ±8° and a per-frame mean absolute error within 10° on rear follow-cam footage.

## 5. Future work

- Temporal smoothing of the displayed values (the other panel metrics are also unsmoothed).
- Camera-roll compensation in two-pass runs, which already estimate camera motion ([ski-trajectory.md §4](ski-trajectory.md#4-camera-motion-and-segments-ski-03)), and a camera-pitch correction.
- Turn side from the skier's point of view (needs a facing estimate) and per-turn peaks.
- A machine-readable per-frame record of the values.

## 6. Proof of concept (informational)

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

Still needed: footage filmed from behind at the skier's height (follow-cam) and ground truth as in §4.
