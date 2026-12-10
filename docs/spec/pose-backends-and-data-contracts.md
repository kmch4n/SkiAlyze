# Pose backends and data contracts

**Status:** Observed as-is, except where a section is marked Accepted. **Code:** `src/skialyze/backends/`, `pose_topology.py`, `pose_analyzer.py`, `preprocessing.py`.

## 1. Supported engines and selection

| Name | Constructor | Checkpoint default | Topology | Coordinate basis | Hardware |
| --- | --- | --- | --- | --- | --- |
| `yolo26` (default) | `Yolo11Backend` with alternate model filename/display name | `yolo26x-pose.pt` | `COCO_17`, 17 joints | 2D, padded ROI-normalized | CPU, MPS, CUDA |
| `yolo11` | `Yolo11Backend` | `yolo11x-pose.pt` | `COCO_17`, 17 joints | 2D, padded ROI-normalized | CPU, MPS, CUDA |
| `sam3d` | `Sam3dBackend` | `facebook/sam-3d-body-dinov3` | `MHR_BODY`, 63 entries | 2D ROI-normalized + inferred 3D camera coordinates | CUDA **only** |
| `rtmw3d` | `Rtmw3dComparisonBackend` | rtmlib default | `WHOLEBODY_133` | Projected 2D full-frame; raw 3D unverified | Comparison only |

`AVAILABLE_POSE_BACKENDS` from `config.py` drives `backends.AVAILABLE_BACKENDS`, the CLI choice list and `get_backend` resolution. RTMW3D is **not** in this list and must not be introduced as a normal analysis backend without specifying a validated coordinate/score contract.

`get_backend(running_mode, device, use_gpu, device_str, backend)` constructs the concrete model lazily; `running_mode` exists for interface compatibility and is not used in the dispatch decision. The named YOLO26 engine reuses the class named `Yolo11Backend` and changes `model_filename` and `display_name`.

## 2. Abstract and operational interfaces

`PoseBackend` formally requires:

```python
estimate(frame, bbox, timestamp_ms=None) -> (landmark_entry | None, analysis | None)
close() -> None  # base implementation is a no-op
```

Both regular concrete classes also implement `estimate_full_frame(frame) -> list[(entry, analysis)]`. **This method is not declared abstract in `PoseBackend`**, so `process_video` checks `hasattr` in fast mode. The signatures are Python interfaces, not strict runtime-enforced schemas. Both backends are stateless per frame; timestamp is accepted but unused.

### Landmark entry (normal ROI mode)

```python
{
  "landmarks": list[object],                # .x/.y/.visibility; backend-specific extras
  "bbox": (px, py, pw, ph),                # padded ROI, original-frame pixels
  "detection_bbox": (x, y, w, h),         # original detector bbox
  "torso_center": (cx, cy) | None,         # ROI-relative pixels
  "shoulder_center": (cx, cy) | None,      # ROI-relative pixels
  "hip_center": (cx, cy) | None,           # ROI-relative pixels
  "topology": PoseTopology,                # COCO_17 or MHR_BODY
}
```

The backend's `estimate` returns `(None, None)` when it cannot produce a usable person/analysis. `analysis` has the schema in [pose-scoring.md](pose-scoring.md). The entry's `bbox` is **not** the same as `detection_bbox` in ROI mode. In full-frame YOLO mode `bbox=(0,0,frame_width,frame_height)` and `detection_bbox` is a per-person box; SAM3D's fast path uses one keypoint-derived box as both and sets `bbox_source = "keypoints"` (§5.1). Consumers must use the correct key for scoring, target association or rendering.

Landmarks use normalized **padded-ROI** `x/y`, not absolute frame pixels. Compute frame pixels as `bbox.x + landmark.x*bbox.w` and similarly for y. Visibility is a YOLO per-keypoint model score or a SAM3D **synthetic placeholder**, not a calibrated cross-backend probability. SAM3D landmark shims additionally expose `x3d/y3d/z3d` and a `z` depth alias; YOLO shims have `z=0`. Full-frame YOLO entries can also carry `confidence` (detected-person confidence).

### SAM3D-only entry fields

Normal ROI inference additionally attaches `joints_3d`, `mesh_vertices`, `mhr_params` (`body_pose`, `shape`, `scale`) and `camera_params` (`focal_length`, `translation`) from the upstream output. Fast inference attaches `joints_3d`, `mesh_vertices` and `bbox_source`, **not** the parameter dictionaries. These extras are kept in memory: `run.py` does not serialize a mesh or 3D angle file. Compare export serializes available `joints_3d` only.

## 3. Topology contract

`PoseTopology` has `name`, `num_landmarks`, semantic `indices`, drawing `connections`, `leg_indices`, `lr_swap_pairs`, `has_foot`, and `is_3d`.

| Semantic joint | COCO-17 index | MHR_BODY index |
| --- | ---: | ---: |
| Left / right shoulder | 5 / 6 | 5 / 6 |
| Left / right hip | 11 / 12 | 9 / 10 |
| Left / right knee | 13 / 14 | 11 / 12 |
| Left / right ankle | 15 / 16 | 13 / 14 |
| Left / right big toe | Not available | 15 / 18 |
| Left / right elbow | 7 / 8 (render edges) | 7 / 8 |
| Left / right wrist | 9 / 10 (render edges) | 62 / 41 |

`COCO_17`: `name='coco17'`, `num_landmarks=17`, `has_foot=False`, `is_3d=False`. `MHR_BODY`: `name='mhr_body'`, `num_landmarks=63`, `has_foot=True`, `is_3d=True`. MHR includes head/torso, arms and feet; indices between 21 and 62 include hand-finger slots largely unused by the application. The UI nickname **"MHR-21" does not mean the returned array contains 21 entries**.

`lr_swap_pairs` permits YOLO flip-TTA coordinate restoration. `leg_indices` selects the lower visibility threshold. The drawing connections are backend-specific and should not be replaced with a shared hard-coded skeleton.

## 4. YOLO11/YOLO26 ROI inference

`Yolo11Backend.estimate(frame, bbox)`:

1. Reject source bboxes with nonpositive width/height; compute padding `int(width*ROI_PADDING_RATIO)` and `int(height*ROI_PADDING_RATIO)`, clip padded crop to image boundaries; reject zero-sized or empty ROI.
2. Optionally apply CLAHE **only on that ROI**.
3. Invoke Ultralytics pose with `conf=YOLO_POSE_CONFIDENCE`, `device=cpu/mps/0` and FP16 only on CUDA, requested as `quantize=16` (`quantize=None` otherwise), never with the deprecated `half` argument ([cli-and-configuration.md §5.1](cli-and-configuration.md#51-ultralytics-inference-precision-dev-02), DEV-02).
4. **Person association (accepted, [#64](https://github.com/kmch4n/SkiAlyze/issues/64)).** When a requested target box is supplied (always the case for `estimate`), compute the IoU of every pose box with the requested original box in ROI pixels, **including when the ROI holds a single pose box**. Use the pose box with the greatest IoU only if that IoU is at least `ROI_MATCH_MIN_IOU = 0.3`; otherwise the pass yields no landmarks. When no requested target is supplied, use the greatest model confidence (unchanged).
5. Convert `keypoints.xyn` and `keypoints.conf` to 17 normalized landmark shims; if keypoint confidence is missing, set all visibility to 1.0.
6. If flip TTA is enabled, run one more inference on a horizontally flipped ROI, swap left/right indices, invert x, and independently retain the more visible landmark at each index. This **does not** enforce a physically coherent set of joints.
7. Analyze 2D skeleton and return the padded ROI entry with original `detection_bbox`.

If the original-orientation pass yields no landmarks under step 4, `estimate` returns `(None, None)` and the flipped pass is not used on its own. If only the flipped pass yields none, the original landmarks are used without merging.

**Rationale and evidence for step 4.** A padded ROI can contain a bystander. Before #64 (*observed*): a single pose box was accepted whatever its overlap, and with several boxes and zero overlap the nearest centre won with no distance limit, so a bystander's skeleton, score and torso centre were reported for the requested person. On three private real clips (YOLO26, CUDA, 2026-12-08; 3,495 ROI pose calls including flip passes), the box chosen for the requested person had IoU ≥ 0.55 at the 1st percentile (medians 0.92–0.96); calls with IoU < 0.3 occurred only in a multi-person clip (10 calls). With the gate in place that clip had 9 rejected calls, and their crops showed neighbouring skiers or body/pole fragments rather than the requested skier (*verified* by manual inspection, one clip). `0.3` leaves a wide margin below true matches. It is a fixed constant, not a setting.

**Compatibility.** Frames whose only pose candidate overlaps the requested box with IoU < 0.3 now have no pose: the video keeps the detector box without skeleton or score, a still image keeps its bbox, and comparison records the YOLO column as `no_pose`. Analysed-frame counts and best shots can change in multi-person footage. Full-frame inference (`estimate_full_frame`), SAM3D and scoring are unchanged.

`estimate_full_frame` instead performs one YOLO-Pose call over the entire frame and emits all analysable people, each with normalized full-frame coordinates and a detector bbox (`full_frame_strategy = "full-frame multi-person pose detection"`, `full_frame_multi_person = True`; [video-processing.md §5.1](video-processing.md#51-full-frame-strategy-and-the-sam3d-single-person-whole-image-mode-vid-04)). **Full-frame YOLO path does not apply ROI CLAHE or flip TTA**. Missing or degenerate pose boxes can fall back to a full-frame bbox.

Weight handling: first look for `models/<pose checkpoint>`. If absent, move a same-named checkpoint found in the process working directory or temporarily change `os.getcwd()` to `models/` to trigger Ultralytics download. This global working-directory mutation is not thread-safe. Closing the backend drops its model reference; it does not guarantee immediate GPU memory reclamation.

## 5. SAM 3D Body inference

`Sam3dBackend` rejects a resolved device other than `cuda`. It inserts `external/sam-3d-body/` into `sys.path` when present, imports `sam_3d_body` directly, loads gated Hugging Face weights with `load_sam_3d_body_hf`, and creates `SAM3DBodyEstimator` with `human_detector=None`, `human_segmentor=None`, `fov_estimator=None`. Hand refinement selects inference type `full`; default `body` skips it. External setup details: [../sam3d_setup.md](../sam3d_setup.md).

Upstream `process_one_image` prints a banner to **stdout** (`####### Please make sure the input image is in RGB format`) on every call with an ndarray. When `SKIALYZE_DEBUG=false`, every upstream call in `estimate` and `estimate_full_frame` runs with Python-level stdout redirected to a discarded buffer; with `SKIALYZE_DEBUG=true` stdout passes through ([#67](https://github.com/kmch4n/SkiAlyze/issues/67), OUT-05). Native writes to fd 1 are not captured.

In ROI mode, SkiAlyze still passes the **entire RGB frame**, plus a **single padded `xyxy` box**, to the estimator. It converts the first result's projected 2D joints to padded-ROI normalized `x/y` and first 63 MHR joints to camera-space 3D; unsupported/unused hand slots receive visibility 0.0, used joints receive visibility 1.0. It requires 2D and 3D arrays with at least 63 rows. It then scores with the MHR topology.

In full-frame mode (`--fast`), no box or detector is supplied, so the upstream estimator infers from a single image-sized box `[0, 0, width, height]`. This is a **single-person whole-image mode**, not multi-person detection ([video-processing.md §5.1](video-processing.md#51-full-frame-strategy-and-the-sam3d-single-person-whole-image-mode-vid-04), [#16](https://github.com/kmch4n/SkiAlyze/issues/16)). Every person upstream returns is processed (normally one); the box of each entry comes from its keypoints (§5.1), never from the upstream `bbox`. The class attributes are `full_frame_strategy = "whole-image single-person box (no person detector; use single-person clips)"` and `full_frame_multi_person = False`. Supplying real person boxes in this path requires a new detection/association specification and GPU integration evidence.

### 5.1 Full-frame keypoint box (VID-04)

**Status:** Accepted ([#16](https://github.com/kmch4n/SkiAlyze/issues/16)). For each upstream person in `estimate_full_frame`:

1. Read `pred_keypoints_2d` (full-frame pixels), the same array `_build_landmarks` uses. Consider only the joints SkiAlyze consumes: the `MHR_BODY` indices and connection endpoints within the first 63 joints, which are the joints with visibility 1.0 (§5).
2. A joint is **usable** when both coordinates are finite and it lies inside the frame, `0 ≤ x ≤ W` and `0 ≤ y ≤ H`. With fewer than 2 usable joints, or when the person has no 2D/3D keypoint array of at least 63 rows, the person produces no entry.
3. Take the usable joints' extent `[x_min, x_max] × [y_min, y_max]`, expand it by `KEYPOINT_BBOX_MARGIN = 0.1` of the extent width on the left and right and of the extent height on the top and bottom, clip to the frame, and round outward to integers: `px = floor(max(0, x_min − m_x))`, `x2 = ceil(min(W, x_max + m_x))`, `pw = x2 − px`, likewise for `y`. When `pw ≤ 0` or `ph ≤ 0`, the person produces no entry.
4. The entry's `bbox` and `detection_bbox` are both `(px, py, pw, ph)`, and `bbox_source = "keypoints"`. Landmarks are normalised to this box (`(x − px) / pw`, `(y − py) / ph`); joints outside it, including unusable joints, keep their out-of-range normalised value. `analyze_ski_pose` receives `pw`, `ph`. The entry also carries `joints_3d` and `mesh_vertices`, as before.

The margin leaves room for the head, hands and skis beyond the outermost joints, so the box approximates a detector box and the `longest` IoU match of [video-processing.md §3.1](video-processing.md#31-target-selection-contract) stays meaningful. ROI-mode entries do not carry `bbox_source`.

**Observed before #16 (`main@2dd88fc` and earlier):** the entry copied the upstream `bbox`, which is the whole image in this path, and skipped a person without one.

Model-based 3D coordinates are inferred from a single RGB image, not directly measured. SAM3D exposes no per-joint visibility probability through this integration: the fixed 1.0 visibility of used points means both configured thresholds have no practical filtering effect for those joints, including when they are occluded.

## 6. RTMW3D comparison adapter

`Rtmw3dComparisonBackend` uses `rtmlib.Wholebody3d(backend='onnxruntime', device=...)`; it expects arrays shaped `(N,133,2)` plus `(N,133)` confidence. It finds a person near the target box based on visible torso points (falling back to 23 body points), rejects distant matches, emits projected full-frame `WHOLEBODY_133` 2D landmarks, optionally records raw model 3D coordinates, and returns `(entry, None)`. **No skiing score** is produced: the 3D coordinate frame is unverified and cannot be treated as equivalent to MHR.

## 7. Compatibility and acceptance criteria for extensions

A new backend must specify topology counts and names, ordering, left/right swaps, coordinate origin/units/frame, bbox semantics, visibility meaning, failure behavior, full-frame capability and resource cleanup. It must provide deterministic normalization tests, model-independent analyzer tests and separate actual-model validation. A backend switching change must address score comparability, weight licensing, device fallback, install documentation and any serializable JSON format impacts.
