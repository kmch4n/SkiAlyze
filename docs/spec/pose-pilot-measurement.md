# ROI versus full-frame pilot measurement (BENCH-01)

**Status:** Proposed research tooling for [Issue #9](https://github.com/kmch4n/SkiAlyze/issues/9). Does not change inference, scoring, or the active default. The pilot is not a completed benchmark.

## Prepare one paired record per annotated frame

Use footage you are allowed to analyze. Do not commit footage or annotations here. Save a run manifest alongside the local records with the source revision, ordered frame IDs/sequences, model and weight digest, device, software versions, detector boxes, ROI padding, instance/joint thresholds, and evaluation strata. Begin with YOLO26, no CLAHE or flip TTA, a single checkpoint/device and identical decoded frames. Store predictions in original pixel coordinates: ROI coordinates use the **padded** crop basis returned in `bbox`, not the unpadded input `detection_bbox`; full-frame coordinates use the full frame. Record left/right in COCO-17 anatomical order.

Before revealing which method produced each prediction, review target identity and label `correct`, `wrong`, `ambiguous`, or `missing`. The ROI output's `detection_bbox` is the original detector input, not proof that the pose recovered inside it belongs to the target. Do not infer correct identity just from that box. Record `null` for hidden/unlabeled ground-truth joints and for missing or below-threshold prediction joints; do not encode them as coordinates [0, 0].

Provide a JSON array whose rows contain:

| Field | Value |
| --- | --- |
| `frame_id` | Stable unique string, e.g. sequence and decoded frame index |
| `target_bbox_diagonal_px` | Positive finite diagonal of the annotated target box in source pixels |
| `visible_joints` | 17 COCO-17 slots: original-pixel [x, y] or null |
| `roi`, `full_frame` | Objects with `state`; correct rows must have `joints` with 17 pixel-pair or null slots; other rows omit joints |

Run `python tools/score_pose_pilot.py local-pairs.json` from the project root. Report target outcome counts over all frames and visible joint coverage over all eligible annotated joints. Normalize Euclidean errors by the annotated box diagonal. Report both the per-method median across its available correct predictions and median paired delta (ROI minus full-frame) only on jointly covered frame/joint pairs. Empty denominators are null, not zero. Do not use paired error in isolation: a method can look accurate by missing difficult cases.

Run separate strata rather than pooling unrelated views. The evaluator does not acquire datasets, perform inference, infer identity, measure timing/VRAM or temporal jitter, validate scores, or produce a backend recommendation. Keep preprocessing/pipeline timings separate in the experiment record. Sparse still annotations cannot establish jitter, turns, best-shot quality or real edge angle. These synthetic tests verify arithmetic and denominator handling only.
