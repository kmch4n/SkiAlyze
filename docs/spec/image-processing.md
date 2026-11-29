# Single-image processing specification

**Status:** Observed as-is. **Code:** `src/skisense/image_processor.py`; shared helpers from `main.py`. **Entry:** `process_image(image_file=None, pose_backend_name=None)`.

## 1. Input and initialization

1. Default filename is `image.jpg`; resolve it under repository `input/`.
2. Resolve the device as for video and enable the CUDA cuDNN benchmark when CUDA was selected.
3. **Accepted ([#24](https://github.com/kmch4n/SkiSense/issues/24)):** check that the image exists and that `cv2.imread` decodes it **before** constructing the backend. Either failure raises `InputError` (exit 1) without loading a model ([output-and-failure-semantics.md §3.2](output-and-failure-semantics.md#32-run-outcome-exceptions-and-exit-codes)). Then construct the chosen backend and print the device/backend banner. From here on the backend is closed in `finally`. *Observed before #24:* the backend was constructed first, and these failures returned with exit 0 without closing it.
4. Create `output/YYYYMMDD_HHMMSS/`; copy the original input **verbatim** to `image.jpg`, regardless of its source extension.
5. Load fixed YOLOv8x person detector and prepare its CUDA/MPS/CPU inference arguments.

CLI `--image` cannot be combined with `--high`, `--fast` or `--target-mode`. It **can** use any regular pose backend, subject to CUDA/gated-weight requirements for SAM3D. The image flow does not use Deep SORT, a pre-scan, target tracking, video timestamps or a dynamic zoom.

## 2. Detection and analysis

- Detect persons using the shared YOLOv8x helper with `SKISENSE_YOLO_CONFIDENCE`.
- Select the single largest bbox by `w*h` (`_pick_largest_bbox`). If no detection exists, keep the input frame with no pose overlay or score.
- If a target exists, draw its detector bbox first; call `pose_backend.estimate(frame, target_bbox)`, where the backend pads the ROI and returns normalized landmarks and an analysis.
- On successful pose estimation, render the topology-specific skeleton and info panel. On failure, retain the detector bbox only.
- Use identity `zoom_info = {'center': (width/2,height/2), 'scale': 1.0, 'crop': (0,0,width,height)}` so rendering helpers convert ROI points into absolute image pixels.

Although `SKISENSE_ZOOM_ENABLED` is a video setting, still-image output does not use the `ZoomTracker`. ROI CLAHE and horizontal-flip TTA, when enabled, apply to YOLO pose backends in ROI mode; SAM3D ignores those settings.

## 3. Output, errors and cleanup

The code calls `cv2.imwrite(image_pose.jpg, output_frame, [cv2.IMWRITE_JPEG_QUALITY,95])`. **Accepted (#24):** a `False` result, or a failed input copy, raises `OutputError` (exit 1). Other exceptions, for example during estimation, propagate after the backend is closed. The completion message is logged only on success. The input image copy is named `image.jpg` even if the original is a PNG or WebP, so its extension may not identify its real format. A collision is possible when multiple runs create the same timestamped output folder in one second ([#27](https://github.com/kmch4n/SkiSense/issues/27)).

`process_image` returns no structured object; failures are reported through the §3.2 exceptions. There is no best-shot selection, image confidence file, exported joint-angle JSON or per-person output list. See [output-and-failure-semantics.md](output-and-failure-semantics.md).

## 4. Requirements for changes

Any change to largest-person selection, image input handling, output naming, confidence threshold, backend choice or error reporting requires an updated specification **before** implementation, including acceptance tests for no detections, corrupt files, non-JPEG inputs, multiple people and failed image writes. Shared drawing/pose changes must also update [pose-backends-and-data-contracts.md](pose-backends-and-data-contracts.md), [pose-scoring.md](pose-scoring.md), or [zoom-and-rendering.md](zoom-and-rendering.md), as applicable.
