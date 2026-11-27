# Chest Detector Branch (VinDr-CXR)

## Architecture & Integration Guidelines

This directory houses optional specialized object detector weights (e.g. YOLOv8, YOLOv9, RT-DETR) for thoracic pathology localization trained on VinDr-CXR.

### Scientific Constraints
1. **Zero Auto-Training:** This branch must NEVER be trained automatically during API or pipeline execution.
2. **Decoupled Architecture:** Inference is isolated via `OptionalDetectorAdapter`. The detector is strictly separated from `GeminiClient` and `WorkflowService`.
3. **Weight Placement:** Place trained `.pt` or `.onnx` weight files directly in this directory (e.g. `models/chest_detector/yolov8x_chest.pt`).
4. **No Synthetic Detections:** If weights are not present, the adapter raises an explicit error and does not fabricate detections.
