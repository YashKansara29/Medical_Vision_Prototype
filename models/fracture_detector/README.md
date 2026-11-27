# Fracture Detector Branch (FracAtlas)

## Architecture & Integration Guidelines

This directory houses optional specialized object detector weights (e.g. YOLOv8, YOLOv9) for bone fracture localization trained on FracAtlas.

### Scientific Constraints
1. **Zero Auto-Training:** This branch must NEVER be trained automatically during API or pipeline execution.
2. **Decoupled Architecture:** Inference is isolated via `OptionalDetectorAdapter`. The detector is strictly separated from `GeminiClient` and `WorkflowService`.
3. **Weight Placement:** Place trained `.pt` or `.onnx` weight files directly in this directory (e.g. `models/fracture_detector/yolov8m_fracture.pt`).
4. **No Synthetic Detections:** If weights are not present, the adapter raises an explicit error and does not fabricate detections.
