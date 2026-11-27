# Phase 8 — Visual Evidence and Anatomical Localization Documentation

> **Research Prototype** — Visual evidence visualization, coordinate validation, IoU evaluation, and specialized detector feasibility assessment.

---

## 1. Critical Distinctions in Scientific Integrity

To maintain scientific integrity and prevent hallucinations from being mistaken for ground truth, this framework strictly separates three visual categories:

### A. Ground-Truth Reference Annotations (`[REF]`)
- **Source:** Provided exclusively by dataset board-certified radiologists (e.g. VinDr-CXR 3-radiologist consensus, FracAtlas expert annotations).
- **Visual Styling:** **Solid Emerald Green** lines (`#00C853`), 3px thickness, labeled with explicit `REF [GROUND TRUTH]: <Label>` badge.
- **Rule:** **NEVER displayed as AI predictions.** Ground truth reference records cannot be approximate (`is_approximate=False`).

### B. Model-Predicted Localizations (`[AI PRED]`)
- **Source:** Produced by an AI model (Gemini 2.5 Flash VLM heuristic ROI or specialized YOLO detector).
- **Visual Styling:** **Dashed Amber Orange** lines (`#FF8F00`), 2px thickness with 14px dash / 8px gap spacing, labeled with `AI PRED [APPROX]: <Label> [<Laterality>]`.
- **Rule:** Explicitly marked as approximate. Never represented as clinically verified truth.

### C. Evidence Maps (`[EVIDENCE MAP]`)
- **Source:** Continuous spatial probability/salience maps generated over the image canvas using soft Gaussian radial weighting centered on model regions of interest.
- **Visual Styling:** Rendered in a dedicated fourth panel using the `turbo` colormap blended with the original radiograph.

---

## 2. Coordinate Conventions & Validation Rules

### Internal Representation: PASCAL VOC Format
All bounding boxes are stored as `[xmin, ymin, xmax, ymax]`:
- `xmin, ymin`: Top-left corner coordinates.
- `xmax, ymax`: Bottom-right corner coordinates.

### Coordinate Spaces
1. **Normalized Space (`[0.0, 1.0]`):** Primary storage representation. Independent of image resolution; preserves aspect ratio when letterboxed.
2. **Pixel Space (`[0, W] × [0, H]`):** Converted dynamically for OpenCV rendering and IoU calculations.

### Validation Rules
- **Non-degenerate geometry:** Requires $x_{max} > x_{min}$ and $y_{max} > y_{min}$.
- **Finite numeric values:** Rejects non-finite values (NaN, $\pm\infty$), non-numeric types, or booleans.
- **Bounds enforcement:** Normalized coordinates must strictly fall in $[0.0, 1.0]$. Pixel coordinates must not exceed $(W, H)$.
- **Clamping:** Out-of-bounds coordinates with minimal floating point drift ($[-0.05, 1.05]$) are clamped to $[0.0, 1.0]$.

---

## 3. Intersection over Union (IoU) and Matching Engine

### IoU Formulation
Given prediction box $B_{pred}$ and reference box $B_{ref}$:
$$\text{IoU}(B_{pred}, B_{ref}) = \frac{\text{Area}(B_{pred} \cap B_{ref})}{\text{Area}(B_{pred} \cup B_{ref})}$$

### Greedy Bipartite Matching Algorithm
1. Compute pairwise IoU between all predictions $P = \{p_1, \dots, p_m\}$ and references $R = \{r_1, \dots, r_n\}$.
2. Filter pairs meeting the threshold $\text{IoU} \ge \tau$ (default $\tau = 0.40$ or $0.50$).
3. Sort candidate pairs in descending order of IoU.
4. Greedily match highest-IoU pair $(p_i, r_j)$, ensuring each prediction and reference is matched at most once.
5. Compute evaluation metrics:
   - $\text{Precision} = \frac{|M|}{|P|}$
   - $\text{Recall} = \frac{|M|}{|R|}$
   - $\text{F1 Score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
   - $\text{Mean IoU} = \frac{1}{|M|} \sum_{(p, r) \in M} \text{IoU}(p, r)$

---

## 4. Laterality Evaluation

Anatomical laterality consistency is evaluated using both text assertions and spatial radiograph geometry:
- **Radiographic PA/AP Convention:** Viewer's left ($x_{center} < 0.44$) corresponds to the patient's anatomical **Right**. Viewer's right ($x_{center} > 0.56$) corresponds to anatomical **Left**.
- **Concordant:** Model text laterality matches reference or aligns with spatial hemisphere.
- **Discordant:** Contradiction detected (e.g. text says "left pneumothorax" but bounding box is in the right hemithorax).
- **Unspecified / Not Applicable:** Midline structures (e.g. mediastinum, spine) or unilateral extremity radiographs where horizontal position does not determine side.

---

## 5. Structured Evidence Statuses

| Status | Definition |
|---|---|
| `supported_by_reference` | A ground-truth reference annotation matches the model localization with $\text{IoU} \ge \tau$. |
| `model_localization_available` | The AI model generated a bounding box, but no matching ground-truth reference exists for that pathology. |
| `no_localization_available` | Finding observation exists in text, but no spatial localization coordinates were provided. |
| `uncertain` | Model flagged the finding as equivocal, low-confidence, or borderline. |
| `not_verified` | A ground-truth reference exists for this anatomy, but the model prediction failed to meet the IoU threshold ($\text{IoU} < \tau$). |

> **Disclaimer:** *Evidence statuses indicate spatial or annotation corroboration only and MUST NOT be confused with medical certainty or clinical diagnosis.*

---

## 6. Optional YOLO Specialized Detector Architecture Assessment

### Feasibility Evaluation
1. **Chest Detector Branch (`models/chest_detector/`):**
   - Dataset: VinDr-CXR (18,000 images, 28 finding classes).
   - Compute: GPU $\ge$ 12–16 GB VRAM, $\ge$ 1024×1024px input resolution.
   - Status: Raw archive not populated on disk; auto-training is strictly disabled.
2. **Fracture Detector Branch (`models/fracture_detector/`):**
   - Dataset: FracAtlas (4,083 images, 4 bone categories).
   - Compute: GPU $\ge$ 8–12 GB VRAM, $\ge$ 1024×1024px input resolution.
   - Status: Raw archive not populated on disk; auto-training is strictly disabled.

### Decoupled Integration Pattern
- Detectors are accessed exclusively through `OptionalDetectorAdapter`.
- **Decoupling Rule:** Detectors are inference-only and strictly isolated from `GeminiClient` and `WorkflowService`. If trained weights are not present on disk, the system raises an explicit `RuntimeError` and never fabricates mock detections.
