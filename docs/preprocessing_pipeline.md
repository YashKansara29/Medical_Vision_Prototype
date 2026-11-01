# Preprocessing and Annotation Pipeline Documentation

> **Medical Vision & Diagnostics**: A Structured Evidence-Based Framework for Reliable X-Ray Report Generation  
> **Phase**: 3 — Image Preprocessing and Annotation Handling  
> **Module Documentation**: `backend/core/image_processor.py`, `backend/core/annotation_processor.py`, `backend/core/dataset_splitter.py`  

---

## 1. Overview and Core Philosophy

In clinical computer vision and multimodal AI, **preprocessing is not merely an image-sizing utility—it is a diagnostic integrity boundary**. 

Arbitrary transformations common in standard computer vision (such as non-uniform resizing, aggressive contrast clipping, or naive histogram equalization) introduce severe clinical artifacts:
- **Non-uniform scaling (stretching)** alters anatomical proportions, directly confounding clinical measurements like the **Cardiothoracic Ratio (CTR)** (used to diagnose cardiomegaly) and distorting fracture angle geometry.
- **Uncalibrated normalization** destroys subtle attenuation contrasts, hiding faint ground-glass opacities, pleural effusions, or fine hair-line cortical fractures.
- **Coordinate desynchronization** between resized images and bounding box annotations causes reference annotations to drift away from the true lesion site, rendering visual evaluation metrics meaningless.

Phase 3 establishes an evidence-preserving, mathematically reversible preprocessing and annotation pipeline that supports both standard graphic formats (PNG, JPEG) and native medical DICOM files.

---

## 2. Image Preprocessing Architecture

The image preprocessing module resides in [`backend/core/image_processor.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/backend/core/image_processor.py) centered around the `ImageProcessor` class.

```
Raw Image / DICOM
       │
       ▼
[Validation Gate] ────────────> Checks file existence, non-zero size, uncorrupted header
       │
       ▼
[Format Detection]
 ├── DICOM (.dcm, .dicom, DICM preamble)
 │    ├── 1. Rescale Slope & Intercept:  Pixel_HU = (Pixel_raw * Slope) + Intercept
 │    ├── 2. VOI LUT / Windowing:        Linear window mapping via WindowCenter & WindowWidth
 │    └── 3. Photometric Interpretation: Invert if MONOCHROME1 -> MONOCHROME2 standard
 └── Standard Images (.png, .jpg, .bmp)
      └── PIL Verification & Conversion to single-channel uint8 L-mode
       │
       ▼
[Aspect-Ratio Letterboxing] ──> Scale = min(Target_W / Orig_W, Target_H / Orig_H)
       │                        Symmetric border padding with constant value (0=black)
       │                        Record TransformationMeta (scale, pad_offsets)
       ▼
[Dual Output Construction]
 ├── Grayscale (2D uint8)  ───> Clean array for image-processing & detection pipelines
 └── RGB (3D uint8)        ───> 3-channel replicated array for Gemini 2.5 Flash / VLM APIs
```

### 2.1 DICOM Processing Rationale

#### A. Rescale Slope & Intercept
Raw values stored in DICOM pixel data (`PixelData`) represent raw sensor ADC readouts. Standard radiography requires conversion via the linear relationship:
$$\text{Pixel}_{\text{calibrated}} = (\text{Pixel}_{\text{raw}} \times \text{RescaleSlope}) + \text{RescaleIntercept}$$
This step preserves true radiodensity prior to any visual scaling.

#### B. Photometric Interpretation (MONOCHROME1 vs. MONOCHROME2)
In digital radiography:
- **`MONOCHROME2` (Standard)**: Minimum pixel values represent low radiopacity (air appears black), and maximum pixel values represent high radiopacity (dense bone appears bright white).
- **`MONOCHROME1`**: Inverted polarity where minimum pixel values are white and maximum values are black.

> **Decision**: Any image tagged with `PhotometricInterpretation == "MONOCHROME1"` is inverted ($I_{\text{new}} = 255 - I$). This ensures all images presented to multimodal models adhere to the standard diagnostic convention where bone is white and air is dark.

#### C. VOI LUT and Windowing
Raw radiography dynamic range often spans 12-bit (0–4095) or 16-bit (0–65535) depth. Simply rescaling full range to 8-bit squashes low-contrast soft tissues into indistinguishable dark bands. We apply DICOM VOI (Value of Interest) windowing using standard linear mapping:
$$\text{Lower Bound} = \text{WindowCenter} - 0.5 - \frac{\text{WindowWidth} - 1}{2}$$
$$\text{Upper Bound} = \text{WindowCenter} - 0.5 + \frac{\text{WindowWidth} - 1}{2}$$
Pixel values below the lower bound clamp to 0; values above the upper bound clamp to 255; intermediate values are linearly scaled.

**Robust Fallback**: If window tags are absent, the processor uses 0.5th and 99.5th percentile clipping, effectively filtering out hot/dead detector pixels without blowing out anatomical contrast.

---

### 2.2 Aspect-Ratio-Preserving Letterboxing

#### Why Stretching is Prohibited
Standard resizing methods resize an $H \times W$ image directly to $1024 \times 1024$. For a typical $2500 \times 3000$ chest radiograph, this applies different scaling factors horizontally ($0.4096$) and vertically ($0.3413$), artificially narrowing the cardiac silhouette and producing false negative or false positive signs of cardiomegaly.

#### Letterbox Algorithm
1. Compute uniform scale:
   $$s = \min\left(\frac{W_{\text{target}}}{W_{\text{orig}}}, \frac{H_{\text{target}}}{H_{\text{orig}}}\right)$$
2. Scale image content:
   $$W_{\text{scaled}} = \text{round}(W_{\text{orig}} \cdot s), \quad H_{\text{scaled}} = \text{round}(H_{\text{orig}} \cdot s)$$
3. Compute symmetric padding:
   $$\text{pad}_{\text{left}} = \lfloor(W_{\text{target}} - W_{\text{scaled}}) / 2\rfloor, \quad \text{pad}_{\text{right}} = W_{\text{target}} - W_{\text{scaled}} - \text{pad}_{\text{left}}$$
   $$\text{pad}_{\text{top}} = \lfloor(H_{\text{target}} - H_{\text{scaled}}) / 2\rfloor, \quad \text{pad}_{\text{bottom}} = H_{\text{target}} - H_{\text{scaled}} - \text{pad}_{\text{top}}$$
4. Pad canvas with background color (default: black `0`).

#### Interpolation Methods
- **Downscaling ($s < 1.0$)**: Uses `cv2.INTER_AREA` (pixel area resampling), avoiding the moiré patterns and line aliasing associated with bilinear interpolation when compressing bone trabeculae.
- **Upscaling ($s > 1.0$)**: Uses `cv2.INTER_LINEAR`.

---

## 3. Annotation Transformation & Coordinate Tracking

The annotation processor is implemented in [`backend/core/annotation_processor.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/backend/core/annotation_processor.py).

### 3.1 Canonical Coordinate Standard
- **Format**: PASCAL VOC `[xmin, ymin, xmax, ymax]` in absolute pixel coordinates.
- **Origin**: Top-left corner $(0, 0)$.
- **Horizontal**: $x \in [0, W_{\text{canvas}}]$.
- **Vertical**: $y \in [0, H_{\text{canvas}}]$.

### 3.2 Forward Transformation
When an image is letterbox-resized, every bounding box $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ and polygon vertex $(x, y)$ is transformed via:
$$x' = x \cdot s_x + \text{pad}_{\text{left}}$$
$$y' = y \cdot s_y + \text{pad}_{\text{top}}$$
All coordinates are clamped to $[0, W_{\text{target}}]$ and $[0, H_{\text{target}}]$.

### 3.3 Inverse Transformation (Projecting AI Predictions to Raw Resolution)
When multimodal vision models detect anomalies in the processed $1024 \times 1024$ canvas, their predicted coordinates are mapped back to original diagnostic resolution:
$$x_{\text{raw}} = \frac{x' - \text{pad}_{\text{left}}}{s_x}$$
$$y_{\text{raw}} = \frac{y' - \text{pad}_{\text{top}}}{s_y}$$
Clamped to $[0, W_{\text{orig}}]$ and $[0, H_{\text{orig}}]$.

### 3.4 Format Adapters
- **VinDr-CXR**: Parses CSV coordinates (`x_min, y_min, x_max, y_max`). Rows marked "No finding" or degenerate dimensions are filtered out.
- **FracAtlas COCO JSON**: Converts `bbox: [x, y, w, h]` $\to [x, y, x + w, y + h]$.
- **FracAtlas VoTT CSV**: Converts column `xmin, ymin, xmax, ymax` to standard `BoundingBox`.
- **Segmentation Masks**: Polygons are transformed vertex-by-vertex; binary masks are resized using `cv2.INTER_NEAREST` followed by identical canvas padding.

---

## 4. Deterministic Dataset Splitting

Implemented in [`backend/core/dataset_splitter.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/backend/core/dataset_splitter.py).

### 4.1 VinDr-CXR Split Protocol
- **Official Test Set**: 3,000 images designated in the official publication.  
  > ⚠️ **Absolute Research Constraint**: The official test split is sealed. It is NEVER used for prompt engineering, threshold tuning, or model selection.
- **Training Partition**: The official 15,000 training images are split deterministically into:
  - **Train set (80%)**: Used for prompt calibration and few-shot examples.
  - **Validation set (20%)**: Used for internal hyperparameter verification.
  - Random seed fixed at `42`.

### 4.2 FracAtlas Split Protocol
FracAtlas lacks official partitions. We apply a deterministic stratified split:
- **Train (80%)**, **Validation (10%)**, **Test (10%)**.
- **Stratification Key**: Composite key combining fracture status and anatomical region:
  $$\text{Key} = \text{fracture\_status} + \text{"\_"} + \text{anatomical\_region}$$
  (e.g., `True_Hand`, `False_Leg`, `True_Shoulder`).
- **Patient Leakage Caveat**: FracAtlas does not publish patient identifiers. Multiple exposures of the same patient could potentially exist in different splits. This known dataset limitation is recorded in manifest metadata and will be reported in experimental results.

---

## 5. Dataset Manifests

Aggregated and maintained by [`scripts/generate_manifest.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/scripts/generate_manifest.py):

| Manifest File | Location | Content |
|---|---|---|
| `manifest_chest.csv` | `data/manifests/` | All processed VinDr-CXR records |
| `manifest_fracture.csv` | `data/manifests/` | All processed FracAtlas records |
| `manifest_combined.csv` | `data/manifests/` | Unified multi-domain manifest |
| `[domain]_[split].csv` | `data/splits/` | Split subsets (`train`, `val`, `test`) |

### Manifest Schema

| Column | Type | Description |
|---|---|---|
| `image_id` | String | Unique image identifier |
| `domain` | String | `chest` or `fracture` |
| `image_path` | String | Path to processed 8-bit PNG |
| `original_path` | String | Path to raw source DICOM / image |
| `original_width` | Integer | Raw width in pixels |
| `original_height` | Integer | Raw height in pixels |
| `processed_width` | Integer | Final canvas width (e.g., 1024) |
| `processed_height` | Integer | Final canvas height (e.g., 1024) |
| `labels` | String | Semicolon-delimited list of reference findings |
| `has_finding` | Boolean | `True` if pathology/fracture present, `False` if normal |
| `annotation_references` | JSON | Serialized list of reference bounding boxes |
| `dataset_split` | String | `train`, `val`, or `test` |
| `processing_status` | String | `success` or error description |

---

## 6. Visual Verification

Visual validation panels are automatically generated by [`scripts/visualize_preprocessed.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/scripts/visualize_preprocessed.py) into `outputs/evidence_maps/visual_validation/`:
- **Panel 1**: Original raw image with native dimensions.
- **Panel 2**: Processed letterboxed image with overlaid reference bounding boxes and segmentation masks.
- **Mandatory Watermark**: All panels bear the unambiguous label:
  `[REFERENCE ANNOTATIONS (GROUND TRUTH) — NOT AI PREDICTIONS]`
  preventing visual confusion between ground-truth labels and experimental AI inferences.

---

## 7. Verification and Testing

Full automated testing is maintained in [`tests/test_preprocessing.py`](file:///c:/Users/YASH/Desktop/MY%20PROGRMS/Medical%20Vision%20RM/tests/test_preprocessing.py):
- **19 unit tests** covering image loading, DICOM VOI LUT / MONOCHROME1 inversion, letterbox resizing, coordinate forward/inverse transformations, boundary clamping, and manifest generation.
- **54 total unit tests** passing across the entire repository with zero failures.
