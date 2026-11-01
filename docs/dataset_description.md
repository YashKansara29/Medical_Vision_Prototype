# Dataset Description

## Medical Vision & Diagnostics — Phase 2

> **Last Updated**: Phase 2 — Dataset Inspection  
> All statistics clearly labelled as either **[MEASURED]** (from actual files)  
> or **[FROM PAPER]** (documentation reference from the published dataset paper).

---

## Dataset A — VinDr-CXR (Chest X-Rays)

### Source and Access

| Property | Value |
|----------|-------|
| Official source | https://physionet.org/content/vindr-cxr/1.0.0/ |
| Dataset info | https://vindr.ai/datasets/cxr |
| License | PhysioNet Credentialed Health Data License 1.5.0 |
| Access | **Requires PhysioNet credentialing** (free, but gated) |
| Access requirements | CITI training + Data Use Agreement |
| Citation | Nguyen et al., "VinDr-CXR: An Open Dataset of Chest X-rays with Radiologist's Annotations", PhysioNet 2022 |

### Published Statistics `[FROM PAPER]`

> These values are reproduced from the published dataset description.  
> Actual file counts will be updated here after download.

| Property | Published Value |
|----------|----------------|
| Total images | ~18,000 PA chest X-ray images |
| Training split | 15,000 images |
| Test split | 3,000 images |
| Local finding labels | 22 (with bounding boxes) |
| Global diagnosis labels | 6 |
| Annotation source | Multiple expert radiologists |
| Image format | DICOM (.dcm), convertible to PNG |
| View | Posterior-Anterior (PA) only |

### Measured Statistics `[MEASURED]`

> **Status: NOT DOWNLOADED**  
> The following will be populated after the dataset is obtained from PhysioNet.

| Property | Measured Value |
|----------|---------------|
| Total images on disk | — |
| Training images | — |
| Test images | — |
| Average image width | — |
| Average image height | — |
| Total dataset size | — |
| Corrupted images | — |
| Duplicate images | — |

### Local Finding Labels (22) `[FROM PAPER]`

1. Aortic enlargement
2. Atelectasis
3. Calcification
4. Cardiomegaly
5. Clavicle fracture
6. Consolidation
7. Edema
8. Emphysema
9. Enlarged PA
10. ILD (Interstitial Lung Disease)
11. Infiltration
12. Lung Opacity
13. Lung lesion
14. Mediastinal shift
15. Nodule/Mass
16. Pleural effusion
17. Pleural thickening
18. Pneumothorax
19. Pulmonary fibrosis
20. Rib fracture
21. Other lesion
22. No finding

### Global Diagnosis Labels (6) `[FROM PAPER]`

1. No finding
2. Bronchitis
3. Brocho-pneumonia
4. Other disease
5. Chronic lung disease
6. Abnormal

### Annotation Format

**File**: `annotations/annotations_train.csv`, `annotations/annotations_test.csv`

| Column | Description |
|--------|-------------|
| `image_id` | Unique image identifier (links to filename) |
| `class_name` | Finding label (one of the 22 local findings) |
| `rad_id` | Radiologist identifier |
| `x_min` | Bounding box left edge (pixels) |
| `y_min` | Bounding box top edge (pixels) |
| `x_max` | Bounding box right edge (pixels) |
| `y_max` | Bounding box bottom edge (pixels) |

> Bounding boxes are in pixel coordinates relative to original DICOM image size.  
> "No finding" rows have `x_min=y_min=x_max=y_max=0`.  
> Multiple radiologists may annotate the same image — rows are not deduplicated.

### Directory Structure After Download

```
data/raw/vindr_cxr/
├── train/
│   ├── <image_id_1>.dicom   (or .png)
│   ├── <image_id_2>.dicom
│   └── ...                  (~15,000 files)
├── test/
│   ├── <image_id_1>.dicom
│   └── ...                  (~3,000 files)
└── annotations/
    ├── annotations_train.csv
    └── annotations_test.csv
```

### Split Strategy

```
VinDr-CXR Official Splits (DO NOT MIX)
├── train/  (15,000)  <- Split further for our use:
│   ├── our_train/ (12,000)  <- Prompt development, threshold tuning
│   └── our_val/   ( 3,000)  <- Intermediate evaluation
└── test/   ( 3,000)  <- PRESERVED: Use ONLY for final reported metrics
```

> ⚠️ The official test split is sealed. Never use test annotations to tune
> prompts, thresholds, or to make design decisions.

### Access Instructions

```powershell
# 1. Register at PhysioNet and complete credentialing
# 2. Download (replace <USERNAME> with your PhysioNet username):
wget -r -N -c -np --user <USERNAME> --ask-password `
  https://physionet.org/files/vindr-cxr/1.0.0/

# 3. Place files under:
#    data/raw/vindr_cxr/

# 4. Re-run inspection:
python scripts/inspect_datasets.py
```

### Limitations and Research Notes

- Annotations come from multiple radiologists with inter-rater variability.
- Bounding boxes are radiologist-drawn, not pixel-perfect.
- PA view only — no lateral or AP views in this dataset.
- `No finding` includes both truly normal and mildly abnormal that did not meet radiologist threshold.
- This project uses annotations as reference labels for evaluation, not as ground truth for training.

---

## Dataset B — FracAtlas (Fracture X-Rays)

### Source and Access

| Property | Value |
|----------|-------|
| Official source | https://figshare.com/articles/dataset/The_dataset/22363012 |
| Research paper | https://www.nature.com/articles/s41597-023-02432-4 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Access | **Publicly available — no credentialing required** |
| Citation | Abedeen et al., "FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal X-rays", Scientific Data 2023 |

### Published Statistics `[FROM PAPER]`

> These values are from the published paper.  
> Actual counts will be updated here after download.

| Property | Published Value |
|----------|----------------|
| Total images | ~4,083 |
| Fracture-positive | ~717 |
| Fracture-negative | ~3,366 |
| Fracture instances (bboxes) | ~922 |
| Annotation types | Bounding boxes + segmentation masks |
| Anatomical regions | Hand, Leg, Hip, Shoulder |
| Image format | JPEG/PNG |

> ⚠️ Some mirrors and prior descriptions report different counts.  
> Always verify from your actual downloaded files using `inspect_datasets.py`.

### Measured Statistics `[MEASURED]`

> **Status: NOT DOWNLOADED**  
> The following will be populated after download from Figshare.

| Property | Measured Value |
|----------|---------------|
| Total images on disk | — |
| Fracture-positive | — |
| Fracture-negative | — |
| Average image width | — |
| Average image height | — |
| Total dataset size | — |
| Corrupted images | — |
| Duplicate images | — |

### Anatomical Regions `[FROM PAPER]`

| Region | Notes |
|--------|-------|
| Hand | Wrist, metacarpals, phalanges |
| Leg | Tibia, fibula, femur distal |
| Hip | Femur proximal, acetabulum |
| Shoulder | Humerus proximal, clavicle, scapula |

### Annotation Format

**COCO JSON** (primary): `Annotations/COCO JSON/`

| Key | Description |
|-----|-------------|
| `images` | List of image records (`id`, `file_name`, `width`, `height`) |
| `annotations` | List of instances (`id`, `image_id`, `bbox`, `segmentation`, `category_id`) |
| `categories` | Label list (`id`, `name`) |
| `bbox` | `[x, y, width, height]` in COCO format (top-left origin, width/height) |
| `segmentation` | Polygon coordinates for segmentation masks |

**VoTT CSV** (secondary): `Annotations/VoTT CSV/`

| Column | Description |
|--------|-------------|
| `image` | Image filename |
| `xmin`, `ymin`, `xmax`, `ymax` | Bounding box corners |
| `label` | Fracture label |

> Note: COCO `bbox` format is `[x, y, width, height]`.  
> VoTT CSV format is `[xmin, ymin, xmax, ymax]`.  
> The preprocessing pipeline (Phase 3) will normalize both to `[xmin, ymin, xmax, ymax]`.

### Directory Structure After Download

```
data/raw/fracatlas/
├── images/
│   ├── Fractured/           (~717 images)
│   │   ├── IMG_001.jpg
│   │   └── ...
│   └── Non_fractured/       (~3,366 images)
│       ├── IMG_002.jpg
│       └── ...
└── Annotations/
    ├── COCO JSON/
    │   └── _annotations.coco.json   (or similar)
    └── VoTT CSV/
        └── _annotations.csv
```

### Split Strategy

FracAtlas does not provide official train/test splits.  
We create reproducible stratified splits:

```
FracAtlas Splits (created in Phase 3)
├── train/  (~80%)  <- Stratified by fracture-positive/negative ratio
├── val/    (~10%)  <- Validation set
└── test/   (~10%)  <- Final evaluation only
```

Stratification ensures the class balance is preserved in each split.

> **Patient leakage note**: FracAtlas does not provide patient identifiers
> in the publicly available version. Split-level patient leakage cannot be
> ruled out. This limitation will be documented in the final research report.

### Access Instructions

```powershell
# 1. Go to: https://figshare.com/articles/dataset/The_dataset/22363012
# 2. Download all ZIP files
# 3. Extract to data/raw/fracatlas/
# 4. Re-run inspection:
python scripts/inspect_datasets.py
```

### Limitations and Research Notes

- No patient identifiers available — cannot guarantee patient-level separation in splits.
- Bounding boxes and masks are from a single annotation pass (not multi-radiologist).
- Anatomical region label comes from the filename or folder structure, not a structured field.
- Some images may represent the same physical fracture at different follow-up times.
- This project uses the annotations as reference labels for evaluation only.

---

## Shared Dataset Rules

1. **Never commit raw dataset files to Git** — `.gitignore` excludes `data/raw/`
2. **Preserve official test splits** — Never use test annotations for tuning
3. **Clearly label data provenance** — Distinguish MEASURED from FROM PAPER values
4. **Simulated clinical histories** — Datasets lack structured clinical histories;
   simulated histories used in experiments are clearly labelled as simulated
5. **No fabricated statistics** — All inspection results come from actual files
6. **License compliance** — Check dataset terms before publication or sharing

---

## Preprocessing & Manifest Scripts (Phase 3)

| Script | Purpose | When to Run |
|--------|---------|-------------|
| `scripts/inspect_datasets.py` | Directory structure, annotation analysis, label lists | Phase 2 / Post-download |
| `scripts/validate_images.py` | Per-image corruption, dimensions, duplicates | Phase 2 / Quality Gate |
| `scripts/prepare_vindr.py` | Convert DICOM/PNG to normalized letterbox PNG, transform bboxes | Phase 3 |
| `scripts/prepare_fracatlas.py` | Convert fracture images, transform bboxes/polygons, stratified split | Phase 3 |
| `scripts/generate_manifest.py` | Aggregate chest/fracture master manifests & split files | Phase 3 |
| `scripts/visualize_preprocessed.py` | Generate side-by-side diagnostic verification panels | Phase 3 / Verification |

---

## Preprocessing & Run History

| Date | Phase | Dataset | Status | Total Processed | Notes |
|------|-------|---------|--------|-----------------|-------|
| 2026-11-01 | Phase 2 | VinDr-CXR | NOT DOWNLOADED | — | Requires PhysioNet access |
| 2026-11-01 | Phase 2 | FracAtlas | NOT DOWNLOADED | — | Available on Figshare |
| 2026-11-01 | Phase 3 | VinDr-CXR | PIPELINE VERIFIED | 4 synthetic phantoms | Pipeline verified, manifests in `data/manifests/` |
| 2026-11-01 | Phase 3 | FracAtlas | PIPELINE VERIFIED | 4 synthetic phantoms | Pipeline verified, stratified splits in `data/splits/` |
| 2026-11-01 | Phase 3 | Verification | VISUAL VALIDATION | 2 visual panels | Saved in `outputs/evidence_maps/visual_validation/` |

*This table will be updated after each processing run.*
