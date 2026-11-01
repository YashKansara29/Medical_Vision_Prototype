# Dataset Description

## Medical Vision & Diagnostics

---

## Dataset A — VinDr-CXR (Chest X-Rays)

### Source
- **Official**: https://physionet.org/content/vindr-cxr/1.0.0/
- **Dataset info**: https://vindr.ai/datasets/cxr

### Published Statistics
| Property | Value |
|----------|-------|
| Total images | 18,000 PA chest X-ray images |
| Training split | 15,000 images |
| Test split | 3,000 images |
| Local finding labels | 22 (with bounding boxes) |
| Global diagnosis labels | 6 |
| Annotation source | Multiple expert radiologists |

### Access Requirements
- Requires PhysioNet credentialing
- Requires acceptance of the data-use agreement
- Do NOT share or redistribute dataset files
- Do NOT commit dataset files to version control

### Dataset Split Strategy
```
VinDr-CXR Official Splits
├── train/ (15,000 images)
│   ├── our_train/ (12,000) ← used for prompt development
│   └── our_val/   ( 3,000) ← used for validation
└── test/  ( 3,000 images)  ← PRESERVED, NOT USED FOR TUNING
```

> ⚠️ The official test split must NEVER be used for prompt tuning or threshold selection.  
> Only use test annotations for final evaluation, reported once.

### Annotation Format
- Bounding box: `[x_min, y_min, x_max, y_max]` in image pixel coordinates
- CSV files: `train_annotations.csv`, `test_annotations.csv`
- Finding labels: See `docs/` for full label list after dataset inspection

---

## Dataset B — FracAtlas (Fracture X-Rays)

### Source
- **Dataset**: https://figshare.com/articles/dataset/The_dataset/22363012
- **Paper**: https://www.nature.com/articles/s41597-023-02432-4

### Published Statistics (from paper — verify at download)
| Property | Value |
|----------|-------|
| Total images | ~4,083 |
| Fracture-positive | ~717 |
| Fracture instances | ~922 |
| Annotation types | Bounding boxes + segmentation masks |
| Anatomical regions | Hand, leg, hip, shoulder |

> ⚠️ Some mirrors report different counts. Actual counts will be verified during Phase 2 inspection.

### Dataset Split Strategy
```
FracAtlas
├── train/ (stratified, ~80%)
├── val/   (stratified, ~10%)
└── test/  (stratified, ~10%)
```

Stratification ensures balanced fracture-positive/negative ratios in each split.  
Patient-level leakage risk: to be documented in Phase 2 if patient IDs are available.

### Annotation Format
- Bounding boxes: COCO or VOC format (to be verified in Phase 2)
- Segmentation masks: PNG or JSON (to be verified in Phase 2)

---

## Usage Rules

1. **Never commit raw dataset files to Git** — `.gitignore` excludes `data/raw/`
2. **Preserve official test splits** — Do not use test annotations for tuning
3. **Document provenance** — Record dataset version and download date
4. **Check licenses** — Re-verify license terms before any publication
5. **Simulated histories** — If datasets lack clinical histories, use clearly labelled simulations

---

*This document will be updated after Phase 2 dataset inspection.*
