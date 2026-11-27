"""
scripts/inspect_datasets.py
============================
Phase 2 — Dataset Inspection Orchestrator.

Purpose:
    Inspect the VinDr-CXR and FracAtlas datasets and produce a structured
    inspection report. Works whether or not the datasets have been downloaded.

    When data IS present:
      - Counts images, formats, and sizes.
      - Reads annotation files and lists labels.
      - Checks official train/test split structure.
      - Identifies fracture-positive vs fracture-negative cases.
      - Saves a JSON report and a text summary.

    When data is NOT present:
      - Explains exactly where and how to obtain it.
      - Saves a placeholder report noting absent data.
      - Does NOT fabricate any statistics.

Usage (from project root, with venv activated):
    python scripts/inspect_datasets.py

Output files:
    outputs/experiment_results/dataset_inspection_report.json
    outputs/experiment_results/dataset_inspection_summary.txt

Research integrity:
    Every statistic in the output comes from actual files.
    Lines clearly marked [ESTIMATED FROM PAPER] or [NOT DOWNLOADED] are
    documentation-only references, never presented as measured results.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Interact with operating system paths and environment
import os
# Access Python runtime path and interpreter settings
import sys
# Import symbols from collections
from collections import Counter, defaultdict
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Manipulate filesystem paths cleanly
from pathlib import Path

# ── Resolve project root and add to path ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import dataset preparation and validation utilities
from scripts._dataset_utils import (
    ALL_IMAGE_EXTENSIONS,
    collect_csv_paths,
    collect_image_paths,
    collect_json_paths,
    dataset_present,
    directory_tree,
    extension_counts,
    format_bytes,
    inspect_image,
    read_csv_summary,
    read_json_summary,
)

# ── Config ────────────────────────────────────────────────────────────────────
VINDR_ROOT = PROJECT_ROOT / "data" / "raw" / "vindr_cxr"
FRACATLAS_ROOT = PROJECT_ROOT / "data" / "raw" / "fracatlas"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── VinDr-CXR known label lists (from published paper) ───────────────────────
# Source: Nguyen et al., "VinDr-CXR: An Open Dataset of Chest X-rays..."
# These are documentation references, NOT measured from local files.
VINDR_LOCAL_FINDINGS = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
    "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung lesion", "Mediastinal shift", "Nodule/Mass", "Pleural effusion",
    "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
    "Rib fracture", "Other lesion", "No finding",
]
VINDR_GLOBAL_LABELS = [
    "No finding", "Bronchitis", "Brocho-pneumonia", "Other disease",
    "Chronic lung disease", "Abnormal",
]

# ── FracAtlas known regions (from published paper) ────────────────────────────
FRACATLAS_REGIONS = ["Hand", "Leg", "Hip", "Shoulder"]


# ── Printer helpers (ASCII-safe) ──────────────────────────────────────────────
def section(title: str) -> None:
    """Section."""
    print(f"\n{'='*64}")
    print(f"  {title}")
    print(f"{'='*64}")


def info(msg: str) -> None:
    """Info."""
    print(f"  {msg}")


def warn(msg: str) -> None:
    """Warn."""
    print(f"  [WARN]  {msg}")


def ok(msg: str) -> None:
    """Ok."""
    print(f"  [OK]    {msg}")


def absent(msg: str) -> None:
    """Absent."""
    print(f"  [ABSENT] {msg}")


# ═════════════════════════════════════════════════════════════════════════════
# VinDr-CXR Inspection
# ═════════════════════════════════════════════════════════════════════════════

def inspect_vindr(root: Path) -> dict:
    """
    Inspect the VinDr-CXR dataset directory.

    The official VinDr-CXR structure after download is:
        vindr_cxr/
        ├── train/          (15,000 DICOM or PNG images)
        ├── test/           (3,000 DICOM or PNG images)
        ├── annotations/
        │   ├── annotations_train.csv
        │   └── annotations_test.csv
        └── ...

    PhysioNet may distribute as:
        1. DICOM files (.dcm) in train/ test/
        2. PNG files converted from DICOM
    Both structures are handled.

    Args:
        root: Path to vindr_cxr dataset root.

    Returns:
        Inspection result dictionary.
    """
    result: dict = {
        "dataset": "VinDr-CXR",
        "root": str(root),
        "present": False,
        "access_note": "",
        "directory_tree": [],
        "split_counts": {},
        "annotation_files": [],
        "image_formats": {},
        "total_images": 0,
        "total_size_bytes": 0,
        "local_findings": VINDR_LOCAL_FINDINGS,
        "global_labels": VINDR_GLOBAL_LABELS,
        "annotation_columns": [],
        "sample_annotations": [],
        "label_distribution": {},
        "errors": [],
        "measured": False,  # True only when real counts come from actual files
    }

    section("VinDr-CXR Inspection")

    if not dataset_present(root, min_image_count=1):
        absent("VinDr-CXR dataset NOT found at: " + str(root))
        absent("Images found: 0")
        result["access_note"] = (
            "Dataset not downloaded. "
            "Obtain from: https://physionet.org/content/vindr-cxr/1.0.0/ "
            "PhysioNet credentialing required. "
            "After download, place files under: data/raw/vindr_cxr/"
        )
        _print_vindr_access_instructions()
        return result

    result["present"] = True
    result["measured"] = True
    ok("VinDr-CXR dataset found at: " + str(root))

    # ── Directory tree ────────────────────────────────────────────────────────
    tree_lines = directory_tree(root, max_depth=3)
    result["directory_tree"] = tree_lines
    info("Directory structure:")
    for line in tree_lines[:40]:  # Limit terminal output
        info(f"  {line}")
    if len(tree_lines) > 40:
        info(f"  ... ({len(tree_lines) - 40} more entries)")

    # ── Count images by split ─────────────────────────────────────────────────
    split_dirs = ["train", "test"]
    for split in split_dirs:
        split_path = root / split
        if split_path.exists():
            imgs = collect_image_paths(split_path)
            result["split_counts"][split] = len(imgs)
            ok(f"Split '{split}': {len(imgs):,} images")
        else:
            result["split_counts"][split] = 0
            warn(f"Split directory not found: {split_path}")

    # ── Scan all images ───────────────────────────────────────────────────────
    all_images = collect_image_paths(root)
    result["total_images"] = len(all_images)
    result["image_formats"] = extension_counts(all_images)
    result["total_size_bytes"] = sum(
        p.stat().st_size for p in all_images if p.exists()
    )
    ok(f"Total images: {result['total_images']:,}")
    ok(f"Total size: {format_bytes(result['total_size_bytes'])}")
    ok(f"Formats: {result['image_formats']}")

    # ── Annotation CSV files ──────────────────────────────────────────────────
    csv_paths = collect_csv_paths(root)
    for csv_path in csv_paths:
        summary = read_csv_summary(csv_path, max_rows=3)
        result["annotation_files"].append(summary)
        info(f"  Annotation file: {csv_path.name}")
        info(f"    Rows: {summary['row_count']:,}")
        info(f"    Columns: {summary['columns']}")
        if not result["annotation_columns"]:
            result["annotation_columns"] = summary["columns"]
            result["sample_annotations"] = summary["sample_rows"]

        # Count label distribution if "class_name" or "finding_label" column present
        label_col = None
        for candidate in ["class_name", "finding_label", "label", "Finding"]:
            if candidate in (summary["columns"] or []):
                label_col = candidate
                break
        if label_col:
            _count_csv_labels(csv_path, label_col, result["label_distribution"])

    if not csv_paths:
        warn("No annotation CSV files found — check dataset structure")

    return result


def _count_csv_labels(csv_path: Path, label_col: str, dist: dict) -> None:
    """Count label occurrences in a CSV column."""
    try:
        import csv as csv_mod
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv_mod.DictReader(f)
            for row in reader:
                label = row.get(label_col, "").strip()
                if label:
                    dist[label] = dist.get(label, 0) + 1
    except Exception:
        pass


def _print_vindr_access_instructions() -> None:
    """Print vindr access instructions."""
    info("")
    info("  HOW TO OBTAIN VinDr-CXR:")
    info("  1. Go to: https://physionet.org/content/vindr-cxr/1.0.0/")
    info("  2. Create a PhysioNet account if you do not have one.")
    info("  3. Complete the required CITI training (Data or Systems).")
    info("  4. Apply for credentialed access.")
    info("  5. Accept the Data Use Agreement.")
    info("  6. Download using wget with your PhysioNet credentials:")
    info("     wget -r -N -c -np --user <USERNAME> --ask-password \\")
    info("       https://physionet.org/files/vindr-cxr/1.0.0/")
    info("  7. Place files under: data/raw/vindr_cxr/")
    info("  8. Expected structure after download:")
    info("     data/raw/vindr_cxr/")
    info("       train/    <- ~15,000 images")
    info("       test/     <- ~3,000 images")
    info("       annotations/")
    info("         annotations_train.csv")
    info("         annotations_test.csv")
    info("")
    info("  IMPORTANT: Do NOT share or redistribute PhysioNet datasets.")
    info("  IMPORTANT: Do NOT commit dataset files to Git.")


# ═════════════════════════════════════════════════════════════════════════════
# FracAtlas Inspection
# ═════════════════════════════════════════════════════════════════════════════

def inspect_fracatlas(root: Path) -> dict:
    """
    Inspect the FracAtlas dataset directory.

    FracAtlas typical structure after download:
        fracatlas/
        ├── images/
        │   ├── Fractured/       (~717 fracture-positive images)
        │   └── Non_fractured/   (~3,366 fracture-negative images)
        ├── Annotations/
        │   ├── COCO JSON/       (bounding boxes + segmentation)
        │   └── VoTT CSV/        (CSV bounding boxes)
        └── ...

    Note: Actual counts should be verified from downloaded files.
    The paper reports ~4,083 total, 717 fractured, 922 instances.

    Args:
        root: Path to fracatlas dataset root.

    Returns:
        Inspection result dictionary.
    """
    result: dict = {
        "dataset": "FracAtlas",
        "root": str(root),
        "present": False,
        "access_note": "",
        "directory_tree": [],
        "class_counts": {},
        "annotation_files_csv": [],
        "annotation_files_json": [],
        "image_formats": {},
        "total_images": 0,
        "total_size_bytes": 0,
        "anatomical_regions": FRACATLAS_REGIONS,
        "fracture_positive": 0,
        "fracture_negative": 0,
        "annotation_columns": [],
        "sample_annotations": [],
        "errors": [],
        "measured": False,
    }

    section("FracAtlas Inspection")

    if not dataset_present(root, min_image_count=1):
        absent("FracAtlas dataset NOT found at: " + str(root))
        absent("Images found: 0")
        result["access_note"] = (
            "Dataset not downloaded. "
            "Obtain from: https://figshare.com/articles/dataset/The_dataset/22363012 "
            "After download, place files under: data/raw/fracatlas/"
        )
        _print_fracatlas_access_instructions()
        return result

    result["present"] = True
    result["measured"] = True
    ok("FracAtlas dataset found at: " + str(root))

    # ── Directory tree ────────────────────────────────────────────────────────
    tree_lines = directory_tree(root, max_depth=3)
    result["directory_tree"] = tree_lines
    info("Directory structure:")
    for line in tree_lines[:40]:
        info(f"  {line}")
    if len(tree_lines) > 40:
        info(f"  ... ({len(tree_lines) - 40} more entries)")

    # ── Detect class structure ────────────────────────────────────────────────
    # Try the common FracAtlas layout: images/Fractured/ and images/Non_fractured/
    images_dir = root / "images"
    fractured_dir = None
    non_fractured_dir = None

    for candidate in ["Fractured", "fractured", "positive", "fracture"]:
        p = images_dir / candidate if images_dir.exists() else root / candidate
        if p.exists():
            fractured_dir = p
            break

    for candidate in ["Non_fractured", "non_fractured", "negative", "normal"]:
        p = images_dir / candidate if images_dir.exists() else root / candidate
        if p.exists():
            non_fractured_dir = p
            break

    if fractured_dir:
        pos_images = collect_image_paths(fractured_dir)
        result["fracture_positive"] = len(pos_images)
        result["class_counts"]["Fractured"] = len(pos_images)
        ok(f"Fracture-positive images: {len(pos_images):,}  (dir: {fractured_dir.name})")
    else:
        warn("Could not find a 'Fractured' subdirectory. Will count all images.")

    if non_fractured_dir:
        neg_images = collect_image_paths(non_fractured_dir)
        result["fracture_negative"] = len(neg_images)
        result["class_counts"]["Non_fractured"] = len(neg_images)
        ok(f"Fracture-negative images: {len(neg_images):,}  (dir: {non_fractured_dir.name})")
    else:
        warn("Could not find a 'Non_fractured' subdirectory.")

    # ── Total images ──────────────────────────────────────────────────────────
    all_images = collect_image_paths(root)
    result["total_images"] = len(all_images)
    result["image_formats"] = extension_counts(all_images)
    result["total_size_bytes"] = sum(
        p.stat().st_size for p in all_images if p.exists()
    )
    ok(f"Total images: {result['total_images']:,}")
    ok(f"Total size: {format_bytes(result['total_size_bytes'])}")
    ok(f"Formats: {result['image_formats']}")

    # ── Annotation files ──────────────────────────────────────────────────────
    # CSV annotations
    csv_paths = collect_csv_paths(root)
    for csv_path in csv_paths:
        summary = read_csv_summary(csv_path, max_rows=3)
        result["annotation_files_csv"].append(summary)
        info(f"  CSV annotation: {csv_path.name}")
        info(f"    Rows: {summary['row_count']:,}")
        info(f"    Columns: {summary['columns']}")
        if not result["annotation_columns"]:
            result["annotation_columns"] = summary["columns"]
            result["sample_annotations"] = summary["sample_rows"]

    # JSON annotations (COCO format)
    json_paths = collect_json_paths(root)
    for json_path in json_paths[:5]:  # Limit to avoid huge annotation files
        summary = read_json_summary(json_path)
        result["annotation_files_json"].append(summary)
        info(f"  JSON annotation: {json_path.name}  ({format_bytes(summary['size_bytes'])})")
        info(f"    Type: {summary['type']}")
        info(f"    Top-level keys: {summary['top_level_keys'][:5]}")

    if not csv_paths and not json_paths:
        warn("No annotation files found — check dataset structure")

    # ── Detect anatomical region distribution from filenames ──────────────────
    region_counts: dict[str, int] = defaultdict(int)
    for img_path in all_images:
        name_upper = img_path.name.upper()
        for region in FRACATLAS_REGIONS:
            if region.upper() in name_upper:
                region_counts[region] += 1
                break

    if region_counts:
        result["region_distribution_from_filenames"] = dict(region_counts)
        info("  Anatomical regions (from filenames):")
        for region, count in sorted(region_counts.items(), key=lambda x: -x[1]):
            info(f"    {region}: {count}")
    else:
        result["region_distribution_from_filenames"] = {}
        info("  Note: Region could not be inferred from filenames.")
        info("  Region labels will be extracted from annotation files.")

    return result


def _print_fracatlas_access_instructions() -> None:
    """Print fracatlas access instructions."""
    info("")
    info("  HOW TO OBTAIN FracAtlas:")
    info("  1. Go to: https://figshare.com/articles/dataset/The_dataset/22363012")
    info("  2. Click 'Download all' or download individual ZIP files.")
    info("  3. No account required — FracAtlas is publicly available.")
    info("  4. Reference paper: https://www.nature.com/articles/s41597-023-02432-4")
    info("  5. License: Creative Commons Attribution 4.0 International (CC BY 4.0)")
    info("  6. After download and extraction, place files under:")
    info("     data/raw/fracatlas/")
    info("  7. Expected structure after extraction:")
    info("     data/raw/fracatlas/")
    info("       images/")
    info("         Fractured/       <- ~717 images")
    info("         Non_fractured/   <- ~3,366 images")
    info("       Annotations/")
    info("         COCO JSON/       <- bounding boxes + segmentation masks")
    info("         VoTT CSV/        <- bounding box CSV")
    info("")
    info("  IMPORTANT: Always cite the original paper when using FracAtlas.")
    info("  IMPORTANT: Do NOT commit dataset files to Git.")


# ═════════════════════════════════════════════════════════════════════════════
# Report Writer
# ═════════════════════════════════════════════════════════════════════════════

def write_reports(vindr_result: dict, frac_result: dict, output_dir: Path) -> None:
    """
    Write the inspection results to:
      1. A machine-readable JSON file.
      2. A human-readable text summary.

    Args:
        vindr_result: Inspection dict from inspect_vindr().
        frac_result: Inspection dict from inspect_fracatlas().
        output_dir: Where to save the output files.
    """
    timestamp = datetime.now(timezone.utc).isoformat()

    report = {
        "generated_at": timestamp,
        "phase": "Phase 2 - Dataset Inspection",
        "project": "Medical Vision and Diagnostics",
        "note": "All statistics marked 'measured=True' are from actual files. "
                "Values from published papers are clearly labeled.",
        "vindr_cxr": vindr_result,
        "fracatlas": frac_result,
    }

    json_path = output_dir / "dataset_inspection_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    # Human-readable summary
    txt_path = output_dir / "dataset_inspection_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 64 + "\n")
        f.write("  DATASET INSPECTION SUMMARY\n")
        f.write(f"  Generated: {timestamp}\n")
        f.write("=" * 64 + "\n\n")

        for ds_result in [vindr_result, frac_result]:
            f.write(f"Dataset: {ds_result['dataset']}\n")
            f.write(f"Root:    {ds_result['root']}\n")
            f.write(f"Present: {ds_result['present']}\n")
            if ds_result.get("present"):
                f.write(f"Total images: {ds_result.get('total_images', 0):,}\n")
                f.write(f"Total size:   {format_bytes(ds_result.get('total_size_bytes', 0))}\n")
                f.write(f"Formats:      {ds_result.get('image_formats', {})}\n")
                if ds_result["dataset"] == "VinDr-CXR":
                    f.write(f"Splits: {ds_result.get('split_counts', {})}\n")
                    f.write(f"Label distribution (top 10):\n")
                    ld = ds_result.get("label_distribution", {})
                    for label, count in sorted(ld.items(), key=lambda x: -x[1])[:10]:
                        f.write(f"  {label}: {count}\n")
                else:
                    f.write(f"Fracture positive: {ds_result.get('fracture_positive', 0)}\n")
                    f.write(f"Fracture negative: {ds_result.get('fracture_negative', 0)}\n")
            else:
                f.write(f"Access note: {ds_result.get('access_note', '')}\n")
            f.write("\n")

    section("Output Files Written")
    ok(f"JSON report:     {json_path}")
    ok(f"Text summary:    {txt_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Main."""
    print("=" * 64)
    print("  PHASE 2 -- DATASET INSPECTION")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 64)
    print(f"  VinDr-CXR root:  {VINDR_ROOT}")
    print(f"  FracAtlas root:  {FRACATLAS_ROOT}")

    vindr_result = inspect_vindr(VINDR_ROOT)
    frac_result = inspect_fracatlas(FRACATLAS_ROOT)
    write_reports(vindr_result, frac_result, OUTPUT_DIR)

    section("Overall Status")
    if vindr_result["present"]:
        ok(f"VinDr-CXR  : {vindr_result['total_images']:,} images measured")
    else:
        absent("VinDr-CXR  : NOT DOWNLOADED")
        info("  -> Requires PhysioNet credentialing")
        info("  -> See instructions printed above")

    if frac_result["present"]:
        ok(f"FracAtlas  : {frac_result['total_images']:,} images measured")
    else:
        absent("FracAtlas  : NOT DOWNLOADED")
        info("  -> Publicly available on Figshare")
        info("  -> See instructions printed above")

    print("")
    print("  Run validate_images.py after downloading datasets")
    print("  to check for corrupted or duplicate files.")
    print("")


if __name__ == "__main__":
    main()
