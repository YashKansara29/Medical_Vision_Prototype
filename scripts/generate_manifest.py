"""
scripts/generate_manifest.py
============================
Phase 3 — Manifest and Dataset Split Aggregator.

Purpose:
    Scans processed chest and fracture imagery, compiles unified manifests,
    validates schema compliance, and writes standardized CSVs to:
    - data/manifests/manifest_chest.csv
    - data/manifests/manifest_fracture.csv
    - data/manifests/manifest_combined.csv
    - data/splits/[domain]_[split].csv

Usage:
    python scripts/generate_manifest.py [--auto-sample]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.prepare_fracatlas import prepare_fracatlas
from scripts.prepare_vindr import prepare_vindr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "image_id",
    "domain",
    "image_path",
    "original_path",
    "original_width",
    "original_height",
    "processed_width",
    "processed_height",
    "labels",
    "has_finding",
    "annotation_references",
    "dataset_split",
    "processing_status",
]


def write_csv(records: list[dict], output_path: Path) -> Path:
    """Writes list of dicts to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        # Write header only
        df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    else:
        df = pd.DataFrame(records)
        # Ensure all required columns exist
        for col in REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        # Reorder to standard schema
        df = df[REQUIRED_COLUMNS]

    df.to_csv(output_path, index=False)
    logger.info(f"Wrote {len(df)} records to {output_path}")
    return output_path


def generate_manifests(
    auto_sample_if_empty: bool = False,
    sample_count: int = 6,
) -> dict[str, int]:
    """
    Builds chest, fracture, and combined manifests.
    """
    chest_dir = PROJECT_ROOT / "data" / "processed" / "chest"
    fracture_dir = PROJECT_ROOT / "data" / "processed" / "fracture"
    manifest_dir = PROJECT_ROOT / "data" / "manifests"
    splits_dir = PROJECT_ROOT / "data" / "splits"

    manifest_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Check existing processed images
    chest_images = [p for p in chest_dir.glob("*.png") if not p.name.startswith(".")]
    fracture_images = [p for p in fracture_dir.glob("*.png") if not p.name.startswith(".")]

    chest_records: list[dict] = []
    fracture_records: list[dict] = []

    # If directories are empty and auto_sample requested, generate samples
    if not chest_images and auto_sample_if_empty:
        logger.info("data/processed/chest is empty. Generating synthetic chest sample phantoms...")
        chest_records = prepare_vindr(
            raw_root=PROJECT_ROOT / "data" / "raw" / "vindr_cxr",
            output_dir=chest_dir,
            sample_limit=sample_count,
            demo_mode=True,
        )
    elif chest_images:
        logger.info(f"Found {len(chest_images)} existing processed chest images.")
        # Load from existing or rerun preparer
        chest_records = prepare_vindr(
            raw_root=PROJECT_ROOT / "data" / "raw" / "vindr_cxr",
            output_dir=chest_dir,
        )

    if not fracture_images and auto_sample_if_empty:
        logger.info("data/processed/fracture is empty. Generating synthetic fracture sample phantoms...")
        fracture_records = prepare_fracatlas(
            raw_root=PROJECT_ROOT / "data" / "raw" / "fracatlas",
            output_dir=fracture_dir,
            sample_limit=sample_count,
            demo_mode=True,
        )
    elif fracture_images:
        logger.info(f"Found {len(fracture_images)} existing processed fracture images.")
        fracture_records = prepare_fracatlas(
            raw_root=PROJECT_ROOT / "data" / "raw" / "fracatlas",
            output_dir=fracture_dir,
        )

    # 1. Write domain manifests
    chest_csv = manifest_dir / "manifest_chest.csv"
    fracture_csv = manifest_dir / "manifest_fracture.csv"
    combined_csv = manifest_dir / "manifest_combined.csv"

    write_csv(chest_records, chest_csv)
    write_csv(fracture_records, fracture_csv)

    combined_records = chest_records + fracture_records
    write_csv(combined_records, combined_csv)

    # 2. Write split CSVs to data/splits/
    for prefix, recs in [("chest", chest_records), ("fracture", fracture_records), ("combined", combined_records)]:
        if not recs:
            for s in ["train", "val", "test"]:
                write_csv([], splits_dir / f"{prefix}_{s}.csv")
            continue

        df = pd.DataFrame(recs)
        for s in ["train", "val", "test"]:
            sub = df[df["dataset_split"] == s]
            write_csv(sub.to_dict("records"), splits_dir / f"{prefix}_{s}.csv")

    summary = {
        "total_chest": len(chest_records),
        "total_fracture": len(fracture_records),
        "total_combined": len(combined_records),
    }
    logger.info(f"Manifest Generation Summary: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset manifests and split files.")
    parser.add_argument("--auto-sample", action="store_true", help="Generate synthetic samples if directories are empty")
    parser.add_argument("--sample-count", type=int, default=6, help="Number of sample phantoms to generate per domain")
    args = parser.parse_args()

    generate_manifests(
        auto_sample_if_empty=args.auto_sample,
        sample_count=args.sample_count,
    )


if __name__ == "__main__":
    main()
