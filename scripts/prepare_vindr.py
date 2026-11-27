"""
scripts/prepare_vindr.py
========================
Phase 3 — VinDr-CXR Preprocessing and Split Pipeline.

Purpose:
    Converts raw VinDr-CXR images (DICOM / PNG) to standardized, 8-bit normalized
    letterboxed PNGs (1024x1024), synchronously transforms radiologist reference
    bounding boxes, preserves official test splits, and partitions training into
    train (80%) and validation (20%).

Usage:
    python scripts/prepare_vindr.py [--target-size 1024] [--val-ratio 0.20] [--sample N]
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Import argparse
import argparse
# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Access Python runtime path and interpreter settings
import sys
# Manipulate filesystem paths cleanly
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Process and annotate radiographic images with OpenCV
import cv2
# Perform numerical array and matrix operations
import numpy as np

# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.annotation_processor import AnnotationProcessor, BoundingBox
# Import core analysis, localization, and verification logic
from backend.core.dataset_splitter import DatasetSplitter
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor, ProcessedImage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_chest_phantom(image_id: str, width: int = 1024, height: int = 1024) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Generates a realistic synthetic chest X-ray phantom for pipeline verification
    when full raw datasets are not yet downloaded.

    Includes:
    - Thoracic cavity outline.
    - Bilateral radiolucent lung fields (dark).
    - Central mediastinum and cardiac silhouette (radiopaque white).
    - Bilateral clavicles and rib cage shadows.
    - Simulated finding: Cardiomegaly or Lung Opacity.
    """
    # Background (soft tissue density)
    img = np.full((height, width), 40, dtype=np.uint8)

    # Chest wall contour (oval)
    cv2.ellipse(img, (width // 2, height // 2), (int(width * 0.42), int(height * 0.46)), 0, 0, 360, 80, -1)

    # Lung fields (dark radiolucent areas)
    # Right lung
    cv2.ellipse(img, (int(width * 0.32), int(height * 0.45)), (int(width * 0.14), int(height * 0.32)), -5, 0, 360, 25, -1)
    # Left lung
    cv2.ellipse(img, (int(width * 0.68), int(height * 0.45)), (int(width * 0.14), int(height * 0.32)), 5, 0, 360, 25, -1)

    # Mediastinum / Spine (central white column)
    cv2.rectangle(img, (int(width * 0.46), int(height * 0.1)), (int(width * 0.54), int(height * 0.85)), 140, -1)

    # Heart silhouette (cardiac apex pointing down-left)
    cv2.ellipse(img, (int(width * 0.48), int(height * 0.58)), (int(width * 0.18), int(height * 0.15)), 25, 0, 360, 180, -1)

    # Diaphragm domes
    cv2.ellipse(img, (int(width * 0.30), int(height * 0.80)), (int(width * 0.18), int(height * 0.10)), 0, 180, 360, 120, -1)
    cv2.ellipse(img, (int(width * 0.70), int(height * 0.82)), (int(width * 0.18), int(height * 0.10)), 0, 180, 360, 110, -1)

    # Rib shadows (subtle horizontal arcs)
    for y_offset in range(int(height * 0.25), int(height * 0.75), int(height * 0.08)):
        cv2.ellipse(img, (width // 2, y_offset), (int(width * 0.38), int(height * 0.04)), 0, 0, 180, 70, 2)

    # Add Gaussian blur to simulate radiographic scattering
    img = cv2.GaussianBlur(img, (21, 21), 0)

    # Simulated finding: Cardiomegaly bounding box
    bbox = BoundingBox(
        xmin=float(width * 0.32),
        ymin=float(height * 0.48),
        xmax=float(width * 0.66),
        ymax=float(height * 0.75),
        label="Cardiomegaly",
        rad_id="R1_SYNTHETIC",
        is_reference=True,
    )

    return img, [bbox]


def prepare_vindr(
    raw_root: Path,
    output_dir: Path,
    target_size: tuple[int, int] = (1024, 1024),
    val_ratio: float = 0.20,
    sample_limit: int | None = None,
    demo_mode: bool = False,
) -> list[dict]:
    """
    Executes the VinDr-CXR preparation pipeline.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = ImageProcessor(target_size=target_size, preserve_aspect_ratio=True)
    splitter = DatasetSplitter(random_seed=42)

    # Check if raw data is present
    annotations_train_file = raw_root / "annotations" / "annotations_train.csv"
    annotations_test_file = raw_root / "annotations" / "annotations_test.csv"

    has_raw_data = annotations_train_file.is_file() or any(raw_root.rglob("*.dicom")) or any(raw_root.rglob("*.dcm"))

    processed_records: list[dict] = []

    existing_images = [p for p in output_dir.glob("*.png") if not p.name.startswith(".")]
    if not has_raw_data and existing_images and not demo_mode and sample_limit is None:
        logger.info(f"Loading {len(existing_images)} existing processed chest images from {output_dir}")
        for p in existing_images:
            img_id = p.stem
            is_test = "test" in img_id.lower()
            split = "test" if is_test else "train"
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                w, h = target_size
            processed_records.append({
                "image_id": img_id,
                "domain": "chest",
                "image_path": str(p.relative_to(PROJECT_ROOT)),
                "original_path": "synthetic" if "synth" in img_id else str(raw_root / f"{img_id}.dicom"),
                "original_width": w,
                "original_height": h,
                "processed_width": w,
                "processed_height": h,
                "labels": "Cardiomegaly" if "synth" in img_id else "No finding",
                "has_finding": True if "synth" in img_id else False,
                "annotation_references": "[]",
                "dataset_split": split,
                "processing_status": "success",
            })
        return processed_records

    if not has_raw_data and not demo_mode and sample_limit is None:
        logger.warning(f"No VinDr-CXR files found under {raw_root}.")
        logger.info("To download VinDr-CXR, please visit: https://physionet.org/content/vindr-cxr/1.0.0/")
        logger.info("To run in sample verification mode, use: python scripts/prepare_vindr.py --sample 5")
        return []

    if not has_raw_data and (demo_mode or sample_limit is not None):
        count = sample_limit if sample_limit is not None else 5
        logger.info(f"Running VinDr-CXR in SAMPLE VERIFICATION mode with {count} synthetic phantoms...")

        # Generate sample IDs
        train_ids = [f"vindr_synth_train_{i:04d}" for i in range(1, count)]
        test_ids = [f"vindr_synth_test_{count:04d}"]

        split_map = splitter.split_vindr(train_ids, test_ids, val_ratio=val_ratio)

        for img_id in train_ids + test_ids:
            phantom, bboxes = generate_synthetic_chest_phantom(img_id, width=1200, height=1400)
            # Resize and letterbox
            processed_gray, meta = processor.resize_preserving_aspect(phantom, target_size=target_size)
            rgb = cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2RGB)
            processed_img = ProcessedImage(
                grayscale=processed_gray,
                rgb=rgb,
                transformation=meta,
                source_format="SYNTHETIC_PHANTOM",
            )

            # Save processed PNG
            out_path = output_dir / f"{img_id}.png"
            processor.save_processed(processed_img, out_path, save_rgb=True)

            # Transform bboxes
            transformed_bboxes = [AnnotationProcessor.transform_bbox(b, meta) for b in bboxes]
            labels = list({b.label for b in transformed_bboxes})

            record = {
                "image_id": img_id,
                "domain": "chest",
                "image_path": str(out_path.relative_to(PROJECT_ROOT)),
                "original_path": "synthetic",
                "original_width": meta.original_width,
                "original_height": meta.original_height,
                "processed_width": meta.target_width,
                "processed_height": meta.target_height,
                "labels": ";".join(labels) if labels else "No finding",
                "has_finding": len(labels) > 0,
                "annotation_references": json.dumps([b.to_dict() for b in transformed_bboxes]),
                "dataset_split": split_map.get(img_id, "train"),
                "processing_status": "success",
            }
            processed_records.append(record)

        logger.info(f"Sample VinDr-CXR preparation complete. Generated {len(processed_records)} records.")
        return processed_records

    # Full raw dataset processing
    logger.info("Processing raw VinDr-CXR dataset...")
    train_annotations = AnnotationProcessor.parse_vindr_csv(annotations_train_file) if annotations_train_file.is_file() else {}
    test_annotations = AnnotationProcessor.parse_vindr_csv(annotations_test_file) if annotations_test_file.is_file() else {}

    # Discover images
    raw_images = list(raw_root.rglob("*.dicom")) + list(raw_root.rglob("*.dcm")) + list(raw_root.rglob("*.png"))
    if sample_limit:
        raw_images = raw_images[:sample_limit]

    train_ids = []
    test_ids = []
    for p in raw_images:
        img_id = p.stem
        # Distinguish train vs test from path or annotation file
        if "test" in str(p.parent).lower() or img_id in test_annotations:
            test_ids.append(img_id)
        else:
            train_ids.append(img_id)

    split_map = splitter.split_vindr(train_ids, test_ids, val_ratio=val_ratio)

    for p in raw_images:
        img_id = p.stem
        out_path = output_dir / f"{img_id}.png"
        try:
            processed = processor.process(p)
            processor.save_processed(processed, out_path, save_rgb=True)

            raw_bboxes = train_annotations.get(img_id, []) or test_annotations.get(img_id, [])
            transformed_bboxes = [AnnotationProcessor.transform_bbox(b, processed.transformation) for b in raw_bboxes]
            labels = list({b.label for b in transformed_bboxes})

            record = {
                "image_id": img_id,
                "domain": "chest",
                "image_path": str(out_path.relative_to(PROJECT_ROOT)),
                "original_path": str(p.relative_to(PROJECT_ROOT)),
                "original_width": processed.transformation.original_width,
                "original_height": processed.transformation.original_height,
                "processed_width": processed.transformation.target_width,
                "processed_height": processed.transformation.target_height,
                "labels": ";".join(labels) if labels else "No finding",
                "has_finding": len(labels) > 0,
                "annotation_references": json.dumps([b.to_dict() for b in transformed_bboxes]),
                "dataset_split": split_map.get(img_id, "train"),
                "processing_status": "success",
            }
            processed_records.append(record)
        except Exception as e:
            logger.error(f"Failed to process {p}: {e}")
            processed_records.append({
                "image_id": img_id,
                "domain": "chest",
                "image_path": "",
                "original_path": str(p.relative_to(PROJECT_ROOT)),
                "original_width": 0,
                "original_height": 0,
                "processed_width": target_size[0],
                "processed_height": target_size[1],
                "labels": "",
                "has_finding": False,
                "annotation_references": "[]",
                "dataset_split": split_map.get(img_id, "train"),
                "processing_status": f"failed: {e}",
            })

    return processed_records


def main() -> None:
    """Main."""
    parser = argparse.ArgumentParser(description="Prepare VinDr-CXR dataset.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/vindr_cxr", help="Raw dataset root")
    parser.add_argument("--output-dir", type=str, default="data/processed/chest", help="Output directory")
    parser.add_argument("--target-size", type=int, default=1024, help="Target image size (width=height)")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Ratio of training split for validation")
    parser.add_argument("--sample", type=int, default=None, help="Process limited samples or run synthetic demo")
    args = parser.parse_args()

    records = prepare_vindr(
        raw_root=PROJECT_ROOT / args.raw_dir,
        output_dir=PROJECT_ROOT / args.output_dir,
        target_size=(args.target_size, args.target_size),
        val_ratio=args.val_ratio,
        sample_limit=args.sample,
    )
    logger.info(f"Finished VinDr-CXR preparation. Total records: {len(records)}")


if __name__ == "__main__":
    main()
