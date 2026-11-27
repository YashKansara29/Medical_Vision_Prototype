"""
scripts/prepare_fracatlas.py
============================
Phase 3 — FracAtlas Preprocessing and Stratified Split Pipeline.

Purpose:
    Converts raw FracAtlas musculoskeletal X-rays (JPEG / PNG) to standardized,
    8-bit normalized letterboxed PNGs (1024x1024), transforms bounding boxes and
    segmentation polygons synchronously, and generates deterministic stratified
    splits (80% train / 10% val / 10% test, random_seed=42).

Usage:
    python scripts/prepare_fracatlas.py [--target-size 1024] [--sample N]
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
from backend.core.annotation_processor import AnnotationProcessor, BoundingBox, SegmentationPolygon
# Import core analysis, localization, and verification logic
from backend.core.dataset_splitter import DatasetSplitter
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor, ProcessedImage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_synthetic_fracture_phantom(
    image_id: str,
    anatomy: str = "Hand",
    is_fracture: bool = True,
    width: int = 1024,
    height: int = 1024,
) -> tuple[np.ndarray, list[BoundingBox], list[SegmentationPolygon]]:
    """
    Generates a realistic synthetic musculoskeletal X-ray phantom for pipeline
    testing when full raw datasets have not yet been downloaded.

    Includes:
    - Dark air background.
    - Soft tissue silhouette (gray).
    - Cortical bone shaft (dense radiopaque white).
    - Medullary bone canal (intermediate density).
    - If is_fracture=True: A radiolucent fracture line breaking cortical bone continuity,
      with an accurate reference bounding box and polygon mask.
    """
    # Background (air)
    img = np.full((height, width), 20, dtype=np.uint8)

    # Soft tissue contour
    cv2.ellipse(img, (width // 2, height // 2), (int(width * 0.28), int(height * 0.45)), 0, 0, 360, 60, -1)

    # Cortical bone (long bone shaft - dense white)
    bone_left = int(width * 0.40)
    bone_right = int(width * 0.60)
    bone_top = int(height * 0.10)
    bone_bottom = int(height * 0.90)
    cv2.rectangle(img, (bone_left, bone_top), (bone_right, bone_bottom), 200, -1)

    # Medullary canal (slightly darker interior)
    canal_left = int(width * 0.45)
    canal_right = int(width * 0.55)
    cv2.rectangle(img, (canal_left, bone_top), (canal_right, bone_bottom), 140, -1)

    # Bone epiphysis / joint expansion at ends
    cv2.circle(img, (width // 2, bone_top + int(height * 0.05)), int(width * 0.15), 190, -1)
    cv2.circle(img, (width // 2, bone_bottom - int(height * 0.05)), int(width * 0.15), 190, -1)

    bboxes: list[BoundingBox] = []
    polygons: list[SegmentationPolygon] = []

    if is_fracture:
        # Transverse / oblique fracture line (black lucent fracture gap)
        fx_y = int(height * 0.52)
        fx_pts = np.array([
            [bone_left - 5, fx_y - 8],
            [bone_left + int(width * 0.08), fx_y + 2],
            [bone_right + 5, fx_y - 4],
            [bone_right + 5, fx_y + 4],
            [bone_left + int(width * 0.08), fx_y + 10],
            [bone_left - 5, fx_y],
        ], dtype=np.int32)

        cv2.fillPoly(img, [fx_pts], 25)

        # Bounding box around fracture site
        bbox = BoundingBox(
            xmin=float(bone_left - 10),
            ymin=float(fx_y - 20),
            xmax=float(bone_right + 10),
            ymax=float(fx_y + 25),
            label=f"{anatomy} Fracture",
            is_reference=True,
        )
        bboxes.append(bbox)

        # Polygon around fracture gap
        poly_points = [(float(pt[0]), float(pt[1])) for pt in fx_pts]
        polygon = SegmentationPolygon(
            points=poly_points,
            label=f"{anatomy} Fracture",
            is_reference=True,
        )
        polygons.append(polygon)

    # Gaussian blur to simulate radiographic penumbra
    img = cv2.GaussianBlur(img, (15, 15), 0)

    return img, bboxes, polygons


def prepare_fracatlas(
    raw_root: Path,
    output_dir: Path,
    target_size: tuple[int, int] = (1024, 1024),
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    sample_limit: int | None = None,
    demo_mode: bool = False,
) -> list[dict]:
    """
    Executes the FracAtlas preparation pipeline.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = ImageProcessor(target_size=target_size, preserve_aspect_ratio=True)
    splitter = DatasetSplitter(random_seed=42)

    # Check for raw files
    images_dir = raw_root / "images"
    has_raw_data = images_dir.is_dir() and any(images_dir.rglob("*.jpg")) or any(images_dir.rglob("*.png"))

    processed_records: list[dict] = []

    existing_images = [p for p in output_dir.glob("*.png") if not p.name.startswith(".")]
    if not has_raw_data and existing_images and not demo_mode and sample_limit is None:
        logger.info(f"Loading {len(existing_images)} existing processed fracture images from {output_dir}")
        for p in existing_images:
            img_id = p.stem
            is_fx = "fx" in img_id.lower() or "fracture" in img_id.lower()
            anatomy = "Hand"
            for a in ["hand", "leg", "hip", "shoulder"]:
                if a in img_id.lower():
                    anatomy = a.capitalize()
                    break
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                w, h = target_size
            processed_records.append({
                "image_id": img_id,
                "domain": "fracture",
                "anatomy": anatomy,
                "image_path": str(p.relative_to(PROJECT_ROOT)),
                "original_path": "synthetic" if "synth" in img_id else str(raw_root / f"{img_id}.jpg"),
                "original_width": w,
                "original_height": h,
                "processed_width": w,
                "processed_height": h,
                "labels": f"{anatomy} Fracture" if is_fx else "No fracture",
                "has_finding": is_fx,
                "annotation_references": "[]",
                "dataset_split": "train",
                "processing_status": "success",
            })
        return processed_records

    if not has_raw_data and not demo_mode and sample_limit is None:
        logger.warning(f"No FracAtlas files found under {raw_root}.")
        logger.info("To download FracAtlas, visit: https://figshare.com/articles/dataset/The_dataset/22363012")
        logger.info("To run in sample verification mode, use: python scripts/prepare_fracatlas.py --sample 6")
        return []

    if not has_raw_data and (demo_mode or sample_limit is not None):
        count = sample_limit if sample_limit is not None else 6
        logger.info(f"Running FracAtlas in SAMPLE VERIFICATION mode with {count} synthetic phantoms...")

        anatomies = ["Hand", "Leg", "Hip", "Shoulder"]
        sample_meta = []
        for i in range(count):
            img_id = f"fracatlas_synth_{i + 1:04d}"
            anatomy = anatomies[i % len(anatomies)]
            is_fx = (i % 2 == 0)  # Alternate fracture positive / negative
            sample_meta.append({
                "image_id": img_id,
                "anatomy": anatomy,
                "is_fracture": is_fx,
            })

        split_map = splitter.split_fracatlas(
            sample_meta,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        for meta in sample_meta:
            img_id = meta["image_id"]
            anatomy = meta["anatomy"]
            is_fx = meta["is_fracture"]

            phantom, bboxes, polygons = generate_synthetic_fracture_phantom(
                img_id,
                anatomy=anatomy,
                is_fracture=is_fx,
                width=1100,
                height=1300,
            )

            processed_gray, t_meta = processor.resize_preserving_aspect(phantom, target_size=target_size)
            rgb = cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2RGB)
            processed_img = ProcessedImage(
                grayscale=processed_gray,
                rgb=rgb,
                transformation=t_meta,
                source_format="SYNTHETIC_PHANTOM",
            )

            out_path = output_dir / f"{img_id}.png"
            processor.save_processed(processed_img, out_path, save_rgb=True)

            transformed_bboxes = [AnnotationProcessor.transform_bbox(b, t_meta) for b in bboxes]
            labels = [b.label for b in transformed_bboxes] if transformed_bboxes else ["No fracture"]

            record = {
                "image_id": img_id,
                "domain": "fracture",
                "anatomy": anatomy,
                "image_path": str(out_path.relative_to(PROJECT_ROOT)),
                "original_path": "synthetic",
                "original_width": t_meta.original_width,
                "original_height": t_meta.original_height,
                "processed_width": t_meta.target_width,
                "processed_height": t_meta.target_height,
                "labels": ";".join(labels),
                "has_finding": is_fx,
                "annotation_references": json.dumps([b.to_dict() for b in transformed_bboxes]),
                "dataset_split": split_map.get(img_id, "train"),
                "processing_status": "success",
            }
            processed_records.append(record)

        logger.info(f"Sample FracAtlas preparation complete. Generated {len(processed_records)} records.")
        return processed_records

    # Full raw dataset processing
    logger.info("Processing raw FracAtlas dataset...")
    coco_json_path = next(raw_root.rglob("*coco*.json"), None)
    vott_csv_path = next(raw_root.rglob("*vott*.csv"), None) or next(raw_root.rglob("*.csv"), None)

    coco_bboxes, coco_polys = ({}, {})
    if coco_json_path and coco_json_path.is_file():
        coco_bboxes, coco_polys = AnnotationProcessor.parse_coco_json(coco_json_path)

    vott_bboxes = {}
    if vott_csv_path and vott_csv_path.is_file():
        vott_bboxes = AnnotationProcessor.parse_vott_csv(vott_csv_path)

    raw_images = list(raw_root.rglob("*.jpg")) + list(raw_root.rglob("*.png"))
    if sample_limit:
        raw_images = raw_images[:sample_limit]

    # Pre-scan for stratification
    sample_records = []
    for p in raw_images:
        parent_name = p.parent.name.lower()
        is_fx = "non" not in parent_name and ("fracture" in parent_name or "fractured" in parent_name)
        # Infer anatomy from name or folder
        anatomy = "unknown"
        for ant in ["hand", "leg", "hip", "shoulder"]:
            if ant in str(p).lower():
                anatomy = ant.capitalize()
                break
        sample_records.append({
            "file_name": p.name,
            "path": p,
            "is_fracture": is_fx,
            "anatomy": anatomy,
        })

    split_map = splitter.split_fracatlas(
        sample_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    for item in sample_records:
        p: Path = item["path"]
        fn = p.name
        img_id = p.stem
        out_path = output_dir / f"{img_id}.png"

        try:
            processed = processor.process(p)
            processor.save_processed(processed, out_path, save_rgb=True)

            raw_bboxes = coco_bboxes.get(fn, []) or vott_bboxes.get(fn, [])
            transformed_bboxes = [AnnotationProcessor.transform_bbox(b, processed.transformation) for b in raw_bboxes]
            labels = [b.label for b in transformed_bboxes] if transformed_bboxes else (["Fracture"] if item["is_fracture"] else ["No fracture"])

            record = {
                "image_id": img_id,
                "domain": "fracture",
                "anatomy": item["anatomy"],
                "image_path": str(out_path.relative_to(PROJECT_ROOT)),
                "original_path": str(p.relative_to(PROJECT_ROOT)),
                "original_width": processed.transformation.original_width,
                "original_height": processed.transformation.original_height,
                "processed_width": processed.transformation.target_width,
                "processed_height": processed.transformation.target_height,
                "labels": ";".join(labels),
                "has_finding": item["is_fracture"],
                "annotation_references": json.dumps([b.to_dict() for b in transformed_bboxes]),
                "dataset_split": split_map.get(fn, "train"),
                "processing_status": "success",
            }
            processed_records.append(record)
        except Exception as e:
            logger.error(f"Failed to process {p}: {e}")
            processed_records.append({
                "image_id": img_id,
                "domain": "fracture",
                "anatomy": item["anatomy"],
                "image_path": "",
                "original_path": str(p.relative_to(PROJECT_ROOT)),
                "original_width": 0,
                "original_height": 0,
                "processed_width": target_size[0],
                "processed_height": target_size[1],
                "labels": "",
                "has_finding": item["is_fracture"],
                "annotation_references": "[]",
                "dataset_split": split_map.get(fn, "train"),
                "processing_status": f"failed: {e}",
            })

    return processed_records


def main() -> None:
    """Main."""
    parser = argparse.ArgumentParser(description="Prepare FracAtlas dataset.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/fracatlas", help="Raw dataset root")
    parser.add_argument("--output-dir", type=str, default="data/processed/fracture", help="Output directory")
    parser.add_argument("--target-size", type=int, default=1024, help="Target image size")
    parser.add_argument("--sample", type=int, default=None, help="Process limited samples or run synthetic demo")
    args = parser.parse_args()

    records = prepare_fracatlas(
        raw_root=PROJECT_ROOT / args.raw_dir,
        output_dir=PROJECT_ROOT / args.output_dir,
        target_size=(args.target_size, args.target_size),
        sample_limit=args.sample,
    )
    logger.info(f"Finished FracAtlas preparation. Total records: {len(records)}")


if __name__ == "__main__":
    main()
