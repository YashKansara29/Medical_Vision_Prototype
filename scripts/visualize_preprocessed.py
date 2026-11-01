"""
scripts/visualize_preprocessed.py
=================================
Phase 3 — Visual Preprocessing & Annotation Verification.

Purpose:
    Renders side-by-side diagnostic validation panels:
    - Left Panel: Original raw X-ray.
    - Right Panel: Processed letterboxed image with overlaid Ground-Truth
      Reference Bounding Boxes and Segmentation Masks.
    - Prominent banner clearly labeling annotations as:
      "REFERENCE ANNOTATIONS (GROUND TRUTH) — NOT AI PREDICTIONS".

Outputs:
    Saves visual comparison figures to:
    outputs/evidence_maps/visual_validation/

Usage:
    python scripts/visualize_preprocessed.py [--output-dir outputs/evidence_maps/visual_validation]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.core.annotation_processor import BoundingBox
from scripts.prepare_fracatlas import generate_synthetic_fracture_phantom
from scripts.prepare_vindr import generate_synthetic_chest_phantom

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_visual_validation_panel(
    original_img: np.ndarray,
    processed_img: np.ndarray,
    bboxes: list[BoundingBox],
    polygons: list[dict] | None = None,
    title: str = "Medical X-Ray Verification",
    output_path: Path | str | None = None,
) -> np.ndarray:
    """
    Renders a side-by-side comparison figure with matplotlib.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
    fig.patch.set_facecolor("#1a1a24")

    # Super-title clearly identifying reference ground truth
    fig.suptitle(
        "DIAGNOSTIC VERIFICATION PANEL\n[REFERENCE ANNOTATIONS (GROUND TRUTH) — NOT AI PREDICTIONS]",
        fontsize=13,
        fontweight="bold",
        color="#00e5ff",
        y=0.98,
    )

    # ── Left: Original X-Ray ──────────────────────────────────────────────────
    orig_h, orig_w = original_img.shape[:2]
    ax1.imshow(original_img, cmap="gray")
    ax1.set_title(
        f"Original X-Ray (Raw Resolution: {orig_w} x {orig_h})",
        fontsize=11,
        color="#ffffff",
        pad=10,
    )
    ax1.axis("off")

    # ── Right: Processed X-Ray with Reference Annotations ─────────────────────
    proc_display = processed_img.copy()
    if len(proc_display.shape) == 2:
        proc_display = cv2.cvtColor(proc_display, cv2.COLOR_GRAY2RGB)

    overlay = proc_display.copy()

    # Draw Polygons (translucent fill)
    if polygons:
        for poly in polygons:
            pts = poly.get("points", [])
            if len(pts) >= 3:
                cv_pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [cv_pts], (255, 100, 0))

    # Blend overlay
    cv2.addWeighted(overlay, 0.4, proc_display, 0.6, 0, proc_display)

    # Draw Bounding Boxes with prominent labels
    for bbox in bboxes:
        x1, y1 = int(round(bbox.xmin)), int(round(bbox.ymin))
        x2, y2 = int(round(bbox.xmax)), int(round(bbox.ymax))

        # Green bounding box for reference
        cv2.rectangle(proc_display, (x1, y1), (x2, y2), (0, 255, 128), 3)

        label_text = f"REF: {bbox.label}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(proc_display, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), (0, 255, 128), -1)
        cv2.putText(
            proc_display,
            label_text,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    proc_h, proc_w = proc_display.shape[:2]
    ax2.imshow(proc_display)
    ax2.set_title(
        f"Processed Canvas ({proc_w} x {proc_h}) + Reference BBox/Masks",
        fontsize=11,
        color="#ffffff",
        pad=10,
    )
    ax2.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out), facecolor=fig.get_facecolor(), edgecolor="none")
        logger.info(f"Saved visual verification panel to {out}")

    plt.close(fig)
    return proc_display


def generate_validation_samples(output_dir: Path) -> list[Path]:
    """
    Generates validation panels for both Chest and Fracture domains.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    # 1. Chest X-Ray Visual Sample
    chest_raw, chest_bboxes = generate_synthetic_chest_phantom("sample_chest", width=1280, height=1520)
    # Process with letterboxing
    from backend.core.annotation_processor import AnnotationProcessor
    from backend.core.image_processor import ImageProcessor
    proc = ImageProcessor(target_size=(1024, 1024), preserve_aspect_ratio=True)
    processed_chest, meta_chest = proc.resize_preserving_aspect(chest_raw, (1024, 1024))
    t_bboxes_chest = [AnnotationProcessor.transform_bbox(b, meta_chest) for b in chest_bboxes]

    chest_out = output_dir / "chest_preprocessing_validation.png"
    create_visual_validation_panel(
        original_img=chest_raw,
        processed_img=processed_chest,
        bboxes=t_bboxes_chest,
        title="Chest X-Ray Preprocessing & Reference Annotation",
        output_path=chest_out,
    )
    generated_files.append(chest_out)

    # 2. Fracture X-Ray Visual Sample
    fx_raw, fx_bboxes, fx_polys = generate_synthetic_fracture_phantom("sample_fx", anatomy="Hand", is_fracture=True, width=1000, height=1400)
    processed_fx, meta_fx = proc.resize_preserving_aspect(fx_raw, (1024, 1024))
    t_bboxes_fx = [AnnotationProcessor.transform_bbox(b, meta_fx) for b in fx_bboxes]
    t_polys_fx = [{"points": AnnotationProcessor.transform_polygon(p, meta_fx).points} for p in fx_polys]

    fx_out = output_dir / "fracture_preprocessing_validation.png"
    create_visual_validation_panel(
        original_img=fx_raw,
        processed_img=processed_fx,
        bboxes=t_bboxes_fx,
        polygons=t_polys_fx,
        title="Musculoskeletal Fracture Preprocessing & Reference Annotation",
        output_path=fx_out,
    )
    generated_files.append(fx_out)

    return generated_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate preprocessing visual validation panels.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evidence_maps/visual_validation",
        help="Directory to save comparison panels",
    )
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.output_dir
    files = generate_validation_samples(out_dir)
    logger.info(f"Visual validation complete. Generated {len(files)} panels under {out_dir}")


if __name__ == "__main__":
    main()
