"""
backend/core/annotation_processor.py
====================================
Phase 3 — Annotation Handling and Coordinate Transformation.

Purpose:
    Robust parsing, normalization, coordinate transformation, and boundary
    validation for reference bounding boxes and segmentation masks.

Coordinate Convention:
    - Default Internal Format: PASCAL VOC style [xmin, ymin, xmax, ymax] in absolute
      pixel coordinates relative to the top-left image origin (0, 0).
    - x corresponds to image columns (horizontal: 0 <= x <= width).
    - y corresponds to image rows (vertical: 0 <= y <= height).
    - Clamping: All coordinates are validated and strictly clamped to [0, width]
      and [0, height]. Degenerate boxes (xmin >= xmax or ymin >= ymax) are flagged
      or rejected.
    - Resizing Transformations: Annotations are transformed synchronously with
      the image's TransformationMeta so that letterboxing and scaling never
      desynchronize visual evidence from reference labels.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Import csv
import csv
# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Import symbols from dataclasses
from dataclasses import asdict, dataclass
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any

# Process and annotate radiographic images with OpenCV
import cv2
# Perform numerical array and matrix operations
import numpy as np

# Import core analysis, localization, and verification logic
from backend.core.image_processor import TransformationMeta

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """
    Standardized bounding box representation.

    Attributes:
        xmin: Left pixel coordinate.
        ymin: Top pixel coordinate.
        xmax: Right pixel coordinate.
        ymax: Bottom pixel coordinate.
        label: Clinical finding or anatomical class name.
        rad_id: Radiologist ID (if present, e.g. VinDr-CXR).
        confidence: Confidence score if prediction, None if reference annotation.
        is_reference: True if ground-truth reference annotation, False if AI prediction.
    """
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    label: str
    rad_id: str | None = None
    confidence: float | None = None
    is_reference: bool = True

    @property
    def width(self) -> float:
        """Width."""
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        """Height."""
        return max(0.0, self.ymax - self.ymin)

    @property
    def area(self) -> float:
        """Area."""
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        """Center."""
        return ((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)

    @property
    def is_valid(self) -> bool:
        """True if width and height are strictly positive."""
        return self.xmax > self.xmin and self.ymax > self.ymin

    def to_pascal(self) -> list[float]:
        """Returns [xmin, ymin, xmax, ymax]."""
        return [self.xmin, self.ymin, self.xmax, self.ymax]

    def to_coco(self) -> list[float]:
        """Returns [x, y, width, height] format."""
        return [self.xmin, self.ymin, self.width, self.height]

    def to_normalized(self, image_width: int, image_height: int) -> list[float]:
        """Returns [xmin/W, ymin/H, xmax/W, ymax/H] in [0, 1] range."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")
        return [
            np.clip(self.xmin / image_width, 0.0, 1.0),
            np.clip(self.ymin / image_height, 0.0, 1.0),
            np.clip(self.xmax / image_width, 0.0, 1.0),
            np.clip(self.ymax / image_height, 0.0, 1.0),
        ]

    def to_dict(self) -> dict[str, Any]:
        """To dict."""
        return asdict(self)


@dataclass
class SegmentationPolygon:
    """
    Polygon representation for segmentation masks (e.g. FracAtlas).

    Attributes:
        points: Ordered list of (x, y) coordinates forming the polygon perimeter.
        label: Anatomical region or fracture class name.
        is_reference: True if reference ground truth.
    """
    points: list[tuple[float, float]]
    label: str
    is_reference: bool = True

    def to_mask(self, width: int, height: int) -> np.ndarray:
        """Renders the polygon into a 2D binary uint8 mask of shape (height, width)."""
        mask = np.zeros((height, width), dtype=np.uint8)
        if len(self.points) >= 3:
            pts = np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 1)
        return mask

    def bounding_box(self) -> BoundingBox | None:
        """Computes the minimal bounding box enclosing this polygon."""
        if not self.points:
            return None
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return BoundingBox(
            xmin=min(xs),
            ymin=min(ys),
            xmax=max(xs),
            ymax=max(ys),
            label=self.label,
            is_reference=self.is_reference,
        )


class AnnotationProcessor:
    """
    Handles coordinate transformations, validations, and format conversions.
    """

    @staticmethod
    def clamp_bbox(bbox: BoundingBox, max_width: int, max_height: int) -> BoundingBox:
        """
        Clamps bounding box coordinates to lie strictly within [0, max_width] and [0, max_height].
        """
        xmin = float(np.clip(bbox.xmin, 0, max_width))
        ymin = float(np.clip(bbox.ymin, 0, max_height))
        xmax = float(np.clip(bbox.xmax, 0, max_width))
        ymax = float(np.clip(bbox.ymax, 0, max_height))

        return BoundingBox(
            xmin=min(xmin, xmax),
            ymin=min(ymin, ymax),
            xmax=max(xmin, xmax),
            ymax=max(ymin, ymax),
            label=bbox.label,
            rad_id=bbox.rad_id,
            confidence=bbox.confidence,
            is_reference=bbox.is_reference,
        )

    @classmethod
    def transform_bbox(
        cls,
        bbox: BoundingBox,
        meta: TransformationMeta,
    ) -> BoundingBox:
        """
        Transforms bounding box from raw image coordinate space to processed/padded canvas space.
        Formula:
            x_new = x_old * scale_x + pad_left
            y_new = y_old * scale_y + pad_top
        """
        new_xmin = bbox.xmin * meta.scale_x + meta.pad_left
        new_ymin = bbox.ymin * meta.scale_y + meta.pad_top
        new_xmax = bbox.xmax * meta.scale_x + meta.pad_left
        new_ymax = bbox.ymax * meta.scale_y + meta.pad_top

        transformed = BoundingBox(
            xmin=new_xmin,
            ymin=new_ymin,
            xmax=new_xmax,
            ymax=new_ymax,
            label=bbox.label,
            rad_id=bbox.rad_id,
            confidence=bbox.confidence,
            is_reference=bbox.is_reference,
        )
        return cls.clamp_bbox(transformed, meta.target_width, meta.target_height)

    @classmethod
    def inverse_transform_bbox(
        cls,
        bbox: BoundingBox,
        meta: TransformationMeta,
    ) -> BoundingBox:
        """
        Projects a bounding box from processed/padded canvas space back onto raw image space.
        Used when mapping AI detections back to original diagnostic resolution.
        Formula:
            x_raw = (x_proc - pad_left) / scale_x
            y_raw = (y_proc - pad_top) / scale_y
        """
        raw_xmin = (bbox.xmin - meta.pad_left) / meta.scale_x
        raw_ymin = (bbox.ymin - meta.pad_top) / meta.scale_y
        raw_xmax = (bbox.xmax - meta.pad_left) / meta.scale_x
        raw_ymax = (bbox.ymax - meta.pad_top) / meta.scale_y

        inv = BoundingBox(
            xmin=raw_xmin,
            ymin=raw_ymin,
            xmax=raw_xmax,
            ymax=raw_ymax,
            label=bbox.label,
            rad_id=bbox.rad_id,
            confidence=bbox.confidence,
            is_reference=bbox.is_reference,
        )
        return cls.clamp_bbox(inv, meta.original_width, meta.original_height)

    @classmethod
    def transform_polygon(
        cls,
        polygon: SegmentationPolygon,
        meta: TransformationMeta,
    ) -> SegmentationPolygon:
        """
        Transforms polygon vertex coordinates into processed canvas space.
        """
        transformed_points: list[tuple[float, float]] = []
        for x, y in polygon.points:
            new_x = float(np.clip(x * meta.scale_x + meta.pad_left, 0, meta.target_width))
            new_y = float(np.clip(y * meta.scale_y + meta.pad_top, 0, meta.target_height))
            transformed_points.append((new_x, new_y))

        return SegmentationPolygon(
            points=transformed_points,
            label=polygon.label,
            is_reference=polygon.is_reference,
        )

    @classmethod
    def transform_mask(
        cls,
        mask: np.ndarray,
        meta: TransformationMeta,
    ) -> np.ndarray:
        """
        Transforms a binary segmentation mask into the target canvas space
        using nearest-neighbor interpolation to preserve discrete mask values.
        """
        # Resize to scaled dimensions
        scaled_mask = cv2.resize(
            mask,
            (meta.scaled_width, meta.scaled_height),
            interpolation=cv2.INTER_NEAREST,
        )
        # Pad to target canvas
        padded_mask = cv2.copyMakeBorder(
            scaled_mask,
            top=meta.pad_top,
            bottom=meta.pad_bottom,
            left=meta.pad_left,
            right=meta.pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )
        return padded_mask

    # ── Dataset Specific Parsers ──────────────────────────────────────────────

    @staticmethod
    def parse_vindr_csv(csv_path: Path | str) -> dict[str, list[BoundingBox]]:
        """
        Parses VinDr-CXR annotations CSV.
        Expected columns: image_id, class_name, rad_id, x_min, y_min, x_max, y_max
        Returns:
            Dict mapping image_id -> list of BoundingBox objects.
            Images with "No finding" will map to an empty list.
        """
        path = Path(csv_path)
        if not path.is_file():
            return {}

        annotations: dict[str, list[BoundingBox]] = {}
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row.get("image_id", "").strip()
                if not img_id:
                    continue
                if img_id not in annotations:
                    annotations[img_id] = []

                class_name = row.get("class_name", "").strip()
                if class_name.lower() in {"no finding", "normal"}:
                    continue

                try:
                    xmin = float(row["x_min"])
                    ymin = float(row["y_min"])
                    xmax = float(row["x_max"])
                    ymax = float(row["y_max"])
                    rad_id = row.get("rad_id", "").strip() or None

                    if xmax > xmin and ymax > ymin:
                        annotations[img_id].append(
                            BoundingBox(
                                xmin=xmin,
                                ymin=ymin,
                                xmax=xmax,
                                ymax=ymax,
                                label=class_name,
                                rad_id=rad_id,
                                is_reference=True,
                            )
                        )
                except (ValueError, KeyError):
                    continue

        return annotations

    @staticmethod
    def parse_coco_json(
        json_path: Path | str,
    ) -> tuple[dict[str, list[BoundingBox]], dict[str, list[SegmentationPolygon]]]:
        """
        Parses FracAtlas COCO JSON annotations.
        COCO bbox format: [x, y, width, height] -> converted to [xmin, ymin, xmax, ymax].
        Returns:
            (bboxes_by_filename, polygons_by_filename)
        """
        path = Path(json_path)
        if not path.is_file():
            return {}, {}

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read COCO JSON {path}: {e}")
            return {}, {}

        # Build category map: category_id -> name
        categories = {c["id"]: c["name"] for c in data.get("categories", [])}

        # Build image map: image_id -> file_name
        image_files = {img["id"]: img.get("file_name", "") for img in data.get("images", [])}

        bboxes: dict[str, list[BoundingBox]] = {fn: [] for fn in image_files.values()}
        polygons: dict[str, list[SegmentationPolygon]] = {fn: [] for fn in image_files.values()}

        for ann in data.get("annotations", []):
            img_id = ann.get("image_id")
            file_name = image_files.get(img_id)
            if not file_name:
                continue

            cat_id = ann.get("category_id")
            label = categories.get(cat_id, "fracture")

            # Parse BBox
            raw_bbox = ann.get("bbox")
            if raw_bbox and len(raw_bbox) == 4:
                x, y, w, h = [float(v) for v in raw_bbox]
                if w > 0 and h > 0:
                    bboxes[file_name].append(
                        BoundingBox(
                            xmin=x,
                            ymin=y,
                            xmax=x + w,
                            ymax=y + h,
                            label=label,
                            is_reference=True,
                        )
                    )

            # Parse Segmentation
            seg_list = ann.get("segmentation", [])
            if isinstance(seg_list, list):
                for seg in seg_list:
                    if isinstance(seg, list) and len(seg) >= 6:
                        # Pairs of (x, y)
                        pts = [(float(seg[i]), float(seg[i + 1])) for i in range(0, len(seg) - 1, 2)]
                        polygons[file_name].append(
                            SegmentationPolygon(
                                points=pts,
                                label=label,
                                is_reference=True,
                            )
                        )

        return bboxes, polygons

    @staticmethod
    def parse_vott_csv(csv_path: Path | str) -> dict[str, list[BoundingBox]]:
        """
        Parses FracAtlas VoTT CSV annotations.
        Expected columns: image, xmin, ymin, xmax, ymax, label
        """
        path = Path(csv_path)
        if not path.is_file():
            return {}

        annotations: dict[str, list[BoundingBox]] = {}
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_name = row.get("image", "").strip()
                if not img_name:
                    continue
                if img_name not in annotations:
                    annotations[img_name] = []

                try:
                    xmin = float(row["xmin"])
                    ymin = float(row["ymin"])
                    xmax = float(row["xmax"])
                    ymax = float(row["ymax"])
                    label = row.get("label", "fracture").strip() or "fracture"

                    if xmax > xmin and ymax > ymin:
                        annotations[img_name].append(
                            BoundingBox(
                                xmin=xmin,
                                ymin=ymin,
                                xmax=xmax,
                                ymax=ymax,
                                label=label,
                                is_reference=True,
                            )
                        )
                except (ValueError, KeyError):
                    continue

        return annotations
