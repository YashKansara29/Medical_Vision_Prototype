"""
backend/core/evidence_localization.py
=====================================
Phase 8 — Visual Evidence Visualization & Anatomical Localization Evaluation.

Purpose:
    Provides OpenCV + Matplotlib visualization utilities, strict separation
    between ground-truth reference annotations / model predictions / evidence maps,
    coordinate validation and conversions, Intersection over Union (IoU),
    localization matching, laterality evaluation, and structured evidence statuses.

Critical Distinctions (Scientific Integrity):
    A. Ground-Truth Annotations (`AnnotationOrigin.GROUND_TRUTH_REFERENCE`):
       Provided exclusively by dataset radiologists or reference annotation sources.
       Rendered with SOLID emerald-green lines and `[REF]` prefixes.
       NEVER displayed as AI predictions.

    B. Model-Predicted Localization (`AnnotationOrigin.MODEL_PREDICTION`):
       Produced by an AI model (Gemini VLM coarse ROI or specialized detector).
       Rendered with DASHED amber-orange lines and `[AI PRED]` / `[DETECTOR]` prefixes.

    C. Evidence Maps (`AnnotationOrigin.EVIDENCE_MAP`):
       Spatial visualizations highlighting image regions associated with findings
       or model outputs (e.g. translucent salience/ROI overlays).
       Rendered in a dedicated panel with `[EVIDENCE MAP]` header.

    Evidence Statuses:
       Structured evidence statuses reflect spatial/annotation corroboration only
       and MUST NOT be confused with medical certainty or clinical diagnosis.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Handle in-memory byte and text streams
import io
# Configure application logging
import logging
# Provide mathematical functions and finite checks
import math
# Define enumeration types
from enum import Enum
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Process and annotate radiographic images with OpenCV
import cv2
# Render multi-panel evidence visualization figures
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend safe for FastAPI, Streamlit, and pytest
# Render multi-panel evidence visualization figures
import matplotlib.patches as mpatches
# Render multi-panel evidence visualization figures
import matplotlib.pyplot as plt
# Perform numerical array and matrix operations
import numpy as np
# Validate structured data models and schemas
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


# ── Disclaimers & Visual Constants ────────────────────────────────────────────

EVIDENCE_STATUS_DISCLAIMER = (
    "Evidence statuses indicate spatial or annotation corroboration only and "
    "MUST NOT be confused with medical certainty or clinical diagnosis."
)

VISUAL_DISTINCTION_DISCLAIMER = (
    "Research prototype — Ground-truth reference annotations (solid green) are "
    "strictly separated from AI predictions (dashed amber) and evidence maps."
)

REFERENCE_COLOR_RGB: Tuple[int, int, int] = (0, 200, 83)      # Solid Emerald Green
PREDICTION_COLOR_RGB: Tuple[int, int, int] = (255, 143, 0)    # Dashed Amber Orange
MASK_COLOR_RGB: Tuple[int, int, int] = (0, 229, 255)          # Translucent Cyan
EVIDENCE_TEXT_RGB: Tuple[int, int, int] = (56, 189, 248)      # Sky Blue


# ── Enumerations ──────────────────────────────────────────────────────────────

class AnnotationOrigin(str, Enum):
    """Strict provenance category preventing conflation of ground truth and AI outputs."""
    GROUND_TRUTH_REFERENCE = "ground_truth_reference"
    MODEL_PREDICTION = "model_prediction"
    EVIDENCE_MAP = "evidence_map"


class LocalizationEvidenceStatus(str, Enum):
    """
    Structured evidence statuses for localization corroboration.
    NOTE: These represent technical evidence availability, NOT clinical certainty.
    """
    SUPPORTED_BY_REFERENCE = "supported_by_reference"
    MODEL_LOCALIZATION_AVAILABLE = "model_localization_available"
    NO_LOCALIZATION_AVAILABLE = "no_localization_available"
    UNCERTAIN = "uncertain"
    NOT_VERIFIED = "not_verified"

    @property
    def display_label(self) -> str:
        """Display label."""
        labels = {
            LocalizationEvidenceStatus.SUPPORTED_BY_REFERENCE: "Supported by reference annotation",
            LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE: "Model localization available",
            LocalizationEvidenceStatus.NO_LOCALIZATION_AVAILABLE: "No localization available",
            LocalizationEvidenceStatus.UNCERTAIN: "Uncertain",
            LocalizationEvidenceStatus.NOT_VERIFIED: "Not verified",
        }
        return labels[self]


class LateralityEvaluationStatus(str, Enum):
    """Result of evaluating predicted laterality against reference or spatial geometry."""
    CONCORDANT = "concordant"
    DISCORDANT = "discordant"
    UNSPECIFIED = "unspecified"
    NOT_APPLICABLE = "not_applicable"


# ── Coordinate Validation & Conversion Models ─────────────────────────────────

class CoordinateValidationResult(BaseModel):
    """Outcome of validating a 4-element bounding box."""
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    coordinate_space: str = "normalized"
    validated_box: Optional[List[float]] = None


class LocalizationBox(BaseModel):
    """
    Validated bounding box carrying strict provenance metadata.
    Internal coordinates are stored in PASCAL VOC order: [xmin, ymin, xmax, ymax].
    """
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    label: str
    origin: AnnotationOrigin
    laterality: str = "none"
    anatomical_region: str = ""
    confidence: Optional[float] = None
    is_approximate: bool = False
    coordinate_space: str = Field(default="normalized", description="'normalized' [0,1] or 'pixel'")
    source_name: str = Field(default="", description="e.g. 'VinDr-CXR R1', 'Gemini VLM', 'YOLO Chest'")
    evidence_status: LocalizationEvidenceStatus = LocalizationEvidenceStatus.NOT_VERIFIED

    @model_validator(mode="after")
    def validate_geometry_and_provenance(self) -> "LocalizationBox":
        """Validate geometry and provenance."""
        for name, val in [("xmin", self.xmin), ("ymin", self.ymin), ("xmax", self.xmax), ("ymax", self.ymax)]:
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                raise ValueError(f"Coordinate '{name}' must be a finite number, got {val}.")

        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError(
                f"Degenerate bounding box [{self.xmin}, {self.ymin}, {self.xmax}, {self.ymax}]: "
                "requires xmax > xmin and ymax > ymin."
            )

        if self.coordinate_space == "normalized":
            for name, val in [("xmin", self.xmin), ("ymin", self.ymin), ("xmax", self.xmax), ("ymax", self.ymax)]:
                if val < 0.0 or val > 1.0:
                    raise ValueError(f"Normalized coordinate '{name}'={val} is outside [0.0, 1.0].")
        elif self.coordinate_space == "pixel":
            if self.xmin < 0.0 or self.ymin < 0.0:
                raise ValueError(f"Pixel coordinates cannot be negative: [{self.xmin}, {self.ymin}].")
        else:
            raise ValueError(f"Unsupported coordinate_space '{self.coordinate_space}'. Use 'normalized' or 'pixel'.")

        if self.origin == AnnotationOrigin.GROUND_TRUTH_REFERENCE and self.is_approximate:
            raise ValueError("Ground-truth reference annotations cannot be flagged as approximate AI predictions.")

        return self

    def to_xyxy(self) -> List[float]:
        """To xyxy."""
        return [float(self.xmin), float(self.ymin), float(self.xmax), float(self.ymax)]

    def to_pixel_box(self, width: int, height: int) -> List[float]:
        """To pixel box."""
        if self.coordinate_space == "pixel":
            return self.to_xyxy()
        return normalized_to_pixel(self.to_xyxy(), width, height)

    def to_normalized_box(self, width: int, height: int) -> List[float]:
        """To normalized box."""
        if self.coordinate_space == "normalized":
            return self.to_xyxy()
        return pixel_to_normalized(self.to_xyxy(), width, height)

    @property
    def display_tag(self) -> str:
        """Strictly distinct display prefix preventing reference vs AI confusion."""
        if self.origin == AnnotationOrigin.GROUND_TRUTH_REFERENCE:
            prefix = "REF [GROUND TRUTH]"
        elif self.origin == AnnotationOrigin.EVIDENCE_MAP:
            prefix = "EVIDENCE MAP"
        else:
            prefix = "AI PRED [APPROX]" if self.is_approximate else "DETECTOR PRED"
        return f"{prefix}: {self.label}"


class EvidenceRegion(BaseModel):
    """Spatial region used to render an Evidence Map overlay."""
    box_norm: List[float] = Field(..., min_length=4, max_length=4)
    label: str
    intensity: float = Field(default=0.75, ge=0.05, le=1.0)
    origin: AnnotationOrigin = AnnotationOrigin.EVIDENCE_MAP
    description: str = ""


class LateralityEvaluationResult(BaseModel):
    """Outcome of evaluating anatomical laterality concordance."""
    status: LateralityEvaluationStatus
    predicted_laterality: str
    reference_laterality: Optional[str] = None
    spatial_side_detected: Optional[str] = None
    notes: str = ""


class LocalizationMatch(BaseModel):
    """Paired match between a model-predicted box and a ground-truth reference box."""
    prediction_index: int
    reference_index: int
    pred_label: str
    ref_label: str
    iou: float
    label_match: bool
    laterality_eval: LateralityEvaluationResult
    evidence_status: LocalizationEvidenceStatus


class LocalizationEvaluationResult(BaseModel):
    """Aggregate localization matching and quantitative IoU metrics."""
    iou_threshold: float
    require_label_match: bool
    total_predictions: int
    total_references: int
    matched_count: int
    unmatched_predictions: List[int] = Field(default_factory=list)
    unmatched_references: List[int] = Field(default_factory=list)
    precision: float
    recall: float
    f1_score: float
    mean_iou: float
    max_iou: float
    matches: List[LocalizationMatch] = Field(default_factory=list)
    per_prediction_status: List[LocalizationEvidenceStatus] = Field(default_factory=list)
    overall_evidence_status: LocalizationEvidenceStatus
    disclaimer: str = EVIDENCE_STATUS_DISCLAIMER


# ── Coordinate Validation & Conversion Helpers ────────────────────────────────

def validate_coordinates(
    coords: Sequence[Any],
    coordinate_space: str = "normalized",
    image_size: Optional[Tuple[int, int]] = None,
) -> CoordinateValidationResult:
    """
    Validates a 4-element bounding box [xmin, ymin, xmax, ymax].
    """
    errors: List[str] = []

    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return CoordinateValidationResult(
            is_valid=False,
            errors=[f"Expected 4 coordinates [xmin, ymin, xmax, ymax], got {coords!r}."],
            coordinate_space=coordinate_space,
        )

    parsed: List[float] = []
    for idx, val in enumerate(coords):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            errors.append(f"Coordinate index {idx} must be numeric, got {type(val).__name__}.")
            continue
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            errors.append(f"Coordinate index {idx} is non-finite ({val}).")
            continue
        parsed.append(fval)

    if errors:
        return CoordinateValidationResult(is_valid=False, errors=errors, coordinate_space=coordinate_space)

    xmin, ymin, xmax, ymax = parsed
    if xmax <= xmin:
        errors.append(f"Degenerate box width: xmax ({xmax}) <= xmin ({xmin}).")
    if ymax <= ymin:
        errors.append(f"Degenerate box height: ymax ({ymax}) <= ymin ({ymin}).")

    if coordinate_space == "normalized":
        for name, v in [("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)]:
            if v < 0.0 or v > 1.0:
                errors.append(f"Normalized coordinate '{name}' ({v}) outside [0.0, 1.0].")
    elif coordinate_space == "pixel":
        if xmin < 0.0 or ymin < 0.0:
            errors.append(f"Pixel coordinates cannot be negative (xmin={xmin}, ymin={ymin}).")
        if image_size is not None:
            w, h = image_size
            if w <= 0 or h <= 0:
                errors.append(f"Invalid image_size {image_size}.")
            else:
                if xmax > w:
                    errors.append(f"Pixel xmax ({xmax}) exceeds image width ({w}).")
                if ymax > h:
                    errors.append(f"Pixel ymax ({ymax}) exceeds image height ({h}).")
    else:
        errors.append(f"Unknown coordinate_space '{coordinate_space}'.")

    return CoordinateValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        coordinate_space=coordinate_space,
        validated_box=parsed if len(errors) == 0 else None,
    )


def normalized_to_pixel(coords: Sequence[float], width: int, height: int) -> List[float]:
    """Converts normalized [xmin, ymin, xmax, ymax] in [0, 1] to pixel coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    res = validate_coordinates(coords, coordinate_space="normalized")
    if not res.is_valid or res.validated_box is None:
        raise ValueError(f"Invalid normalized coordinates: {'; '.join(res.errors)}")
    xmin, ymin, xmax, ymax = res.validated_box
    return [xmin * width, ymin * height, xmax * width, ymax * height]


def pixel_to_normalized(coords: Sequence[float], width: int, height: int) -> List[float]:
    """Converts pixel [xmin, ymin, xmax, ymax] to normalized [0.0, 1.0] coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    res = validate_coordinates(coords, coordinate_space="pixel", image_size=(width, height))
    if not res.is_valid or res.validated_box is None:
        raise ValueError(f"Invalid pixel coordinates: {'; '.join(res.errors)}")
    xmin, ymin, xmax, ymax = res.validated_box
    return [xmin / width, ymin / height, xmax / width, ymax / height]


def ymin_xmin_ymax_xmax_to_xyxy(coords: Sequence[Any]) -> Optional[List[float]]:
    """
    Converts Gemini's [ymin, xmin, ymax, xmax] normalized box format
    into PASCAL VOC [xmin, ymin, xmax, ymax] normalized [0, 1] format.
    """
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    try:
        vals = [float(v) for v in coords]
    except (TypeError, ValueError):
        return None
    if any(isinstance(v, bool) for v in coords) or any(math.isnan(v) or math.isinf(v) for v in vals):
        return None

    ymin, xmin, ymax, xmax = vals
    if max(vals) > 1.0 and max(vals) <= 1000.0 and min(vals) >= 0.0:
        ymin, xmin, ymax, xmax = [v / 1000.0 for v in vals]

    xyxy = [xmin, ymin, xmax, ymax]
    check = validate_coordinates(xyxy, coordinate_space="normalized")
    return check.validated_box if check.is_valid else None


def coco_to_xyxy(coco_bbox: Sequence[float]) -> List[float]:
    """Converts COCO [x, y, width, height] to [xmin, ymin, xmax, ymax]."""
    if len(coco_bbox) != 4:
        raise ValueError("COCO bbox must have 4 elements [x, y, w, h].")
    x, y, w, h = [float(v) for v in coco_bbox]
    if w <= 0 or h <= 0:
        raise ValueError(f"COCO bbox must have positive width and height, got ({w}, {h}).")
    return [x, y, x + w, y + h]


def clamp_box(coords: Sequence[float], max_x: float = 1.0, max_y: float = 1.0) -> Optional[List[float]]:
    """Clamps box coordinates to [0, max_x] x [0, max_y]. Returns None if collapsed."""
    if len(coords) != 4:
        return None
    try:
        vals = [float(v) for v in coords]
    except (TypeError, ValueError):
        return None
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        return None
    xmin = max(0.0, min(max_x, vals[0]))
    ymin = max(0.0, min(max_y, vals[1]))
    xmax = max(0.0, min(max_x, vals[2]))
    ymax = max(0.0, min(max_y, vals[3]))
    if xmax <= xmin or ymax <= ymin:
        return None
    return [xmin, ymin, xmax, ymax]


# ── IoU, Laterality, & Localization Matching ──────────────────────────────────

def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Computes Intersection over Union (IoU) between two [xmin, ymin, xmax, ymax] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
        bx1, by1, bx2, by2 = [float(v) for v in box_b]
    except (TypeError, ValueError):
        return 0.0

    if any(math.isnan(v) or math.isinf(v) for v in (ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)):
        return 0.0
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return round(float(inter_area / union_area), 6)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Computes binary mask IoU across two identically shaped 2D arrays."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shapes must match: {mask_a.shape} vs {mask_b.shape}.")
    a_bool = mask_a > 0
    b_bool = mask_b > 0
    union = int(np.logical_or(a_bool, b_bool).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(a_bool, b_bool).sum())
    return round(float(inter / union), 6)


def infer_radiographic_side(box_norm: Sequence[float], domain: str = "chest") -> str:
    """
    Infers anatomical side from a normalized [xmin, ymin, xmax, ymax] box.
    Viewer's LEFT (x_center < 0.44) corresponds to patient's ANATOMICAL RIGHT.
    Viewer's RIGHT (x_center > 0.56) corresponds to patient's ANATOMICAL LEFT.
    """
    if domain.lower() != "chest":
        return "not_applicable"
    res = validate_coordinates(box_norm, coordinate_space="normalized")
    if not res.is_valid or res.validated_box is None:
        return "unknown"
    xmin, _, xmax, _ = res.validated_box
    x_center = (xmin + xmax) / 2.0
    width = xmax - xmin
    if xmin < 0.42 and xmax > 0.58 and width > 0.45:
        return "bilateral"
    if x_center < 0.44:
        return "right"
    if x_center > 0.56:
        return "left"
    return "midline"


def evaluate_laterality(
    pred_laterality: str,
    ref_laterality: Optional[str] = None,
    pred_box_norm: Optional[Sequence[float]] = None,
    domain: str = "chest",
) -> LateralityEvaluationResult:
    """Evaluates anatomical laterality consistency."""
    pred_norm = (pred_laterality or "unknown").strip().lower()
    ref_norm = ref_laterality.strip().lower() if ref_laterality else None
    spatial_side = infer_radiographic_side(pred_box_norm, domain=domain) if pred_box_norm else None

    if ref_norm and ref_norm not in {"none", "unknown", ""}:
        if pred_norm in {"none", "unknown", ""}:
            return LateralityEvaluationResult(
                status=LateralityEvaluationStatus.UNSPECIFIED,
                predicted_laterality=pred_norm,
                reference_laterality=ref_norm,
                spatial_side_detected=spatial_side,
                notes=f"Prediction did not specify laterality; reference is '{ref_norm}'.",
            )
        if pred_norm == ref_norm:
            return LateralityEvaluationResult(
                status=LateralityEvaluationStatus.CONCORDANT,
                predicted_laterality=pred_norm,
                reference_laterality=ref_norm,
                spatial_side_detected=spatial_side,
                notes=f"Predicted laterality '{pred_norm}' matches reference '{ref_norm}'.",
            )
        return LateralityEvaluationResult(
            status=LateralityEvaluationStatus.DISCORDANT,
            predicted_laterality=pred_norm,
            reference_laterality=ref_norm,
            spatial_side_detected=spatial_side,
            notes=f"Laterality mismatch: predicted '{pred_norm}' vs reference '{ref_norm}'.",
        )

    if domain.lower() == "chest" and spatial_side in {"left", "right"} and pred_norm in {"left", "right"}:
        if spatial_side == pred_norm:
            return LateralityEvaluationResult(
                status=LateralityEvaluationStatus.CONCORDANT,
                predicted_laterality=pred_norm,
                reference_laterality=ref_norm,
                spatial_side_detected=spatial_side,
                notes=f"Predicted laterality '{pred_norm}' aligns with radiographic image half.",
            )
        return LateralityEvaluationResult(
            status=LateralityEvaluationStatus.DISCORDANT,
            predicted_laterality=pred_norm,
            reference_laterality=ref_norm,
            spatial_side_detected=spatial_side,
            notes=f"Spatial side mismatch: text says '{pred_norm}', box lies in anatomical '{spatial_side}' half.",
        )

    if pred_norm in {"none", "unknown", "midline"}:
        return LateralityEvaluationResult(
            status=LateralityEvaluationStatus.NOT_APPLICABLE,
            predicted_laterality=pred_norm,
            reference_laterality=ref_norm,
            spatial_side_detected=spatial_side,
            notes="Laterality evaluation not applicable (midline or unspecified).",
        )

    return LateralityEvaluationResult(
        status=LateralityEvaluationStatus.UNSPECIFIED,
        predicted_laterality=pred_norm,
        reference_laterality=ref_norm,
        spatial_side_detected=spatial_side,
        notes="No reference laterality provided for direct comparison.",
    )


def _labels_match(label_a: str, label_b: str) -> bool:
    """Case-insensitive exact or token-overlap pathology label matching."""
    a = label_a.strip().lower()
    b = label_b.strip().lower()
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    tokens_a = {t for t in a.replace("/", " ").split() if len(t) > 2}
    tokens_b = {t for t in b.replace("/", " ").split() if len(t) > 2}
    return bool(tokens_a & tokens_b)


def determine_evidence_status(
    has_prediction: bool,
    has_reference: bool,
    matched_iou: Optional[float] = None,
    iou_threshold: float = 0.5,
    is_uncertain: bool = False,
) -> LocalizationEvidenceStatus:
    """Assigns structured Phase 8 LocalizationEvidenceStatus."""
    if not has_prediction:
        return LocalizationEvidenceStatus.NO_LOCALIZATION_AVAILABLE
    if is_uncertain:
        return LocalizationEvidenceStatus.UNCERTAIN
    if has_reference:
        if matched_iou is not None and matched_iou >= iou_threshold:
            return LocalizationEvidenceStatus.SUPPORTED_BY_REFERENCE
        return LocalizationEvidenceStatus.NOT_VERIFIED
    return LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE


def evaluate_localizations(
    predictions: Sequence[LocalizationBox],
    references: Sequence[LocalizationBox],
    iou_threshold: float = 0.5,
    require_label_match: bool = False,
    domain: str = "chest",
) -> LocalizationEvaluationResult:
    """
    Performs one-to-one greedy maximum-IoU localization matching between
    model-predicted boxes and ground-truth reference boxes.
    """
    n_pred = len(predictions)
    n_ref = len(references)

    if n_pred == 0 and n_ref == 0:
        return LocalizationEvaluationResult(
            iou_threshold=iou_threshold,
            require_label_match=require_label_match,
            total_predictions=0,
            total_references=0,
            matched_count=0,
            precision=1.0,
            recall=1.0,
            f1_score=1.0,
            mean_iou=0.0,
            max_iou=0.0,
            overall_evidence_status=LocalizationEvidenceStatus.NO_LOCALIZATION_AVAILABLE,
        )

    if n_pred == 0:
        return LocalizationEvaluationResult(
            iou_threshold=iou_threshold,
            require_label_match=require_label_match,
            total_predictions=0,
            total_references=n_ref,
            matched_count=0,
            unmatched_references=list(range(n_ref)),
            precision=0.0,
            recall=0.0,
            f1_score=0.0,
            mean_iou=0.0,
            max_iou=0.0,
            overall_evidence_status=LocalizationEvidenceStatus.NO_LOCALIZATION_AVAILABLE,
        )

    if n_ref == 0:
        statuses = [
            LocalizationEvidenceStatus.UNCERTAIN if p.evidence_status == LocalizationEvidenceStatus.UNCERTAIN
            else LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE
            for p in predictions
        ]
        overall = (
            LocalizationEvidenceStatus.UNCERTAIN
            if all(s == LocalizationEvidenceStatus.UNCERTAIN for s in statuses)
            else LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE
        )
        return LocalizationEvaluationResult(
            iou_threshold=iou_threshold,
            require_label_match=require_label_match,
            total_predictions=n_pred,
            total_references=0,
            matched_count=0,
            unmatched_predictions=list(range(n_pred)),
            precision=0.0,
            recall=0.0,
            f1_score=0.0,
            mean_iou=0.0,
            max_iou=0.0,
            per_prediction_status=statuses,
            overall_evidence_status=overall,
        )

    # Build candidate pairs
    candidates: List[Tuple[float, int, int, bool]] = []
    all_pair_max_iou = 0.0
    for pi, pred in enumerate(predictions):
        p_box = pred.to_xyxy()
        for ri, ref in enumerate(references):
            r_box = ref.to_xyxy()
            iou = compute_iou(p_box, r_box)
            all_pair_max_iou = max(all_pair_max_iou, iou)
            lbl_ok = _labels_match(pred.label, ref.label)
            if iou >= iou_threshold and (not require_label_match or lbl_ok):
                candidates.append((iou, pi, ri, lbl_ok))

    candidates.sort(key=lambda item: item[0], reverse=True)

    used_preds: set[int] = set()
    used_refs: set[int] = set()
    matches: List[LocalizationMatch] = []
    per_pred_status: List[LocalizationEvidenceStatus] = [
        LocalizationEvidenceStatus.NOT_VERIFIED for _ in range(n_pred)
    ]

    for iou, pi, ri, lbl_ok in candidates:
        if pi in used_preds or ri in used_refs:
            continue
        used_preds.add(pi)
        used_refs.add(ri)

        pred = predictions[pi]
        ref = references[ri]
        pred_norm_box = pred.to_xyxy() if pred.coordinate_space == "normalized" else None
        lat_eval = evaluate_laterality(
            pred_laterality=pred.laterality,
            ref_laterality=ref.laterality,
            pred_box_norm=pred_norm_box,
            domain=domain,
        )

        is_unc = pred.evidence_status == LocalizationEvidenceStatus.UNCERTAIN
        ev_status = determine_evidence_status(
            has_prediction=True,
            has_reference=True,
            matched_iou=iou,
            iou_threshold=iou_threshold,
            is_uncertain=is_unc,
        )
        per_pred_status[pi] = ev_status

        matches.append(
            LocalizationMatch(
                prediction_index=pi,
                reference_index=ri,
                pred_label=pred.label,
                ref_label=ref.label,
                iou=iou,
                label_match=lbl_ok,
                laterality_eval=lat_eval,
                evidence_status=ev_status,
            )
        )

    for pi, pred in enumerate(predictions):
        if pi not in used_preds and pred.evidence_status == LocalizationEvidenceStatus.UNCERTAIN:
            per_pred_status[pi] = LocalizationEvidenceStatus.UNCERTAIN

    unmatched_preds = [i for i in range(n_pred) if i not in used_preds]
    unmatched_refs = [i for i in range(n_ref) if i not in used_refs]
    matched_count = len(matches)

    precision = round(matched_count / n_pred, 4)
    recall = round(matched_count / n_ref, 4)
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    mean_iou = round(sum(m.iou for m in matches) / matched_count, 4) if matched_count > 0 else 0.0
    max_iou = round(all_pair_max_iou, 4)

    if any(s == LocalizationEvidenceStatus.SUPPORTED_BY_REFERENCE for s in per_pred_status):
        overall = LocalizationEvidenceStatus.SUPPORTED_BY_REFERENCE
    elif any(s == LocalizationEvidenceStatus.UNCERTAIN for s in per_pred_status):
        overall = LocalizationEvidenceStatus.UNCERTAIN
    else:
        overall = LocalizationEvidenceStatus.NOT_VERIFIED

    return LocalizationEvaluationResult(
        iou_threshold=iou_threshold,
        require_label_match=require_label_match,
        total_predictions=n_pred,
        total_references=n_ref,
        matched_count=matched_count,
        unmatched_predictions=unmatched_preds,
        unmatched_references=unmatched_refs,
        precision=precision,
        recall=recall,
        f1_score=f1,
        mean_iou=mean_iou,
        max_iou=max_iou,
        matches=matches,
        per_prediction_status=per_pred_status,
        overall_evidence_status=overall,
    )


# ── OpenCV + Matplotlib Evidence Visualization ────────────────────────────────

def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalizes 2D grayscale or 3D image into contiguous RGB uint8."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] >= 3:
        rgb = image[:, :, :3].astype(np.uint8).copy()
    else:
        raise ValueError(f"Unsupported image shape for visualization: {image.shape}")
    return rgb


def draw_dashed_rectangle(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 14,
    gap_length: int = 8,
) -> None:
    """Draws a dashed rectangle in-place on an OpenCV image to visually separate AI predictions."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    step = max(2, dash_length + gap_length)
    for (sx, sy), (ex, ey) in edges:
        dx = ex - sx
        dy = ey - sy
        dist = math.hypot(dx, dy)
        if dist < 1:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end_pos = min(pos + dash_length, dist)
            p_start = (int(round(sx + ux * pos)), int(round(sy + uy * pos)))
            p_end = (int(round(sx + ux * end_pos)), int(round(sy + uy * end_pos)))
            cv2.line(img, p_start, p_end, color, thickness, cv2.LINE_AA)
            pos += step


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (15, 23, 42),
    place_below: bool = False,
) -> None:
    """Draws a compact readable badge pill anchored at (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    box_w = tw + pad * 2
    box_h = th + pad * 2

    rx1 = x
    ry1 = y if place_below else y - box_h
    rx2 = rx1 + box_w
    ry2 = ry1 + box_h

    cv2.rectangle(img, (rx1, ry1), (rx2, ry2), bg_color, -1)
    cv2.putText(img, text, (rx1 + pad, ry2 - pad), font, scale, text_color, thickness, cv2.LINE_AA)


class EvidenceVisualizer:
    """Static visualizer class rendering OpenCV overlays and Matplotlib multi-panel figures."""

    @classmethod
    def draw_annotations_on_image(
        cls,
        image: np.ndarray,
        reference_boxes: Optional[Sequence[LocalizationBox]] = None,
        predicted_boxes: Optional[Sequence[LocalizationBox]] = None,
        segmentation_masks: Optional[Sequence[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Draws reference annotations (solid green) and predictions (dashed amber)
        onto a copy of the image. Strictly enforces origin type.
        """
        canvas = _to_rgb_uint8(image)
        h, w = canvas.shape[:2]

        if reference_boxes:
            for box in reference_boxes:
                if box.origin != AnnotationOrigin.GROUND_TRUTH_REFERENCE:
                    raise ValueError("Non-reference box passed to `reference_boxes`. Never display predictions as reference.")
                x1, y1, x2, y2 = [int(round(v)) for v in box.to_pixel_box(w, h)]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), REFERENCE_COLOR_RGB, 3, cv2.LINE_AA)
                _draw_label_pill(canvas, box.display_tag, x1, y1, REFERENCE_COLOR_RGB, text_color=(0, 0, 0))

        if predicted_boxes:
            for box in predicted_boxes:
                if box.origin == AnnotationOrigin.GROUND_TRUTH_REFERENCE:
                    raise ValueError("Reference box passed to `predicted_boxes`. Never display reference boxes as AI predictions.")
                x1, y1, x2, y2 = [int(round(v)) for v in box.to_pixel_box(w, h)]
                draw_dashed_rectangle(canvas, (x1, y1), (x2, y2), PREDICTION_COLOR_RGB, thickness=2)
                _draw_label_pill(canvas, box.display_tag, x1, y2 + 2, PREDICTION_COLOR_RGB, text_color=(0, 0, 0), place_below=True)

        return canvas

    @classmethod
    def build_evidence_map(
        cls,
        image_shape: Tuple[int, int],
        regions: Sequence[EvidenceRegion],
    ) -> np.ndarray:
        """Builds a continuous spatial evidence map from regions."""
        h, w = image_shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        if not regions:
            return np.zeros((h, w), dtype=np.uint8)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for reg in regions:
            res = validate_coordinates(reg.box_norm, coordinate_space="normalized")
            if not res.is_valid or res.validated_box is None:
                continue
            xmin, ymin, xmax, ymax = res.validated_box
            cx = ((xmin + xmax) / 2.0) * w
            cy = ((ymin + ymax) / 2.0) * h
            rx = max(12.0, ((xmax - xmin) / 2.0) * w)
            ry = max(12.0, ((ymax - ymin) / 2.0) * h)
            gaussian = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
            heatmap = np.maximum(heatmap, gaussian * float(reg.intensity))

        if heatmap.max() > 0:
            heatmap = np.clip(heatmap / max(1.0, float(heatmap.max())), 0.0, 1.0)
        return (heatmap * 255.0).astype(np.uint8)

    @classmethod
    def overlay_evidence_map(
        cls,
        image: np.ndarray,
        evidence_map: np.ndarray,
        alpha: float = 0.38,
    ) -> np.ndarray:
        """Overlays a spatial evidence map onto an X-ray image."""
        rgb = _to_rgb_uint8(image)
        h, w = rgb.shape[:2]
        if evidence_map.shape[:2] != (h, w):
            evidence_map = cv2.resize(evidence_map, (w, h), interpolation=cv2.INTER_LINEAR)
        color_map = cv2.applyColorMap(evidence_map, cv2.COLORMAP_TURBO)
        blended = cv2.addWeighted(color_map, alpha, rgb, 1.0 - alpha, 0)
        return blended

    @classmethod
    def create_comparison_figure(
        cls,
        original_image: np.ndarray,
        processed_image: np.ndarray,
        reference_boxes: Optional[Sequence[LocalizationBox]] = None,
        predicted_boxes: Optional[Sequence[LocalizationBox]] = None,
        segmentation_masks: Optional[Sequence[np.ndarray]] = None,
        evidence_regions: Optional[Sequence[EvidenceRegion]] = None,
        evaluation_summary: Optional[LocalizationEvaluationResult] = None,
        title: str = "Visual Evidence & Anatomical Localization Panel",
    ) -> plt.Figure:
        """Creates a multi-panel Matplotlib figure strictly separating reference vs prediction."""
        orig_rgb = _to_rgb_uint8(original_image)
        proc_rgb = _to_rgb_uint8(processed_image)
        overlay_rgb = cls.draw_annotations_on_image(
            proc_rgb,
            reference_boxes=reference_boxes,
            predicted_boxes=predicted_boxes,
            segmentation_masks=segmentation_masks,
        )

        active_regions = list(evidence_regions or [])
        if not active_regions and predicted_boxes:
            active_regions = [
                EvidenceRegion(
                    box_norm=b.to_normalized_box(proc_rgb.shape[1], proc_rgb.shape[0]),
                    label=b.label,
                    intensity=0.75,
                )
                for b in predicted_boxes
            ]

        fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=120)
        fig.patch.set_facecolor("#0f172a")
        fig.suptitle(f"{title}\n[{VISUAL_DISTINCTION_DISCLAIMER}]", fontsize=10, color="#f8fafc")

        axes[0].imshow(orig_rgb)
        axes[0].set_title("1. Original X-Ray", color="#e2e8f0", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(proc_rgb)
        axes[1].set_title("2. Processed Canvas (1024x1024)", color="#e2e8f0", fontsize=9)
        axes[1].axis("off")

        axes[2].imshow(overlay_rgb)
        ref_n = len(reference_boxes or [])
        pred_n = len(predicted_boxes or [])
        axes[2].set_title(f"3. Localization Overlay\n[REF: {ref_n} (Solid Green) | AI PRED: {pred_n} (Dashed Amber)]", color="#e2e8f0", fontsize=9)
        axes[2].axis("off")

        hmap = cls.build_evidence_map(proc_rgb.shape[:2], active_regions)
        map_blend = cls.overlay_evidence_map(proc_rgb, hmap, alpha=0.4)
        axes[3].imshow(map_blend)
        axes[3].set_title("4. Evidence ROI Salience Map", color="#e2e8f0", fontsize=9)
        axes[3].axis("off")

        plt.tight_layout()
        return fig

    @classmethod
    def figure_to_png_bytes(cls, fig: plt.Figure) -> bytes:
        """Serializes a Matplotlib figure into PNG bytes and closes the figure."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
