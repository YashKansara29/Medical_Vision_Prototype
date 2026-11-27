"""
backend/core/detector_assessment.py
===================================
Phase 8 — Optional Specialized Detector (YOLO) Readiness Assessment & Decoupled Interface.

Purpose:
    Evaluates whether specialized object detectors should be trained or integrated for:
      - Chest Detector Branch (`models/chest_detector/`) — VinDr-CXR
      - Fracture Detector Branch (`models/fracture_detector/`) — FracAtlas

Scientific & Engineering Constraints (Phase 8):
    1. DO NOT train detectors automatically.
    2. First assess:
       - Dataset annotations
       - Available training data on disk
       - Compute requirements
       - Expected research benefit
    3. Keep any specialized detector strictly SEPARATE from Gemini and the shared
       5-stage workflow (`WorkflowService`). Never inject fabricated detector boxes.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Define enumeration types
from enum import Enum
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.evidence_localization import LocalizationBox

logger = logging.getLogger(__name__)


class DetectorReadinessStatus(str, Enum):
    """Measured readiness status of an optional specialized detector branch."""
    NOT_READY_NO_RAW_DATA = "not_ready_no_raw_data"
    READY_FOR_MANUAL_TRAINING = "ready_for_manual_training"
    WEIGHTS_AVAILABLE = "weights_available"


class DetectorBranchAssessment(BaseModel):
    """Structured feasibility & readiness evaluation for a single detector branch."""
    branch_name: str
    domain: str
    dataset_name: str
    model_directory: str
    raw_dataset_path: str
    raw_images_found: int
    annotation_files_found: int
    weights_found: List[str] = Field(default_factory=list)
    readiness_status: DetectorReadinessStatus
    dataset_annotations_summary: str
    available_training_data_summary: str
    compute_requirements: str
    expected_research_benefit: str
    recommendation: str
    auto_training_enabled: bool = False


class DetectorArchitectureAssessment(BaseModel):
    """Combined Phase 8 evaluation across both detector branches."""
    evaluated_at_runtime: bool = True
    isolated_from_gemini_workflow: bool = True
    auto_training_permitted: bool = False
    branches: List[DetectorBranchAssessment]
    architectural_decision: str


def _project_root() -> Path:
    """Project root."""
    return Path(__file__).resolve().parent.parent.parent


def _resolve_path(p: Path) -> Path:
    """Resolve path."""
    if p.is_absolute():
        return p
    return (_project_root() / p).resolve()


def _count_files(dir_path: Path, extensions: tuple[str, ...]) -> int:
    """Count files."""
    if not dir_path.is_dir():
        return 0
    count = 0
    for ext in extensions:
        count += len(list(dir_path.glob(f"**/*{ext}")))
    return count


def _find_weights(model_dir: Path) -> List[str]:
    """Find weights."""
    if not model_dir.is_dir():
        return []
    weights: List[str] = []
    for ext in (".pt", ".pth", ".onnx", ".engine"):
        for f in model_dir.glob(f"*{ext}"):
            if f.is_file():
                weights.append(f.name)
    return sorted(weights)


def assess_chest_detector() -> DetectorBranchAssessment:
    """Assess Chest Detector Branch (VinDr-CXR)."""
    raw_dir = _resolve_path(settings.vindr_cxr_path)
    model_dir = _resolve_path(Path("models/chest_detector"))
    n_images = _count_files(raw_dir, (".dicom", ".dcm", ".png", ".jpg"))
    n_annot = _count_files(raw_dir, (".csv", ".json"))
    weights = _find_weights(model_dir)

    if weights:
        status = DetectorReadinessStatus.WEIGHTS_AVAILABLE
    elif n_images > 0 and n_annot > 0:
        status = DetectorReadinessStatus.READY_FOR_MANUAL_TRAINING
    else:
        status = DetectorReadinessStatus.NOT_READY_NO_RAW_DATA

    return DetectorBranchAssessment(
        branch_name="Chest Detector (YOLO)",
        domain="chest",
        dataset_name="VinDr-CXR",
        model_directory=str(model_dir),
        raw_dataset_path=str(raw_dir),
        raw_images_found=n_images,
        annotation_files_found=n_annot,
        weights_found=weights,
        readiness_status=status,
        dataset_annotations_summary=(
            "VinDr-CXR provides radiologist bounding boxes across 28 localized thoracic pathologies and findings. "
            "Annotations are documented in annotations_train.csv."
        ),
        available_training_data_summary=(
            f"Found {n_images} raw images on disk under {raw_dir}."
            if n_images > 0
            else "Raw VinDr-CXR DICOM archive is not populated on disk."
        ),
        compute_requirements="Recommended: NVIDIA GPU >= 12-16 GB VRAM for 1024x1024 YOLOv8/v9 training.",
        expected_research_benefit="Enables objective IoU comparison against general VLM heuristic localization.",
        recommendation="Keep decoupled from Gemini. Do NOT train automatically.",
        auto_training_enabled=False,
    )


def assess_fracture_detector() -> DetectorBranchAssessment:
    """Assess Fracture Detector Branch (FracAtlas)."""
    raw_dir = _resolve_path(settings.fracatlas_path)
    model_dir = _resolve_path(Path("models/fracture_detector"))
    n_images = _count_files(raw_dir, (".png", ".jpg", ".jpeg"))
    n_annot = _count_files(raw_dir, (".json", ".csv"))
    weights = _find_weights(model_dir)

    if weights:
        status = DetectorReadinessStatus.WEIGHTS_AVAILABLE
    elif n_images > 0 and n_annot > 0:
        status = DetectorReadinessStatus.READY_FOR_MANUAL_TRAINING
    else:
        status = DetectorReadinessStatus.NOT_READY_NO_RAW_DATA

    return DetectorBranchAssessment(
        branch_name="Fracture Detector (YOLO)",
        domain="fracture",
        dataset_name="FracAtlas",
        model_directory=str(model_dir),
        raw_dataset_path=str(raw_dir),
        raw_images_found=n_images,
        annotation_files_found=n_annot,
        weights_found=weights,
        readiness_status=status,
        dataset_annotations_summary="FracAtlas provides COCO JSON format bounding boxes and segmentation masks for bone fractures.",
        available_training_data_summary=f"Found {n_images} raw images on disk.",
        compute_requirements="Recommended: NVIDIA GPU >= 8-12 GB VRAM for 1024x1024 YOLO training.",
        expected_research_benefit="High benefit for hairline fractures where VLMs struggle with exact bounding boxes.",
        recommendation="Keep decoupled from Gemini. Do NOT train automatically.",
        auto_training_enabled=False,
    )


def evaluate_optional_detectors() -> DetectorArchitectureAssessment:
    """Runs live readiness evaluation across both optional YOLO detector branches."""
    chest = assess_chest_detector()
    fracture = assess_fracture_detector()

    any_weights = bool(chest.weights_found or fracture.weights_found)
    decision = (
        "Specialized detector weights detected and available via isolated adapter."
        if any_weights
        else (
            "No trained specialized detector weights are present and raw datasets are not yet downloaded. "
            "Per Phase 8 protocol, auto-training is disabled; Gemini VLM approximate localizations remain "
            "explicitly tagged as approximate until optional detectors are independently trained."
        )
    )
    return DetectorArchitectureAssessment(
        evaluated_at_runtime=True,
        isolated_from_gemini_workflow=True,
        auto_training_permitted=False,
        branches=[chest, fracture],
        architectural_decision=decision,
    )


class OptionalDetectorAdapter:
    """
    Isolated inference-only adapter for optional YOLO weights.
    Strictly separated from GeminiClient and WorkflowService.
    Never triggers training and never fabricates detections if weights are absent.
    """

    def __init__(self, domain: str, weights_path: Optional[Path] = None):
        """Initialize the instance."""
        self.domain = domain.lower().strip()
        if self.domain not in {"chest", "fracture"}:
            raise ValueError(f"Unsupported detector domain '{domain}'.")

        default_dir = _resolve_path(Path(f"models/{self.domain}_detector"))
        if weights_path is not None:
            self.weights_path: Optional[Path] = Path(weights_path)
        else:
            found = _find_weights(default_dir)
            self.weights_path = (default_dir / found[0]) if found else None

    @property
    def is_available(self) -> bool:
        """Is available."""
        return self.weights_path is not None and self.weights_path.is_file()

    def predict(self, image_path: Path | str, conf_threshold: float = 0.25) -> List[LocalizationBox]:
        """
        Runs object detection ONLY if verified weights exist.
        Raises RuntimeError if no weights are loaded.
        """
        if not self.is_available:
            raise RuntimeError(
                f"No trained detector weights available for domain '{self.domain}' under "
                f"models/{self.domain}_detector/. Detector remains optional and disabled."
            )
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Weights exist, but 'ultralytics' package is not installed in this environment."
            ) from exc

        model = YOLO(str(self.weights_path))
        results = model.predict(source=str(image_path), conf=conf_threshold, verbose=False)
        boxes: List[LocalizationBox] = []
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                continue
            h, w = res.orig_shape[:2]
            names = res.names or {}
            for box in res.boxes:
                xyxy = box.xyxy[0].tolist()
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = str(names.get(cls_id, f"class_{cls_id}"))
                from backend.core.evidence_localization import AnnotationOrigin, LocalizationEvidenceStatus, pixel_to_normalized

                norm = pixel_to_normalized(xyxy, width=w, height=h)
                boxes.append(
                    LocalizationBox(
                        xmin=norm[0],
                        ymin=norm[1],
                        xmax=norm[2],
                        ymax=norm[3],
                        label=label,
                        origin=AnnotationOrigin.MODEL_PREDICTION,
                        confidence=conf,
                        is_approximate=False,
                        coordinate_space="normalized",
                        source_name=f"YOLO-{self.domain}",
                        evidence_status=LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE,
                    )
                )
        return boxes
