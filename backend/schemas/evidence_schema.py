"""
backend/schemas/evidence_schema.py
==================================
Phase 8 & Phase 11 — Evidence Localization, Detector Assessment, and Dashboard Schemas.

Purpose:
    Pydantic schemas for Phase 8 visual evidence evaluation, detector assessment,
    multi-panel visualizer output, and Phase 11 dashboard statistics.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Handle UTC timestamps and date formatting
from datetime import datetime
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import core analysis, localization, and verification logic
from backend.core.evidence_localization import (
    EVIDENCE_STATUS_DISCLAIMER,
    VISUAL_DISTINCTION_DISCLAIMER,
)


class EvidenceBoxInput(BaseModel):
    """Input representation of an individual bounding box annotation."""
    label: str = Field(..., description="Anatomical or finding label")
    anatomy: Optional[str] = Field(default=None, description="Anatomical region")
    laterality: Optional[str] = Field(default="unspecified", description="Laterality: left, right, bilateral, midline, unspecified")
    coordinates: List[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] bounding coordinates")
    is_normalized: bool = Field(default=True, description="True if coordinates are in [0, 1] range; False if pixel coordinates")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Detection or model confidence score")
    is_approximate: bool = Field(default=False, description="True for coarse VLM heuristic boxes; False for tight detector boxes")


class EvidenceEvaluateRequest(BaseModel):
    """Request payload to quantitatively evaluate localization predictions against reference annotations."""
    case_id: Optional[str] = Field(default=None, description="Optional case ID to evaluate against persisted findings")
    analysis_id: Optional[str] = Field(default=None, description="Optional analysis ID")
    predicted_boxes: List[EvidenceBoxInput] = Field(default_factory=list, description="AI-predicted bounding boxes")
    reference_boxes: List[EvidenceBoxInput] = Field(default_factory=list, description="Ground-truth reference bounding boxes")
    iou_threshold: float = Field(default=0.4, ge=0.0, le=1.0, description="IoU threshold for true positive match (default: 0.40)")
    image_width: Optional[int] = Field(default=None, ge=1, description="Image width for pixel conversion")
    image_height: Optional[int] = Field(default=None, ge=1, description="Image height for pixel conversion")


class LocalizationMatchResult(BaseModel):
    """Details of a matched reference-prediction box pair."""
    prediction_label: str
    reference_label: str
    anatomy: str
    predicted_coords: List[float]
    reference_coords: List[float]
    iou: float
    laterality_status: str
    evidence_status: str
    confidence: Optional[float] = None


class EvidenceEvaluateResponse(BaseModel):
    """Quantitative localization evaluation metrics and matching breakdown."""
    iou_threshold: float
    total_predicted: int
    total_reference: int
    matched_count: int
    precision: float
    recall: float
    f1_score: float
    mean_iou: float
    matches: List[LocalizationMatchResult] = Field(default_factory=list)
    unmatched_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    unmatched_references: List[Dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = Field(default=EVIDENCE_STATUS_DISCLAIMER)


class EvidenceVisualizeRequest(BaseModel):
    """Request payload to generate multi-panel evidence visualization."""
    case_id: str = Field(..., description="Target Case ID")
    analysis_id: Optional[str] = Field(default=None, description="Optional analysis ID; defaults to latest analysis")
    include_heatmap: bool = Field(default=True, description="Whether to include panel 4 evidence salience overlay")
    iou_threshold: float = Field(default=0.4, ge=0.0, le=1.0, description="Matching threshold")
    return_base64: bool = Field(default=True, description="Return base64 string or binary stream")


class EvidenceVisualizeResponse(BaseModel):
    """Multi-panel evidence visualization package."""
    case_id: str
    image_id: str
    image_width: int
    image_height: int
    panel_base64: str = Field(..., description="Base64 encoded PNG of the multi-panel visualization")
    predicted_count: int
    reference_count: int
    findings: List[Dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = Field(default=VISUAL_DISTINCTION_DISCLAIMER)


class RecentActivityItem(BaseModel):
    """Summary of a recent case or analysis run for the dashboard."""
    case_id: str
    domain: str
    status: str
    created_at: str
    has_image: bool = False
    has_analysis: bool = False
    condition: Optional[str] = None
    consistency_score: Optional[float] = None
    findings_count: int = 0


class DashboardSummaryResponse(BaseModel):
    """Live database statistics and recent research activity for the Streamlit dashboard."""
    total_cases: int
    chest_cases: int
    fracture_cases: int
    total_analyses: int
    experiment_count: int
    condition_counts: Dict[str, int] = Field(default_factory=dict)
    recent_activity: List[RecentActivityItem] = Field(default_factory=list)
    disclaimer: str = "Research prototype — not validated for clinical diagnosis. All outputs require professional review."
