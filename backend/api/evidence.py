"""
backend/api/evidence.py
=======================
Phase 8 — Visual Evidence Evaluation, Anatomical Localization & Specialized Detector Endpoints.

Endpoints:
    - GET  /evidence/detector-assessment : Live readiness evaluation of optional YOLO detectors
    - POST /evidence/evaluate            : Quantitative IoU matching and evidence status calculation
    - POST /evidence/visualize           : Multi-panel OpenCV/Matplotlib evidence visualization
    - GET  /evidence/render/{case_id}    : Direct PNG render stream of evidence panels
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Encode and decode base64 binary payloads
import base64
# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
# Define SQLite ORM models and database queries
from sqlmodel import Session

# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.detector_assessment import (
    DetectorArchitectureAssessment,
    evaluate_optional_detectors,
)
# Import core analysis, localization, and verification logic
from backend.core.evidence_localization import (
    EVIDENCE_STATUS_DISCLAIMER,
    VISUAL_DISTINCTION_DISCLAIMER,
    AnnotationOrigin,
    EvidenceVisualizer,
    LateralityEvaluationStatus,
    LocalizationBox,
    LocalizationEvaluationResult,
    LocalizationEvidenceStatus,
    determine_evidence_status,
    evaluate_laterality,
    evaluate_localizations,
)
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor
# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import database models, CRUD helpers, and session setup
from backend.database.models import LocalizationSourceType
# Import Pydantic request and response schemas
from backend.schemas.evidence_schema import (
    EvidenceBoxInput,
    EvidenceEvaluateRequest,
    EvidenceEvaluateResponse,
    EvidenceVisualizeRequest,
    EvidenceVisualizeResponse,
    LocalizationMatchResult,
)
# Import backend storage and workflow orchestration services
from backend.services.workflow_service import workflow_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evidence", tags=["Visual Evidence & Localization"])
processor = ImageProcessor()
visualizer = EvidenceVisualizer()


# ── 1. Optional Detector Assessment ───────────────────────────────────────────

@router.get(
    "/detector-assessment",
    response_model=DetectorArchitectureAssessment,
    status_code=status.HTTP_200_OK,
    summary="Assess optional specialized detector (YOLO) branches",
    description=(
        "Evaluates Chest (VinDr-CXR) and Fracture (FracAtlas) detector readiness on disk. "
        "Strictly verifies dataset annotations, compute feasibility, and isolation from Gemini workflow. "
        "Auto-training is strictly disabled."
    ),
)
async def get_detector_assessment() -> DetectorArchitectureAssessment:
    """
    Performs runtime assessment of optional YOLO detector branches.
    Enforces that detectors are decoupled and never trained automatically.
    """
    return evaluate_optional_detectors()


# ── 2. Localization Evaluation & Matching ─────────────────────────────────────

@router.post(
    "/evaluate",
    response_model=EvidenceEvaluateResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate localization predictions against ground truth references",
    description=(
        "Calculates Intersection over Union (IoU), performs greedy bipartite matching, "
        "evaluates laterality concordance, and assigns structured technical evidence statuses. "
        "Statuses reflect spatial corroboration and do not imply clinical certainty."
    ),
)
async def evaluate_evidence_localization(
    request: EvidenceEvaluateRequest,
    session: Session = Depends(get_session),
) -> EvidenceEvaluateResponse:
    """
    Evaluates prediction boxes against reference boxes using IoU and anatomical matching.
    Supports either explicit box inputs or pulling persisted boxes from a case/analysis.
    """
    pred_boxes: List[LocalizationBox] = []
    ref_boxes: List[LocalizationBox] = []

    # 1. Collect predictions from request or database
    if request.predicted_boxes:
        for idx, b in enumerate(request.predicted_boxes):
            coords = [float(c) for c in b.coordinates]
            pred_boxes.append(
                LocalizationBox(
                    xmin=coords[0],
                    ymin=coords[1],
                    xmax=coords[2],
                    ymax=coords[3],
                    label=b.label,
                    origin=AnnotationOrigin.MODEL_PREDICTION,
                    coordinate_space="normalized" if b.is_normalized else "pixel",
                    anatomical_region=b.anatomy or b.label,
                    laterality=b.laterality or "none",
                    confidence=b.confidence,
                    is_approximate=b.is_approximate,
                    source_name=f"pred_{idx}",
                )
            )
    elif request.analysis_id or request.case_id:
        analysis_id = request.analysis_id
        if not analysis_id and request.case_id:
            analyses = crud.list_analyses_by_case(session, request.case_id)
            if analyses:
                analysis_id = analyses[0].analysis_id

        if analysis_id:
            db_locs = crud.list_localizations_by_analysis(session, analysis_id)
            for idx, loc in enumerate(db_locs):
                coords = loc.coordinates_list
                if len(coords) == 4:
                    is_ref = (loc.source_type == LocalizationSourceType.GROUND_TRUTH_REFERENCE)
                    origin = (
                        AnnotationOrigin.GROUND_TRUTH_REFERENCE
                        if is_ref
                        else AnnotationOrigin.MODEL_PREDICTION
                    )
                    c_floats = [float(c) for c in coords]
                    box = LocalizationBox(
                        xmin=c_floats[0],
                        ymin=c_floats[1],
                        xmax=c_floats[2],
                        ymax=c_floats[3],
                        label=loc.anatomy,
                        origin=origin,
                        coordinate_space="normalized",
                        anatomical_region=loc.anatomy,
                        laterality=loc.laterality.value,
                        is_approximate=(not is_ref),
                        source_name=loc.localization_id,
                    )
                    if is_ref:
                        ref_boxes.append(box)
                    else:
                        pred_boxes.append(box)

    # 2. Collect references from request
    if request.reference_boxes:
        for idx, b in enumerate(request.reference_boxes):
            coords = [float(c) for c in b.coordinates]
            ref_boxes.append(
                LocalizationBox(
                    xmin=coords[0],
                    ymin=coords[1],
                    xmax=coords[2],
                    ymax=coords[3],
                    label=b.label,
                    origin=AnnotationOrigin.GROUND_TRUTH_REFERENCE,
                    coordinate_space="normalized" if b.is_normalized else "pixel",
                    anatomical_region=b.anatomy or b.label,
                    laterality=b.laterality or "none",
                    confidence=b.confidence,
                    is_approximate=False,
                    source_name=f"ref_{idx}",
                )
            )

    # 3. Run evaluation engine
    eval_result: LocalizationEvaluationResult = evaluate_localizations(
        predictions=pred_boxes,
        references=ref_boxes,
        iou_threshold=request.iou_threshold,
    )

    matches_out: List[LocalizationMatchResult] = []
    for m in eval_result.matches:
        pred_box = pred_boxes[m.prediction_index]
        ref_box = ref_boxes[m.reference_index]
        matches_out.append(
            LocalizationMatchResult(
                prediction_label=m.pred_label,
                reference_label=m.ref_label,
                anatomy=pred_box.anatomical_region or m.pred_label,
                predicted_coords=pred_box.to_xyxy(),
                reference_coords=ref_box.to_xyxy(),
                iou=m.iou,
                laterality_status=m.laterality_eval.status.value,
                evidence_status=m.evidence_status.value,
                confidence=pred_box.confidence,
            )
        )

    unmatched_preds = [
        {
            "label": pred_boxes[i].label,
            "anatomy": pred_boxes[i].anatomical_region,
            "coordinates": pred_boxes[i].to_xyxy(),
            "evidence_status": determine_evidence_status(has_prediction=True, has_reference=False).value,
        }
        for i in eval_result.unmatched_predictions
        if i < len(pred_boxes)
    ]

    unmatched_refs = [
        {
            "label": ref_boxes[i].label,
            "anatomy": ref_boxes[i].anatomical_region,
            "coordinates": ref_boxes[i].to_xyxy(),
        }
        for i in eval_result.unmatched_references
        if i < len(ref_boxes)
    ]

    return EvidenceEvaluateResponse(
        iou_threshold=request.iou_threshold,
        total_predicted=eval_result.total_predictions,
        total_reference=eval_result.total_references,
        matched_count=eval_result.matched_count,
        precision=eval_result.precision,
        recall=eval_result.recall,
        f1_score=eval_result.f1_score,
        mean_iou=eval_result.mean_iou,
        matches=matches_out,
        unmatched_predictions=unmatched_preds,
        unmatched_references=unmatched_refs,
        disclaimer=EVIDENCE_STATUS_DISCLAIMER,
    )


# ── 3. Multi-Panel Visual Evidence Visualization ─────────────────────────────

def _load_case_and_boxes(
    session: Session,
    case_id: str,
    analysis_id: Optional[str] = None,
) -> tuple[Any, Any, List[LocalizationBox], List[LocalizationBox], str]:
    """Helper to load image and boxes for a case."""
    case = crud.get_case(session, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found.",
        )

    images = crud.list_images_by_case(session, case_id)
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Case '{case_id}' has no associated images.",
        )

    img_record = images[0]
    resolved_path = workflow_service.resolve_image_path(img_record.file_path)

    # Load raw image
    if processor.is_dicom(resolved_path):
        raw_image, _ = processor.load_dicom(resolved_path)
    else:
        raw_image = processor.load_standard_image(resolved_path)

    # Process standard 1024x1024 letterbox
    processed_image, _ = processor.resize_preserving_aspect(raw_image, (1024, 1024))

    # Identify analysis
    selected_analysis_id = analysis_id
    if not selected_analysis_id:
        analyses = crud.list_analyses_by_case(session, case_id)
        if analyses:
            selected_analysis_id = analyses[0].analysis_id

    predictions: List[LocalizationBox] = []
    references: List[LocalizationBox] = []

    if selected_analysis_id:
        db_locs = crud.list_localizations_by_analysis(session, selected_analysis_id)
        for loc in db_locs:
            coords = loc.coordinates_list
            if len(coords) == 4:
                is_ref = (loc.source_type == LocalizationSourceType.GROUND_TRUTH_REFERENCE)
                origin = (
                    AnnotationOrigin.GROUND_TRUTH_REFERENCE
                    if is_ref
                    else AnnotationOrigin.MODEL_PREDICTION
                )
                c_floats = [float(c) for c in coords]
                box = LocalizationBox(
                    xmin=c_floats[0],
                    ymin=c_floats[1],
                    xmax=c_floats[2],
                    ymax=c_floats[3],
                    label=loc.anatomy,
                    origin=origin,
                    coordinate_space="normalized",
                    anatomical_region=loc.anatomy,
                    laterality=loc.laterality.value,
                    is_approximate=(not is_ref),
                    source_name=loc.localization_id,
                )
                if is_ref:
                    references.append(box)
                else:
                    predictions.append(box)

    return raw_image, processed_image, predictions, references, img_record.image_id


@router.post(
    "/visualize",
    response_model=EvidenceVisualizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate multi-panel visual evidence representation",
    description=(
        "Renders a standardized multi-panel comparison figure: "
        "Panel 1 (Original X-Ray), Panel 2 (Processed 1024x1024), "
        "Panel 3 (Reference annotations vs AI predictions with strict visual distinction), "
        "Panel 4 (Evidence ROI salience map). Returns base64 PNG."
    ),
)
async def visualize_evidence(
    request: EvidenceVisualizeRequest,
    session: Session = Depends(get_session),
) -> EvidenceVisualizeResponse:
    """
    Generates multi-panel evidence visualization with strict visual distinction.
    """
    raw_img, proc_img, predictions, references, img_id = _load_case_and_boxes(
        session=session,
        case_id=request.case_id,
        analysis_id=request.analysis_id,
    )

    fig = EvidenceVisualizer.create_comparison_figure(
        original_image=raw_img,
        processed_image=proc_img,
        reference_boxes=references,
        predicted_boxes=predictions,
    )

    png_bytes = EvidenceVisualizer.figure_to_png_bytes(fig)
    b64_str = base64.b64encode(png_bytes).decode("ascii")

    findings = [
        {
            "label": p.label,
            "origin": p.origin.value,
            "anatomy": p.anatomical_region,
            "laterality": p.laterality,
            "coordinates": p.to_xyxy(),
            "evidence_status": (
                LocalizationEvidenceStatus.SUPPORTED_BY_REFERENCE.value
                if any(ref.anatomical_region.lower() in p.anatomical_region.lower() for ref in references)
                else LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE.value
            ),
        }
        for p in predictions
    ]

    h, w = raw_img.shape[:2]
    return EvidenceVisualizeResponse(
        case_id=request.case_id,
        image_id=img_id,
        image_width=w,
        image_height=h,
        panel_base64=f"data:image/png;base64,{b64_str}",
        predicted_count=len(predictions),
        reference_count=len(references),
        findings=findings,
        disclaimer=VISUAL_DISTINCTION_DISCLAIMER,
    )


@router.get(
    "/render/{case_id}",
    status_code=status.HTTP_200_OK,
    summary="Direct PNG render stream for evidence visualization",
    description="Streams the raw multi-panel PNG image for immediate embedding or browser viewing.",
    responses={200: {"content": {"image/png": {}}}},
)
async def render_evidence_png(
    case_id: str,
    analysis_id: Optional[str] = Query(default=None),
    session: Session = Depends(get_session),
) -> Response:
    """
    Streams multi-panel PNG bytes directly to browser or Streamlit image component.
    """
    raw_img, proc_img, predictions, references, _ = _load_case_and_boxes(
        session=session,
        case_id=case_id,
        analysis_id=analysis_id,
    )

    fig = EvidenceVisualizer.create_comparison_figure(
        original_image=raw_img,
        processed_image=proc_img,
        reference_boxes=references,
        predicted_boxes=predictions,
    )

    png_bytes = EvidenceVisualizer.figure_to_png_bytes(fig)
    return Response(content=png_bytes, media_type="image/png")
