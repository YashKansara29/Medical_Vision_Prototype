"""
backend/api/analysis.py
=======================
Phase 7 — Analysis, Verification, and 5-Stage Workflow Endpoints.

Purpose:
    Exposes:
      - POST /analyze       : Trigger analysis pass (supports execute=True for full run or execute=False for readiness check)
      - POST /verify        : Verify clinical claims against visual evidence
      - POST /workflow/run  : Execute the complete 5-stage medical vision pipeline
      - GET  /workflow/{id} : Retrieve full 5-stage pipeline outputs for a case
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any

# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, HTTPException, status
# Define SQLite ORM models and database queries
from sqlmodel import Session

# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import database models, CRUD helpers, and session setup
from backend.database.models import EvidenceStatus, LocalizationStatus
# Import Pydantic request and response schemas
from backend.schemas.analysis_schema import (
    AnalyzeRequest,
    AnalyzeResponse,
    LocalizationResponse,
    VerifyRequest,
    VerifyResponse,
    WorkflowRunRequest,
    WorkflowRunResponse,
)
# Import backend storage and workflow orchestration services
from backend.services.workflow_service import workflow_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Analysis & Verification"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Trigger multimodal image analysis",
    description="Validates case readiness. When execute=True, executes the 5-stage workflow and persists findings to the database. When execute=False, returns pipeline readiness status.",
)
async def analyze_case(
    request: AnalyzeRequest,
    session: Session = Depends(get_session),
) -> AnalyzeResponse:
    """
    Validates case existence and image readiness; executes 5-stage pipeline when execute=True.
    """
    case = crud.get_case(session, request.case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{request.case_id}' not found.",
        )

    images = crud.list_images_by_case(session, request.case_id)
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Case '{request.case_id}' has no associated images. Upload an image first via POST /upload.",
        )

    logger.info(f"Analysis triggered for case {request.case_id} (execute={request.execute})")

    # If execution is requested, run full 5-stage workflow
    if request.execute:
        try:
            wf_result = workflow_service.run_workflow(
                session=session,
                case_id=request.case_id,
                image_id=request.image_id,
                clinical_history=request.clinical_history,
                history_source=request.history_source,
                condition=request.experiment_condition,
            )

            # Retrieve persisted localizations
            persisted_locs = crud.list_localizations_by_analysis(session, wf_result.analysis_id)
            loc_responses = [
                LocalizationResponse(
                    localization_id=loc.localization_id,
                    analysis_id=loc.analysis_id,
                    anatomy=loc.anatomy,
                    laterality=loc.laterality,
                    coordinates=loc.coordinates_list,
                    source_type=loc.source_type,
                )
                for loc in persisted_locs
            ]

            return AnalyzeResponse(
                analysis_id=wf_result.analysis_id,
                case_id=request.case_id,
                status="completed",
                model_version=wf_result.stage1_observations.model_version,
                prompt_version=wf_result.stage1_observations.prompt_version,
                experiment_condition=request.experiment_condition,
                message=f"5-stage workflow successfully executed in {wf_result.execution_time_seconds:.2f}s.",
                localizations=loc_responses,
                report_id=wf_result.report_id,
                report_text=wf_result.stage5_report.report_text,
                consistency_score=wf_result.stage4_verifications.overall_consistency_score,
            )
        except Exception as e:
            logger.error(f"Analysis execution failed for case {request.case_id}: {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"5-stage workflow execution failed: {e}",
            )

    # Default Phase 5 readiness check
    return AnalyzeResponse(
        case_id=request.case_id,
        status="not_implemented",
        model_version=request.model_version,
        prompt_version=request.prompt_version,
        experiment_condition=request.experiment_condition,
        message="Multimodal AI analysis workflow is scheduled for Phase 6 (Gemini Integration) and Phase 7 (Core Workflow). No synthetic or fabricated AI diagnoses are generated in Phase 5.",
    )


@router.post(
    "/workflow/run",
    response_model=WorkflowRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute the full five-stage medical analysis workflow",
    description="Executes Stage 1 (Observation) -> Stage 2 (Localization) -> Stage 3 (Context) -> Stage 4 (Verification) -> Stage 5 (Report Generation) and persists all entities to SQLite.",
)
async def run_five_stage_workflow(
    request: WorkflowRunRequest,
    session: Session = Depends(get_session),
) -> WorkflowRunResponse:
    """
    Runs all 5 stages end-to-end for a given case.
    """
    case = crud.get_case(session, request.case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{request.case_id}' not found.",
        )

    images = crud.list_images_by_case(session, request.case_id)
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Case '{request.case_id}' has no images. Upload an X-ray image first.",
        )

    try:
        wf_result = workflow_service.run_workflow(
            session=session,
            case_id=request.case_id,
            image_id=request.image_id,
            clinical_history=request.clinical_history,
            history_source=request.history_source,
            condition=request.condition,
        )

        return WorkflowRunResponse(
            case_id=wf_result.case_id,
            analysis_id=wf_result.analysis_id,
            report_id=wf_result.report_id,
            domain=wf_result.domain,
            condition=wf_result.condition,
            status="completed",
            execution_time_seconds=wf_result.execution_time_seconds,
            timestamp=wf_result.timestamp.isoformat(),
            stage1_observations=wf_result.stage1_observations.model_dump(),
            stage2_localizations=wf_result.stage2_localizations.model_dump(),
            stage3_context=wf_result.stage3_context.model_dump(),
            stage4_verifications=wf_result.stage4_verifications.model_dump(),
            stage5_report=wf_result.stage5_report.model_dump(),
        )
    except Exception as e:
        logger.error(f"Workflow execution failed for case {request.case_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Workflow execution failed: {e}",
        )


@router.get(
    "/workflow/{case_id}",
    response_model=dict[str, Any],
    status_code=status.HTTP_200_OK,
    summary="Get 5-stage workflow results for a case",
    description="Retrieves the latest completed analysis, localizations, verifications, and clinical report for a case.",
)
async def get_case_workflow_results(
    case_id: str,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """
    Retrieves full 5-stage results for an existing case.
    """
    case = crud.get_case(session, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case '{case_id}' not found.",
        )

    analyses = crud.list_analyses_by_case(session, case_id)
    if not analyses:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No analysis runs found for case '{case_id}'. Run POST /workflow/run first.",
        )

    latest_analysis = analyses[0]
    localizations = crud.list_localizations_by_analysis(session, latest_analysis.analysis_id)
    verifications = crud.list_verifications_by_analysis(session, latest_analysis.analysis_id)
    report = crud.get_report_by_analysis(session, latest_analysis.analysis_id)

    raw_stages = {}
    try:
        raw_stages = json.loads(latest_analysis.raw_response)
    except Exception:
        pass

    return {
        "case_id": case_id,
        "domain": case.domain.value,
        "case_status": case.status.value,
        "analysis_id": latest_analysis.analysis_id,
        "model_version": latest_analysis.model_version,
        "prompt_version": latest_analysis.prompt_version,
        "condition": latest_analysis.experiment_condition,
        "created_at": latest_analysis.created_at.isoformat(),
        "localizations_count": len(localizations),
        "localizations": [
            {
                "anatomy": loc.anatomy,
                "laterality": loc.laterality.value,
                "coordinates": loc.coordinates_list,
                "source_type": loc.source_type.value,
            }
            for loc in localizations
        ],
        "verifications_count": len(verifications),
        "verifications": [
            {
                "claim": v.claim,
                "evidence_status": v.evidence_status.value,
                "localization_status": v.localization_status.value,
                "verification_method": v.verification_method,
            }
            for v in verifications
        ],
        "report_id": report.report_id if report else None,
        "report_text": report.report_text if report else "",
        "uncertainty_notes": report.uncertainty_notes if report else "",
        "stages_detail": raw_stages,
    }


@router.post(
    "/verify",
    response_model=VerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify a clinical claim against visual evidence",
    description="Validates claim verification requests against stored analysis evidence.",
)
async def verify_claim(
    request: VerifyRequest,
    session: Session = Depends(get_session),
) -> VerifyResponse:
    """
    Validates claim verification parameters against existing analysis.
    """
    logger.info(f"Verification requested for claim '{request.claim}' (analysis_id={request.analysis_id})")

    analysis = crud.get_analysis(session, request.analysis_id)
    if analysis:
        # Check existing verifications for this analysis
        verifs = crud.list_verifications_by_analysis(session, request.analysis_id)
        matching = next((v for v in verifs if v.claim.lower() in request.claim.lower() or request.claim.lower() in v.claim.lower()), None)
        if matching:
            return VerifyResponse(
                verification_id=matching.verification_id,
                analysis_id=request.analysis_id,
                claim=request.claim,
                status="completed",
                evidence_status=matching.evidence_status,
                localization_status=matching.localization_status,
                message=f"Verified via {matching.verification_method}.",
            )

    return VerifyResponse(
        analysis_id=request.analysis_id,
        claim=request.claim,
        status="not_implemented",
        message="Claim-level visual verification workflow is scheduled for Phase 8 (Evidence and Localization Verification).",
    )
