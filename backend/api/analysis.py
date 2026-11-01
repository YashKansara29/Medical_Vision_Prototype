"""
backend/api/analysis.py
=======================
Phase 5 — Analysis and Verification Endpoints.

Purpose:
    Exposes `POST /analyze` and `POST /verify`.
    Validates case existence and image availability.
    Per Phase 5 specifications, endpoints that depend on AI or downstream
    workflow modules return a clear, structured 'not_implemented' status
    without fabricating artificial diagnostic results.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session

from backend.database import crud
from backend.database.connection import get_session
from backend.schemas.analysis_schema import (
    AnalyzeRequest,
    AnalyzeResponse,
    VerifyRequest,
    VerifyResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Analysis & Verification"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Trigger multimodal image analysis",
    description="Validates case and imagery readiness. In Phase 5, returns a structured not-yet-implemented status to prevent fabricating AI diagnostic claims before Phase 6/7 integration.",
)
async def analyze_case(
    request: AnalyzeRequest,
    session: Session = Depends(get_session),
) -> AnalyzeResponse:
    """
    Validates case existence and image readiness, then returns structured readiness info.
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

    logger.info(f"Analysis triggered for case {request.case_id} under condition {request.experiment_condition}")

    return AnalyzeResponse(
        case_id=request.case_id,
        status="not_implemented",
        model_version=request.model_version,
        prompt_version=request.prompt_version,
        experiment_condition=request.experiment_condition,
        message="Multimodal AI analysis workflow is scheduled for Phase 6 (Gemini Integration) and Phase 7 (Core Workflow). No synthetic or fabricated AI diagnoses are generated in Phase 5.",
    )


@router.post(
    "/verify",
    response_model=VerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify a clinical claim against visual evidence",
    description="Validates claim verification requests. Returns structured not-yet-implemented status for Phase 5.",
)
async def verify_claim(
    request: VerifyRequest,
    session: Session = Depends(get_session),
) -> VerifyResponse:
    """
    Validates claim verification parameters.
    """
    logger.info(f"Verification requested for claim '{request.claim}' (analysis_id={request.analysis_id})")

    return VerifyResponse(
        analysis_id=request.analysis_id,
        claim=request.claim,
        status="not_implemented",
        message="Claim-level visual verification workflow is scheduled for Phase 8 (Evidence and Localization Verification).",
    )
