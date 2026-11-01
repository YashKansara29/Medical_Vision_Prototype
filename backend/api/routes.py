"""
backend/api/routes.py
=====================
Phase 5 — Primary API Router.

Purpose:
    Aggregates all sub-routers (upload, analysis, reports, experiments)
    and implements core health check and case management endpoints:
    - GET  /health
    - POST /cases
    - GET  /cases
    - GET  /cases/{id}
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlmodel import Session

from backend.api.analysis import router as analysis_router
from backend.api.experiments import router as experiments_router
from backend.api.reports import router as reports_router
from backend.api.upload import router as upload_router
from backend.config import settings
from backend.database import crud
from backend.database.connection import get_session
from backend.database.models import CaseStatus, DomainType
from backend.schemas.case_schema import (
    CaseCreateRequest,
    CaseDetailResponse,
    CaseResponse,
    ClinicalHistoryResponse,
    ImageResponse,
)

logger = logging.getLogger(__name__)

api_router = APIRouter()


# ── Health Check ──────────────────────────────────────────────────────────────

@api_router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    tags=["System"],
    summary="Application Health Check",
    description="Returns application health, database connectivity status, and Gemini AI configuration status.",
)
async def health_check(session: Session = Depends(get_session)) -> dict:
    """
    Checks database connection and system status.
    """
    db_status = "connected"
    try:
        session.exec(text("SELECT 1"))
    except Exception as e:
        logger.error(f"Health check database query failed: {e}")
        db_status = f"unhealthy: {e}"

    return {
        "status": "healthy" if db_status == "connected" else "degraded",
        "database": db_status,
        "environment": settings.app_env,
        "gemini_configured": settings.gemini_configured,
        "prompt_version": settings.prompt_version,
    }


# ── Case Management ───────────────────────────────────────────────────────────

@api_router.post(
    "/cases",
    response_model=CaseResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Cases"],
    summary="Create a new diagnostic research case",
    description="Initializes a new clinical study case record in the database with optional clinical history context.",
)
async def create_new_case(
    request: CaseCreateRequest,
    session: Session = Depends(get_session),
) -> CaseResponse:
    """
    Creates a new research case and optionally associates initial clinical history.
    """
    case = crud.create_case(
        session=session,
        domain=request.domain,
        status=CaseStatus.PENDING,
        case_id=request.case_id,
    )

    if request.clinical_history:
        crud.create_clinical_history(
            session=session,
            case_id=case.case_id,
            history_text=request.clinical_history.history_text,
            source_type=request.clinical_history.source_type,
        )

    logger.info(f"Created new case {case.case_id} for domain {case.domain.value}")
    return CaseResponse.model_validate(case)


@api_router.get(
    "/cases",
    response_model=list[CaseResponse],
    status_code=status.HTTP_200_OK,
    tags=["Cases"],
    summary="List diagnostic research cases",
    description="Lists existing cases with optional filtering by anatomical domain or workflow status.",
)
async def list_all_cases(
    domain: Optional[DomainType] = Query(default=None, description="Filter by domain ('chest' or 'fracture')"),
    status: Optional[CaseStatus] = Query(default=None, description="Filter by status ('pending', 'processing', etc.)"),
    limit: int = Query(default=50, ge=1, le=200, description="Max cases to return"),
    offset: int = Query(default=0, ge=0, description="Offset for pagination"),
    session: Session = Depends(get_session),
) -> list[CaseResponse]:
    """
    Lists cases matching criteria.
    """
    cases = crud.list_cases(session, domain=domain, status=status, limit=limit, offset=offset)
    return [CaseResponse.model_validate(c) for c in cases]


@api_router.get(
    "/cases/{case_id}",
    response_model=CaseDetailResponse,
    status_code=status.HTTP_200_OK,
    tags=["Cases"],
    summary="Get case details",
    description="Retrieves a complete research case including attached images and clinical history.",
)
async def get_case_by_id(
    case_id: str,
    session: Session = Depends(get_session),
) -> CaseDetailResponse:
    """
    Retrieves full details for a single case.
    """
    case = crud.get_case(session, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID '{case_id}' not found.",
        )

    images = crud.list_images_by_case(session, case_id)
    history = crud.get_clinical_history_by_case(session, case_id)

    image_responses = [
        ImageResponse(
            image_id=img.image_id,
            case_id=img.case_id,
            file_path=img.file_path,
            image_format=img.image_format,
            width=img.width,
            height=img.height,
            metadata=img.metadata_dict,
        )
        for img in images
    ]

    history_response = None
    if history:
        history_response = ClinicalHistoryResponse.model_validate(history)

    return CaseDetailResponse(
        case_id=case.case_id,
        domain=case.domain,
        created_at=case.created_at,
        status=case.status,
        images=image_responses,
        clinical_history=history_response,
    )


# ── Include Sub-Routers ───────────────────────────────────────────────────────

api_router.include_router(upload_router)
api_router.include_router(analysis_router)
api_router.include_router(reports_router)
api_router.include_router(experiments_router)
