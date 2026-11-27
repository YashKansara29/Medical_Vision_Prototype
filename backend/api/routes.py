"""
backend/api/routes.py
=====================
Phase 5, 8 & 11 — Primary API Router.

Purpose:
    Aggregates all sub-routers (upload, analysis, reports, experiments, evidence)
    and implements core health check, case management, image serving, and dashboard endpoints:
    - GET  /health
    - GET  /dashboard/summary
    - POST /cases
    - GET  /cases
    - GET  /cases/{id}
    - GET  /cases/{id}/full
    - GET  /images/{id}/file
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, HTTPException, Query, status
# Build REST API routes, responses, and dependencies
from fastapi.responses import FileResponse
# Configure database engine and SQL operations
from sqlalchemy import text
# Define SQLite ORM models and database queries
from sqlmodel import Session, func, select

# Import FastAPI endpoint routers
from backend.api.analysis import router as analysis_router
# Import FastAPI endpoint routers
from backend.api.evidence import router as evidence_router
# Import FastAPI endpoint routers
from backend.api.experiments import router as experiments_router
# Import FastAPI endpoint routers
from backend.api.reports import router as reports_router
# Import FastAPI endpoint routers
from backend.api.upload import router as upload_router
# Import centralized application settings
from backend.config import settings
# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import database models, CRUD helpers, and session setup
from backend.database.models import (
    Analysis,
    Case,
    CaseStatus,
    DomainType,
    Experiment,
    Image,
    Report,
    Verification,
)
# Import Pydantic request and response schemas
from backend.schemas.case_schema import (
    CaseCreateRequest,
    CaseDetailResponse,
    CaseResponse,
    ClinicalHistoryResponse,
    ImageResponse,
)
# Import Pydantic request and response schemas
from backend.schemas.evidence_schema import (
    DashboardSummaryResponse,
    RecentActivityItem,
)
# Import backend storage and workflow orchestration services
from backend.services.workflow_service import workflow_service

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


# ── Dashboard Statistics ──────────────────────────────────────────────────────

@api_router.get(
    "/dashboard/summary",
    response_model=DashboardSummaryResponse,
    status_code=status.HTTP_200_OK,
    tags=["Dashboard"],
    summary="Retrieve live database summary metrics for the research dashboard",
    description="Returns total cases, domain breakdowns, analysis counts, experiment runs, and recent activity.",
)
async def get_dashboard_summary(session: Session = Depends(get_session)) -> DashboardSummaryResponse:
    """
    Aggregates live database metrics across cases, images, analyses, and experiments.
    """
    total_cases = session.exec(select(func.count(Case.case_id))).one()
    chest_cases = session.exec(select(func.count(Case.case_id)).where(Case.domain == DomainType.CHEST)).one()
    fracture_cases = session.exec(select(func.count(Case.case_id)).where(Case.domain == DomainType.FRACTURE)).one()
    total_analyses = session.exec(select(func.count(Analysis.analysis_id))).one()
    experiment_count = session.exec(select(func.count(Experiment.experiment_id))).one()

    # Condition distribution
    analyses = session.exec(select(Analysis)).all()
    condition_counts: Dict[str, int] = {}
    for a in analyses:
        c = a.experiment_condition or "Unknown"
        condition_counts[c] = condition_counts.get(c, 0) + 1

    # Recent activity items
    recent_cases = session.exec(
        select(Case).order_by(Case.created_at.desc()).limit(15)
    ).all()

    recent_items: List[RecentActivityItem] = []
    for c in recent_cases:
        imgs = crud.list_images_by_case(session, c.case_id)
        case_analyses = crud.list_analyses_by_case(session, c.case_id)
        latest_analysis = case_analyses[0] if case_analyses else None

        score: Optional[float] = None
        cond: Optional[str] = None
        findings_count = 0

        if latest_analysis:
            cond = latest_analysis.experiment_condition
            locs = crud.list_localizations_by_analysis(session, latest_analysis.analysis_id)
            findings_count = len(locs)
            try:
                if latest_analysis.raw_response:
                    data = json.loads(latest_analysis.raw_response)
                    score = data.get("stage4_verifications", {}).get("overall_consistency_score")
            except Exception:
                pass

        recent_items.append(
            RecentActivityItem(
                case_id=c.case_id,
                domain=c.domain.value,
                status=c.status.value,
                created_at=c.created_at.isoformat(),
                has_image=len(imgs) > 0,
                has_analysis=latest_analysis is not None,
                condition=cond,
                consistency_score=score,
                findings_count=findings_count,
            )
        )

    return DashboardSummaryResponse(
        total_cases=total_cases,
        chest_cases=chest_cases,
        fracture_cases=fracture_cases,
        total_analyses=total_analyses,
        experiment_count=experiment_count,
        condition_counts=condition_counts,
        recent_activity=recent_items,
    )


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
    Retrieves details for a single case.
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


@api_router.get(
    "/cases/{case_id}/full",
    status_code=status.HTTP_200_OK,
    tags=["Cases"],
    summary="Get comprehensive case record for Case History view",
    description="Returns complete case information including sanitized image streams, clinical histories, analyses, localizations, and reports without exposing internal filesystem paths.",
)
async def get_case_full(
    case_id: str,
    session: Session = Depends(get_session),
) -> Dict[str, Any]:
    """
    Comprehensive view of a case for the frontend Case History tab.
    Ensures absolute filesystem paths are replaced with safe relative URLs.
    """
    case = crud.get_case(session, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID '{case_id}' not found.",
        )

    images = crud.list_images_by_case(session, case_id)
    history = crud.get_clinical_history_by_case(session, case_id)
    analyses = crud.list_analyses_by_case(session, case_id)

    safe_images = [
        {
            "image_id": img.image_id,
            "image_format": img.image_format,
            "width": img.width,
            "height": img.height,
            "file_url": f"/images/{img.image_id}/file",
            "metadata": {
                k: v for k, v in img.metadata_dict.items()
                if k not in ("file_path", "absolute_path", "source_file")
            },
        }
        for img in images
    ]

    safe_analyses: List[Dict[str, Any]] = []
    for a in analyses:
        locs = crud.list_localizations_by_analysis(session, a.analysis_id)
        verifs = crud.list_verifications_by_analysis(session, a.analysis_id)
        rep = crud.get_report_by_analysis(session, a.analysis_id)

        raw_data = {}
        try:
            if a.raw_response:
                raw_data = json.loads(a.raw_response)
        except Exception:
            pass

        safe_analyses.append({
            "analysis_id": a.analysis_id,
            "model_version": a.model_version,
            "prompt_version": a.prompt_version,
            "condition": a.experiment_condition,
            "created_at": a.created_at.isoformat(),
            "localizations": [
                {
                    "anatomy": l.anatomy,
                    "laterality": l.laterality.value,
                    "coordinates": l.coordinates_list,
                    "source_type": l.source_type.value,
                }
                for l in locs
            ],
            "verifications": [
                {
                    "claim": v.claim,
                    "evidence_status": v.evidence_status.value,
                    "localization_status": v.localization_status.value,
                    "verification_method": v.verification_method,
                }
                for v in verifs
            ],
            "report": {
                "report_id": rep.report_id if rep else None,
                "report_text": rep.report_text if rep else "",
                "uncertainty_notes": rep.uncertainty_notes if rep else "",
            } if rep else None,
            "stages_detail": raw_data,
        })

    return {
        "case_id": case.case_id,
        "domain": case.domain.value,
        "status": case.status.value,
        "created_at": case.created_at.isoformat(),
        "clinical_history": {
            "history_text": history.history_text,
            "source_type": history.source_type.value,
        } if history else None,
        "images": safe_images,
        "analyses": safe_analyses,
        "total_analyses": len(safe_analyses),
    }


# ── Safe Image File Serving ───────────────────────────────────────────────────

@api_router.get(
    "/images/{image_id}/file",
    status_code=status.HTTP_200_OK,
    tags=["Images"],
    summary="Safely stream an image file",
    description="Streams an image file by image_id, validating database registration and file existence.",
)
async def get_image_file(
    image_id: str,
    session: Session = Depends(get_session),
) -> FileResponse:
    """
    Safely serves an image binary file without exposing internal paths.
    """
    img = crud.get_image(session, image_id)
    if not img:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image '{image_id}' not found.",
        )

    try:
        resolved = workflow_service.resolve_image_path(img.file_path)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image file associated with ID '{image_id}' is missing from storage.",
        )

    media_type = "image/png"
    if resolved.suffix.lower() in (".jpg", ".jpeg"):
        media_type = "image/jpeg"
    elif resolved.suffix.lower() in (".tif", ".tiff"):
        media_type = "image/tiff"

    return FileResponse(path=str(resolved), media_type=media_type)


# ── Include Sub-Routers ───────────────────────────────────────────────────────

api_router.include_router(upload_router)
api_router.include_router(analysis_router)
api_router.include_router(reports_router)
api_router.include_router(experiments_router)
api_router.include_router(evidence_router)
