"""
backend/api/reports.py
======================
Phase 7 — Clinical Report Generation & Retrieval Endpoints.

Purpose:
    Exposes:
      - POST /report                : Generates or retrieves a diagnostic report for an analysis
      - GET  /reports/{analysis_id} : Fetches an existing diagnostic report
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, HTTPException, status
# Define SQLite ORM models and database queries
from sqlmodel import Session

# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import Pydantic request and response schemas
from backend.schemas.report_schema import ReportRequest, ReportResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Reports"])


@router.post(
    "/report",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate or retrieve a structured diagnostic report",
    description="Fetches an existing verified diagnostic report for an analysis ID, or returns readiness status if report generation is not yet triggered.",
)
async def generate_report(
    request: ReportRequest,
    session: Session = Depends(get_session),
) -> ReportResponse:
    """
    Retrieves or generates a report for a given analysis ID.
    """
    logger.info(f"Report generation/retrieval requested for analysis_id='{request.analysis_id}'")

    existing_report = crud.get_report_by_analysis(session, request.analysis_id)
    if existing_report:
        return ReportResponse(
            report_id=existing_report.report_id,
            analysis_id=request.analysis_id,
            status="completed",
            report_text=existing_report.report_text,
            uncertainty_notes=existing_report.uncertainty_notes if request.include_uncertainty_notes else "",
            message="Diagnostic report retrieved successfully from database.",
        )

    # If analysis has no persisted report yet, return Phase 5/7 readiness response
    return ReportResponse(
        analysis_id=request.analysis_id,
        status="not_implemented",
        report_text="",
        uncertainty_notes="",
        message="Report generation workflow is scheduled for Phase 7 (Core Workflow). No fabricated reports are produced in Phase 5.",
    )


@router.get(
    "/reports/{analysis_id}",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Get report by analysis ID",
    description="Retrieves a persisted clinical report for a given analysis ID.",
)
async def get_report(
    analysis_id: str,
    session: Session = Depends(get_session),
) -> ReportResponse:
    """
    Fetches the report for a specific analysis ID.
    """
    existing_report = crud.get_report_by_analysis(session, analysis_id)
    if not existing_report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No report found for analysis '{analysis_id}'.",
        )

    return ReportResponse(
        report_id=existing_report.report_id,
        analysis_id=analysis_id,
        status="completed",
        report_text=existing_report.report_text,
        uncertainty_notes=existing_report.uncertainty_notes,
        message="Diagnostic report retrieved successfully.",
    )
