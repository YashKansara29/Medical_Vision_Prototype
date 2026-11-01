"""
backend/api/reports.py
======================
Phase 5 — Clinical Report Generation Endpoint.

Purpose:
    Exposes `POST /report`.
    Per Phase 5 specifications, endpoints that depend on AI or downstream
    workflow modules return a clear, structured 'not_implemented' status
    without fabricating artificial diagnostic reports.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status
from sqlmodel import Session

from backend.database.connection import get_session
from backend.schemas.report_schema import ReportRequest, ReportResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Reports"])


@router.post(
    "/report",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a structured diagnostic report",
    description="Generates a structured findings and impression report from verified evidence. Returns structured not-yet-implemented status for Phase 5.",
)
async def generate_report(
    request: ReportRequest,
    session: Session = Depends(get_session),
) -> ReportResponse:
    """
    Validates report generation requests.
    """
    logger.info(f"Report generation requested for analysis_id='{request.analysis_id}'")

    return ReportResponse(
        analysis_id=request.analysis_id,
        status="not_implemented",
        report_text="",
        uncertainty_notes="",
        message="Diagnostic report generation is scheduled for Phase 7 (Core Workflow). No fabricated reports are produced in Phase 5.",
    )
