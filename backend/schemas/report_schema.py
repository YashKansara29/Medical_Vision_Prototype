"""
backend/schemas/report_schema.py
================================
Phase 5 — Report and Experiment Pydantic Schemas.

Purpose:
    Validates requests and responses for structured clinical reports,
    research experiment runs, and quantitative metric retrieval.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Handle UTC timestamps and date formatting
from datetime import datetime
# Provide static type hint annotations
from typing import Any, Optional

# Validate structured data models and schemas
from pydantic import BaseModel, Field


class ReportRequest(BaseModel):
    """Payload to trigger report generation from an analysis."""
    analysis_id: str = Field(..., description="ID of the analysis to generate report from")
    include_uncertainty_notes: bool = Field(
        default=True,
        description="Whether to generate diagnostic uncertainty & follow-up recommendations",
    )


class ReportResponse(BaseModel):
    """
    Standardized response for the /report endpoint.
    In Phase 5, returns clear status without fabricating AI clinical conclusions.
    """
    report_id: Optional[str] = None
    analysis_id: str
    status: str = Field(
        default="not_implemented",
        description="Status of report generation (Phase 5: 'not_implemented')",
    )
    report_text: str = Field(default="")
    uncertainty_notes: str = Field(default="")
    message: str = Field(
        default="Report generation workflow is scheduled for Phase 7 (Core Workflow).",
    )


class ExperimentRunRequest(BaseModel):
    """Payload to launch or register an experimental evaluation run."""
    condition: str = Field(
        ...,
        description="Condition identifier (e.g. 'Condition_A_Baseline', 'Condition_C_Verified')",
    )
    configuration: dict[str, Any] = Field(
        default_factory=dict,
        description="Experimental hyperparameters, prompt version, temperature, etc.",
    )


class ExperimentResultResponse(BaseModel):
    """Schema for individual quantitative metric values."""
    result_id: str
    experiment_id: str
    case_id: str
    metric_name: str
    metric_value: float

    model_config = {"from_attributes": True}


class ExperimentResponse(BaseModel):
    """Detailed response for an experiment run and its metric outputs."""
    experiment_id: str
    condition: str
    configuration: dict[str, Any]
    execution_time: datetime
    results_count: int = 0
    results: list[ExperimentResultResponse] = Field(default_factory=list)

    model_config = {"from_attributes": True}
