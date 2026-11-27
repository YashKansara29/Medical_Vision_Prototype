"""
backend/schemas/case_schema.py
==============================
Phase 5 — Case and Image Pydantic Schemas.

Purpose:
    Validates API inputs and standardizes responses for clinical research cases,
    patient histories, and uploaded X-ray metadata.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Handle UTC timestamps and date formatting
from datetime import datetime
# Provide static type hint annotations
from typing import Any, Optional

# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import database models, CRUD helpers, and session setup
from backend.database.models import CaseStatus, DomainType, HistorySourceType


class ClinicalHistoryCreate(BaseModel):
    """Payload for providing clinical history context."""
    history_text: str = Field(
        ...,
        min_length=3,
        description="Patient clinical presentation text (e.g. '65yo male, severe cough, dyspnea')",
    )
    source_type: HistorySourceType = Field(
        default=HistorySourceType.NONE,
        description="Provenance of history: 'real', 'simulated', or 'none'",
    )


class ClinicalHistoryResponse(BaseModel):
    """Schema for returning clinical history records."""
    history_id: str
    case_id: str
    history_text: str
    source_type: HistorySourceType

    model_config = {"from_attributes": True}


class CaseCreateRequest(BaseModel):
    """Request payload for initializing a new research case."""
    domain: DomainType = Field(
        ...,
        description="Clinical domain: 'chest' or 'fracture'",
    )
    clinical_history: Optional[ClinicalHistoryCreate] = Field(
        default=None,
        description="Optional clinical history context",
    )
    case_id: Optional[str] = Field(
        default=None,
        description="Optional custom UUID identifier (auto-generated if omitted)",
    )


class ImageResponse(BaseModel):
    """Schema for image metadata responses."""
    image_id: str
    case_id: str
    file_path: str
    image_format: str
    width: int
    height: int
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class CaseResponse(BaseModel):
    """Standardized summary response for a case."""
    case_id: str
    domain: DomainType
    created_at: datetime
    status: CaseStatus

    model_config = {"from_attributes": True}


class CaseDetailResponse(BaseModel):
    """Detailed response for a case including associated images and history."""
    case_id: str
    domain: DomainType
    created_at: datetime
    status: CaseStatus
    images: list[ImageResponse] = Field(default_factory=list)
    clinical_history: Optional[ClinicalHistoryResponse] = None

    model_config = {"from_attributes": True}
