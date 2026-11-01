"""
backend/schemas/analysis_schema.py
==================================
Phase 5 — Analysis and Verification Pydantic Schemas.

Purpose:
    Defines request and response validation for multimodal analysis passes,
    spatial localizations, and claim-level evidence verifications.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.database.models import (
    EvidenceStatus,
    Laterality,
    LocalizationSourceType,
    LocalizationStatus,
)


class AnalyzeRequest(BaseModel):
    """Payload to trigger an AI multimodal vision analysis on a case."""
    case_id: str = Field(..., description="ID of the case to analyze")
    image_id: Optional[str] = Field(
        default=None,
        description="Optional image ID; uses primary case image if omitted",
    )
    model_version: str = Field(
        default="gemini-2.5-flash",
        description="Multimodal model identifier",
    )
    prompt_version: str = Field(
        default="v1.0-structured",
        description="Prompt template version identifier",
    )
    experiment_condition: str = Field(
        default="Condition_A_Baseline",
        description="Ablation condition label: baseline, with_history, with_evidence_verification",
    )


class LocalizationResponse(BaseModel):
    """Schema representing an individual localized anatomical or pathology region."""
    localization_id: str
    analysis_id: str
    anatomy: str
    laterality: Laterality
    coordinates: list[Any] = Field(default_factory=list)
    source_type: LocalizationSourceType

    model_config = {"from_attributes": True}


class AnalyzeResponse(BaseModel):
    """
    Standardized response for the /analyze endpoint.
    In Phase 5, clearly communicates pipeline readiness without fabricating results.
    """
    analysis_id: Optional[str] = None
    case_id: str
    status: str = Field(
        default="not_implemented",
        description="Status of analysis pass (Phase 5: 'not_implemented' / 'stub')",
    )
    model_version: str
    prompt_version: str
    experiment_condition: str
    message: str = Field(
        default="Multimodal analysis workflow is scheduled for Phase 6 (Gemini Integration) and Phase 7 (Core Workflow).",
    )
    localizations: list[LocalizationResponse] = Field(default_factory=list)


class VerifyRequest(BaseModel):
    """Payload to verify an individual clinical finding or claim against image evidence."""
    analysis_id: str = Field(..., description="ID of the analysis whose findings are to be verified")
    claim: str = Field(
        ...,
        min_length=3,
        description="Specific clinical statement to verify (e.g. 'Cardiomegaly present with CTR > 0.55')",
    )
    verification_method: str = Field(
        default="vlm_roi_reinspection",
        description="Verification approach: vlm_roi_reinspection or rule_crosscheck",
    )


class VerifyResponse(BaseModel):
    """
    Standardized response for the /verify endpoint.
    """
    verification_id: Optional[str] = None
    analysis_id: str
    claim: str
    status: str = Field(
        default="not_implemented",
        description="Status of verification (Phase 5: 'not_implemented')",
    )
    evidence_status: EvidenceStatus = Field(
        default=EvidenceStatus.INCONCLUSIVE,
        description="Verification status: supported, unsupported, partially_supported, inconclusive",
    )
    localization_status: LocalizationStatus = Field(
        default=LocalizationStatus.NOT_APPLICABLE,
        description="Spatial concordance: concordant, discordant, not_applicable",
    )
    message: str = Field(
        default="Verification workflow is scheduled for Phase 8 (Evidence and Localization Verification).",
    )
