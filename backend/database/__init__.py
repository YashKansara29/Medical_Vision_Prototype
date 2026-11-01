"""
backend/database package
========================
Provides SQLModel entities, database connection management, and CRUD helpers.
"""

from backend.database.connection import engine, get_engine, get_session, init_db
from backend.database.models import (
    Analysis,
    Case,
    CaseStatus,
    ClinicalHistory,
    DomainType,
    EvidenceStatus,
    Experiment,
    ExperimentResult,
    HistorySourceType,
    Image,
    Laterality,
    Localization,
    LocalizationSourceType,
    LocalizationStatus,
    Report,
    Verification,
)

__all__ = [
    "engine",
    "get_engine",
    "get_session",
    "init_db",
    "Case",
    "Image",
    "ClinicalHistory",
    "Analysis",
    "Localization",
    "Verification",
    "Report",
    "Experiment",
    "ExperimentResult",
    "DomainType",
    "CaseStatus",
    "HistorySourceType",
    "LocalizationSourceType",
    "Laterality",
    "EvidenceStatus",
    "LocalizationStatus",
]
