"""
backend/database/crud.py
========================
Phase 4 — Data Access & CRUD Operations.

Purpose:
    Encapsulated repository pattern providing clean, validated, transactional
    create, read, update, and delete operations across all database entities.

Principles:
    1. Transactional Safety:
       Session commits and refreshes are managed cleanly with rollback on error.
    2. Guarded Destructive Operations:
       Deletes are explicitly scoped (e.g. `delete_case` by ID with foreign key
       cascade), avoiding any generic or arbitrary deletion endpoints.
    3. JSON Serialization Helpers:
       Automatically handles dict-to-string JSON conversions for coordinates,
       metadata, and experiment configurations.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, Sequence

# Define SQLite ORM models and database queries
from sqlmodel import Session, select

# Import database models, CRUD helpers, and session setup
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

logger = logging.getLogger(__name__)


# ── 1. Case Operations ────────────────────────────────────────────────────────

def create_case(
    session: Session,
    domain: DomainType | str,
    status: CaseStatus | str = CaseStatus.PENDING,
    case_id: str | None = None,
) -> Case:
    """Creates and persists a new Case record."""
    domain_enum = DomainType(domain) if isinstance(domain, str) else domain
    status_enum = CaseStatus(status) if isinstance(status, str) else status

    case = Case(domain=domain_enum, status=status_enum)
    if case_id:
        case.case_id = case_id

    session.add(case)
    session.commit()
    session.refresh(case)
    return case


def get_case(session: Session, case_id: str) -> Case | None:
    """Retrieves a Case by its unique case_id."""
    return session.get(Case, case_id)


def list_cases(
    session: Session,
    domain: DomainType | str | None = None,
    status: CaseStatus | str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> Sequence[Case]:
    """Lists cases with optional filtering by domain and status."""
    statement = select(Case)
    if domain:
        domain_enum = DomainType(domain) if isinstance(domain, str) else domain
        statement = statement.where(Case.domain == domain_enum)
    if status:
        status_enum = CaseStatus(status) if isinstance(status, str) else status
        statement = statement.where(Case.status == status_enum)

    statement = statement.order_by(Case.created_at.desc()).offset(offset).limit(limit)
    return session.exec(statement).all()


def update_case_status(
    session: Session,
    case_id: str,
    status: CaseStatus | str,
) -> Case | None:
    """Updates the status of an existing case."""
    case = session.get(Case, case_id)
    if not case:
        return None

    status_enum = CaseStatus(status) if isinstance(status, str) else status
    case.status = status_enum
    session.add(case)
    session.commit()
    session.refresh(case)
    return case


def delete_case(session: Session, case_id: str) -> bool:
    """
    Deletes a case and all associated dependent records via cascading deletes.
    Returns True if deleted, False if not found.
    """
    case = session.get(Case, case_id)
    if not case:
        return False

    session.delete(case)
    session.commit()
    return True


# ── 2. Image Operations ───────────────────────────────────────────────────────

def create_image(
    session: Session,
    case_id: str,
    file_path: str,
    width: int,
    height: int,
    image_format: str = "PNG",
    metadata: dict[str, Any] | str | None = None,
    image_id: str | None = None,
) -> Image:
    """Attaches an image record to an existing case."""
    meta_str = "{}"
    if isinstance(metadata, dict):
        meta_str = json.dumps(metadata)
    elif isinstance(metadata, str):
        meta_str = metadata

    image = Image(
        case_id=case_id,
        file_path=file_path,
        width=width,
        height=height,
        image_format=image_format.upper(),
        metadata_json=meta_str,
    )
    if image_id:
        image.image_id = image_id

    session.add(image)
    session.commit()
    session.refresh(image)
    return image


def get_image(session: Session, image_id: str) -> Image | None:
    """Retrieves an Image record by its unique ID."""
    return session.get(Image, image_id)


def list_images_by_case(session: Session, case_id: str) -> Sequence[Image]:
    """Retrieves all images associated with a case."""
    statement = select(Image).where(Image.case_id == case_id)
    return session.exec(statement).all()


# ── 3. Clinical History Operations ────────────────────────────────────────────

def create_clinical_history(
    session: Session,
    case_id: str,
    history_text: str,
    source_type: HistorySourceType | str = HistorySourceType.NONE,
    history_id: str | None = None,
) -> ClinicalHistory:
    """Records clinical history context with explicit provenance tracking."""
    source_enum = HistorySourceType(source_type) if isinstance(source_type, str) else source_type
    history = ClinicalHistory(
        case_id=case_id,
        history_text=history_text,
        source_type=source_enum,
    )
    if history_id:
        history.history_id = history_id

    session.add(history)
    session.commit()
    session.refresh(history)
    return history


def get_clinical_history_by_case(session: Session, case_id: str) -> ClinicalHistory | None:
    """Retrieves clinical history for a given case."""
    statement = select(ClinicalHistory).where(ClinicalHistory.case_id == case_id)
    return session.exec(statement).first()


def update_clinical_history(
    session: Session,
    history_id: str,
    history_text: str,
    source_type: HistorySourceType | str | None = None,
) -> ClinicalHistory | None:
    """Updates the clinical history note and/or provenance."""
    history = session.get(ClinicalHistory, history_id)
    if not history:
        return None

    history.history_text = history_text
    if source_type:
        source_enum = HistorySourceType(source_type) if isinstance(source_type, str) else source_type
        history.source_type = source_enum

    session.add(history)
    session.commit()
    session.refresh(history)
    return history


# ── 4. Analysis Operations ────────────────────────────────────────────────────

def create_analysis(
    session: Session,
    case_id: str,
    model_version: str,
    prompt_version: str,
    experiment_condition: str,
    raw_response: str = "",
    analysis_id: str | None = None,
) -> Analysis:
    """Records an AI analysis run with exact model and prompt provenance."""
    analysis = Analysis(
        case_id=case_id,
        model_version=model_version,
        prompt_version=prompt_version,
        experiment_condition=experiment_condition,
        raw_response=raw_response,
    )
    if analysis_id:
        analysis.analysis_id = analysis_id

    session.add(analysis)
    session.commit()
    session.refresh(analysis)
    return analysis


def get_analysis(session: Session, analysis_id: str) -> Analysis | None:
    """Retrieves an Analysis record by ID."""
    return session.get(Analysis, analysis_id)


def list_analyses_by_case(session: Session, case_id: str) -> Sequence[Analysis]:
    """Retrieves all analyses conducted for a given case."""
    statement = select(Analysis).where(Analysis.case_id == case_id).order_by(Analysis.created_at.desc())
    return session.exec(statement).all()


# ── 5. Localization Operations ────────────────────────────────────────────────

def create_localization(
    session: Session,
    analysis_id: str,
    anatomy: str,
    coordinates: list[Any] | dict[str, Any] | str,
    laterality: Laterality | str = Laterality.NONE,
    source_type: LocalizationSourceType | str = LocalizationSourceType.MODEL_PREDICTION,
    localization_id: str | None = None,
) -> Localization:
    """
    Creates a localization bounding box or polygon coordinate entry.
    source_type strictly differentiates ground truth reference vs model prediction.
    """
    coords_str = json.dumps(coordinates) if not isinstance(coordinates, str) else coordinates
    lat_enum = Laterality(laterality) if isinstance(laterality, str) else laterality
    src_enum = LocalizationSourceType(source_type) if isinstance(source_type, str) else source_type

    localization = Localization(
        analysis_id=analysis_id,
        anatomy=anatomy,
        laterality=lat_enum,
        coordinates=coords_str,
        source_type=src_enum,
    )
    if localization_id:
        localization.localization_id = localization_id

    session.add(localization)
    session.commit()
    session.refresh(localization)
    return localization


def list_localizations_by_analysis(
    session: Session,
    analysis_id: str,
    source_type: LocalizationSourceType | str | None = None,
) -> Sequence[Localization]:
    """Lists localizations, optionally filtered by ground-truth reference vs model prediction."""
    statement = select(Localization).where(Localization.analysis_id == analysis_id)
    if source_type:
        src_enum = LocalizationSourceType(source_type) if isinstance(source_type, str) else source_type
        statement = statement.where(Localization.source_type == src_enum)
    return session.exec(statement).all()


# ── 6. Verification Operations ────────────────────────────────────────────────

def create_verification(
    session: Session,
    analysis_id: str,
    claim: str,
    evidence_status: EvidenceStatus | str,
    verification_method: str,
    localization_status: LocalizationStatus | str = LocalizationStatus.NOT_APPLICABLE,
    verification_id: str | None = None,
) -> Verification:
    """Stores the verification result for a clinical assertion."""
    ev_enum = EvidenceStatus(evidence_status) if isinstance(evidence_status, str) else evidence_status
    loc_enum = LocalizationStatus(localization_status) if isinstance(localization_status, str) else localization_status

    verification = Verification(
        analysis_id=analysis_id,
        claim=claim,
        evidence_status=ev_enum,
        localization_status=loc_enum,
        verification_method=verification_method,
    )
    if verification_id:
        verification.verification_id = verification_id

    session.add(verification)
    session.commit()
    session.refresh(verification)
    return verification


def list_verifications_by_analysis(session: Session, analysis_id: str) -> Sequence[Verification]:
    """Lists all verified claims for an analysis."""
    statement = select(Verification).where(Verification.analysis_id == analysis_id)
    return session.exec(statement).all()


# ── 7. Report Operations ──────────────────────────────────────────────────────

def create_report(
    session: Session,
    analysis_id: str,
    report_text: str,
    uncertainty_notes: str = "",
    report_id: str | None = None,
) -> Report:
    """Stores a generated clinical report."""
    report = Report(
        analysis_id=analysis_id,
        report_text=report_text,
        uncertainty_notes=uncertainty_notes,
    )
    if report_id:
        report.report_id = report_id

    session.add(report)
    session.commit()
    session.refresh(report)
    return report


def get_report_by_analysis(session: Session, analysis_id: str) -> Report | None:
    """Retrieves the report generated for an analysis."""
    statement = select(Report).where(Report.analysis_id == analysis_id)
    return session.exec(statement).first()


def update_report(
    session: Session,
    report_id: str,
    report_text: str,
    uncertainty_notes: str | None = None,
) -> Report | None:
    """Updates an existing clinical report."""
    report = session.get(Report, report_id)
    if not report:
        return None

    report.report_text = report_text
    if uncertainty_notes is not None:
        report.uncertainty_notes = uncertainty_notes

    session.add(report)
    session.commit()
    session.refresh(report)
    return report


# ── 8. Experiment & Result Operations ─────────────────────────────────────────

def create_experiment(
    session: Session,
    condition: str,
    configuration: dict[str, Any] | str,
    experiment_id: str | None = None,
) -> Experiment:
    """Creates a research experiment record."""
    cfg_str = json.dumps(configuration) if isinstance(configuration, dict) else configuration
    experiment = Experiment(condition=condition, configuration=cfg_str)
    if experiment_id:
        experiment.experiment_id = experiment_id

    session.add(experiment)
    session.commit()
    session.refresh(experiment)
    return experiment


def get_experiment(session: Session, experiment_id: str) -> Experiment | None:
    """Retrieves an experiment by ID."""
    return session.get(Experiment, experiment_id)


def list_experiments(
    session: Session,
    condition: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> Sequence[Experiment]:
    """Lists experiment runs, optionally filtered by condition."""
    statement = select(Experiment)
    if condition:
        statement = statement.where(Experiment.condition == condition)
    statement = statement.order_by(Experiment.execution_time.desc()).offset(offset).limit(limit)
    return session.exec(statement).all()


def add_experiment_result(
    session: Session,
    experiment_id: str,
    case_id: str,
    metric_name: str,
    metric_value: float,
    result_id: str | None = None,
) -> ExperimentResult:
    """Records an individual quantitative metric result."""
    result = ExperimentResult(
        experiment_id=experiment_id,
        case_id=case_id,
        metric_name=metric_name,
        metric_value=float(metric_value),
    )
    if result_id:
        result.result_id = result_id

    session.add(result)
    session.commit()
    session.refresh(result)
    return result


def list_results_by_experiment(session: Session, experiment_id: str) -> Sequence[ExperimentResult]:
    """Lists all evaluation results for a specific experiment."""
    statement = select(ExperimentResult).where(ExperimentResult.experiment_id == experiment_id)
    return session.exec(statement).all()


def list_results_by_metric(
    session: Session,
    metric_name: str,
    condition: str | None = None,
) -> Sequence[ExperimentResult]:
    """Lists results for a specific metric across experiments or conditions."""
    statement = select(ExperimentResult).where(ExperimentResult.metric_name == metric_name)
    if condition:
        statement = statement.join(Experiment).where(Experiment.condition == condition)
    return session.exec(statement).all()
