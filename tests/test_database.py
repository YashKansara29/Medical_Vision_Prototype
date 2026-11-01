"""
tests/test_database.py
======================
Phase 4 — Database Design and SQLModel Implementation Tests.

Covers:
- Database connection and SQLite foreign key pragma
- Table creation and schema reflection
- CRUD operations across all entities (Cases, Images, ClinicalHistory, Analyses,
  Localizations, Verifications, Reports, Experiments, ExperimentResults)
- Provenance tracking (simulated vs real history, reference vs predicted localization)
- Foreign key constraint enforcement
- Cascading deletes
- Data persistence across engine/application restarts
"""

import tempfile
from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from backend.database import crud
from backend.database.connection import get_engine, init_db
from backend.database.models import (
    Case,
    CaseStatus,
    DomainType,
    EvidenceStatus,
    HistorySourceType,
    Image,
    Laterality,
    LocalizationSourceType,
    LocalizationStatus,
)


@pytest.fixture
def temp_db_path():
    """Provides a temporary SQLite database file path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = Path(f.name)
    yield path
    if path.exists():
        try:
            path.unlink()
        except PermissionError:
            pass


@pytest.fixture
def test_engine(temp_db_path):
    """Creates a clean test engine with SQLite foreign key enforcement."""
    engine = get_engine(f"sqlite:///{temp_db_path}")
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def test_session(test_engine):
    """Yields a managed SQLModel Session bound to the test engine."""
    with Session(test_engine) as session:
        yield session


# ── 1. Connection & Table Creation Tests ──────────────────────────────────────

def test_connection_and_table_creation(test_engine):
    """Verifies all declared SQLModel entities create corresponding database tables."""
    inspector = inspect(test_engine)
    tables = inspector.get_table_names()

    expected_tables = {
        "cases",
        "images",
        "clinical_histories",
        "analyses",
        "localizations",
        "verifications",
        "reports",
        "experiments",
        "experiment_results",
    }
    for table in expected_tables:
        assert table in tables, f"Expected table '{table}' not found in database."


# ── 2. Case CRUD Tests ────────────────────────────────────────────────────────

def test_case_crud_operations(test_session):
    """Verifies Case creation, retrieval, status update, and filtering."""
    # 1. Create
    case = crud.create_case(
        session=test_session,
        domain=DomainType.CHEST,
        status=CaseStatus.PENDING,
    )
    assert case.case_id is not None
    assert case.domain == DomainType.CHEST
    assert case.status == CaseStatus.PENDING

    # 2. Retrieve
    retrieved = crud.get_case(test_session, case.case_id)
    assert retrieved is not None
    assert retrieved.case_id == case.case_id

    # 3. Update
    updated = crud.update_case_status(test_session, case.case_id, CaseStatus.COMPLETED)
    assert updated is not None
    assert updated.status == CaseStatus.COMPLETED

    # 4. List with filter
    chest_cases = crud.list_cases(test_session, domain=DomainType.CHEST)
    assert len(chest_cases) == 1
    fracture_cases = crud.list_cases(test_session, domain=DomainType.FRACTURE)
    assert len(fracture_cases) == 0


# ── 3. Image Metadata Tests ───────────────────────────────────────────────────

def test_image_creation_and_metadata(test_session):
    """Verifies image record creation and JSON metadata serialization."""
    case = crud.create_case(test_session, domain=DomainType.FRACTURE)

    metadata = {"modality": "DX", "window_center": 2048, "window_width": 4096}
    image = crud.create_image(
        session=test_session,
        case_id=case.case_id,
        file_path="data/processed/fracture/img_001.png",
        width=1024,
        height=1024,
        image_format="PNG",
        metadata=metadata,
    )

    assert image.image_id is not None
    assert image.case_id == case.case_id
    assert image.metadata_dict["modality"] == "DX"
    assert image.metadata_dict["window_center"] == 2048

    images = crud.list_images_by_case(test_session, case.case_id)
    assert len(images) == 1
    assert images[0].file_path == "data/processed/fracture/img_001.png"


# ── 4. Clinical History Provenance Tests ───────────────────────────────────────

def test_clinical_history_source_type_provenance(test_session):
    """Verifies clinical history correctly flags REAL vs SIMULATED vs NONE context."""
    case = crud.create_case(test_session, domain=DomainType.CHEST)

    # 1. Simulated history
    sim_history = crud.create_clinical_history(
        session=test_session,
        case_id=case.case_id,
        history_text="62-year-old male presenting with acute dyspnea and productive cough.",
        source_type=HistorySourceType.SIMULATED,
    )
    assert sim_history.source_type == HistorySourceType.SIMULATED

    retrieved = crud.get_clinical_history_by_case(test_session, case.case_id)
    assert retrieved is not None
    assert retrieved.source_type == HistorySourceType.SIMULATED

    # 2. Update to real
    updated = crud.update_clinical_history(
        session=test_session,
        history_id=sim_history.history_id,
        history_text="Verified medical record: Post-operative fever and left chest pain.",
        source_type=HistorySourceType.REAL,
    )
    assert updated is not None
    assert updated.source_type == HistorySourceType.REAL


# ── 5. Analysis & Localization Provenance Tests ────────────────────────────────

def test_analysis_and_localization_tracking(test_session):
    """
    Verifies that localizations strictly differentiate ground-truth radiologist
    annotations from model-generated visual predictions.
    """
    case = crud.create_case(test_session, domain=DomainType.CHEST)

    analysis = crud.create_analysis(
        session=test_session,
        case_id=case.case_id,
        model_version="gemini-2.5-flash",
        prompt_version="v1.0-structured",
        experiment_condition="Condition_C_Verified",
        raw_response='{"findings": ["Cardiomegaly"]}',
    )
    assert analysis.analysis_id is not None

    # 1. Ground truth reference localization
    ref_loc = crud.create_localization(
        session=test_session,
        analysis_id=analysis.analysis_id,
        anatomy="Cardiomegaly",
        coordinates=[200, 300, 700, 800],
        laterality=Laterality.NONE,
        source_type=LocalizationSourceType.GROUND_TRUTH_REFERENCE,
    )

    # 2. Model prediction localization
    pred_loc = crud.create_localization(
        session=test_session,
        analysis_id=analysis.analysis_id,
        anatomy="Cardiomegaly",
        coordinates=[210, 305, 690, 795],
        laterality=Laterality.NONE,
        source_type=LocalizationSourceType.MODEL_PREDICTION,
    )

    # Verify query separation
    all_locs = crud.list_localizations_by_analysis(test_session, analysis.analysis_id)
    assert len(all_locs) == 2

    refs = crud.list_localizations_by_analysis(
        test_session,
        analysis.analysis_id,
        source_type=LocalizationSourceType.GROUND_TRUTH_REFERENCE,
    )
    assert len(refs) == 1
    assert refs[0].localization_id == ref_loc.localization_id

    preds = crud.list_localizations_by_analysis(
        test_session,
        analysis.analysis_id,
        source_type=LocalizationSourceType.MODEL_PREDICTION,
    )
    assert len(preds) == 1
    assert preds[0].localization_id == pred_loc.localization_id


# ── 6. Verification and Report Tests ──────────────────────────────────────────

def test_verification_and_report_lifecycle(test_session):
    """Verifies evidence verification tracking and structured report generation."""
    case = crud.create_case(test_session, domain=DomainType.FRACTURE)
    analysis = crud.create_analysis(
        session=test_session,
        case_id=case.case_id,
        model_version="gemini-2.5-flash",
        prompt_version="v1.0-structured",
        experiment_condition="Condition_C_Verified",
    )

    # Create verification
    ver = crud.create_verification(
        session=test_session,
        analysis_id=analysis.analysis_id,
        claim="Transverse fracture of the distal radius.",
        evidence_status=EvidenceStatus.SUPPORTED,
        localization_status=LocalizationStatus.CONCORDANT,
        verification_method="vlm_roi_reinspection",
    )
    assert ver.verification_id is not None
    assert ver.evidence_status == EvidenceStatus.SUPPORTED

    # Create report
    report = crud.create_report(
        session=test_session,
        analysis_id=analysis.analysis_id,
        report_text="FINDINGS: Transverse fracture at distal radius. IMPRESSION: Acute distal radius fracture.",
        uncertainty_notes="Minimal displacement; orthogonal view recommended.",
    )
    assert report.report_id is not None

    fetched_report = crud.get_report_by_analysis(test_session, analysis.analysis_id)
    assert fetched_report is not None
    assert "distal radius" in fetched_report.report_text


# ── 7. Experiment & Result Tracking Tests ─────────────────────────────────────

def test_experiment_and_metric_results(test_session):
    """Verifies experiment tracking and granular quantitative metric evaluation."""
    case = crud.create_case(test_session, domain=DomainType.CHEST)

    exp = crud.create_experiment(
        session=test_session,
        condition="Condition_C_Verified",
        configuration={"temperature": 0.1, "model": "gemini-2.5-flash"},
    )
    assert exp.experiment_id is not None

    # Add metrics
    res_iou = crud.add_experiment_result(
        session=test_session,
        experiment_id=exp.experiment_id,
        case_id=case.case_id,
        metric_name="iou_localization",
        metric_value=0.742,
    )
    res_halluc = crud.add_experiment_result(
        session=test_session,
        experiment_id=exp.experiment_id,
        case_id=case.case_id,
        metric_name="hallucination_score",
        metric_value=0.0,
    )

    exp_results = crud.list_results_by_experiment(test_session, exp.experiment_id)
    assert len(exp_results) == 2

    iou_results = crud.list_results_by_metric(test_session, "iou_localization")
    assert len(iou_results) == 1
    assert iou_results[0].metric_value == pytest.approx(0.742)


# ── 8. Foreign Key Enforcement Tests ──────────────────────────────────────────

def test_foreign_key_constraint_enforcement(test_session):
    """
    Verifies SQLite enforces foreign key constraints (PRAGMA foreign_keys = ON).
    Attempting to attach a record to a non-existent parent must raise an IntegrityError.
    """
    fake_case_id = "non-existent-case-id-9999"

    # Attempt to insert an Image referencing an invalid case_id
    invalid_image = Image(
        case_id=fake_case_id,
        file_path="some/path.png",
        width=512,
        height=512,
    )
    test_session.add(invalid_image)
    with pytest.raises(IntegrityError):
        test_session.commit()
    test_session.rollback()


# ── 9. Cascading Deletes Tests ────────────────────────────────────────────────

def test_cascading_deletes(test_session):
    """
    Verifies that deleting a Case automatically cascades and deletes all child
    images, clinical history, analyses, and experiment results.
    """
    case = crud.create_case(test_session, domain=DomainType.CHEST)
    img = crud.create_image(test_session, case.case_id, "data/img.png", 512, 512)
    hist = crud.create_clinical_history(test_session, case.case_id, "Cough", HistorySourceType.SIMULATED)
    analysis = crud.create_analysis(test_session, case.case_id, "model_v1", "prompt_v1", "baseline")
    loc = crud.create_localization(test_session, analysis.analysis_id, "Heart", [0, 0, 10, 10])
    ver = crud.create_verification(test_session, analysis.analysis_id, "Claim", EvidenceStatus.SUPPORTED, "rule")
    rep = crud.create_report(test_session, analysis.analysis_id, "Report Text")

    exp = crud.create_experiment(test_session, "baseline", {})
    res = crud.add_experiment_result(test_session, exp.experiment_id, case.case_id, "bleu", 0.45)

    # Delete Case
    deleted = crud.delete_case(test_session, case.case_id)
    assert deleted is True

    # Confirm child entities were cascade-deleted
    assert test_session.get(Case, case.case_id) is None
    assert test_session.get(Image, img.image_id) is None
    assert crud.get_clinical_history_by_case(test_session, case.case_id) is None
    assert crud.get_analysis(test_session, analysis.analysis_id) is None
    assert len(crud.list_localizations_by_analysis(test_session, analysis.analysis_id)) == 0
    assert len(crud.list_verifications_by_analysis(test_session, analysis.analysis_id)) == 0
    assert crud.get_report_by_analysis(test_session, analysis.analysis_id) is None


# ── 10. Persistence Across Application Restart Tests ──────────────────────────

def test_persistence_across_restart(temp_db_path):
    """
    Simulates application restart:
    1. Opens session, writes records, closes session and disposes engine.
    2. Re-opens new engine on same SQLite database path.
    3. Verifies records persist with full relational integrity.
    """
    db_url = f"sqlite:///{temp_db_path}"

    # First session
    engine1 = get_engine(db_url)
    init_db(engine1)
    with Session(engine1) as s1:
        case = crud.create_case(s1, domain=DomainType.FRACTURE, case_id="persist-case-001")
        crud.create_image(s1, case.case_id, "data/persist.png", 1024, 1024, image_id="persist-img-001")
    engine1.dispose()

    # Second session (simulating restart)
    engine2 = get_engine(db_url)
    with Session(engine2) as s2:
        reopened_case = crud.get_case(s2, "persist-case-001")
        assert reopened_case is not None
        assert reopened_case.domain == DomainType.FRACTURE

        reopened_image = crud.get_image(s2, "persist-img-001")
        assert reopened_image is not None
        assert reopened_image.case_id == "persist-case-001"
        assert reopened_image.width == 1024
    engine2.dispose()
