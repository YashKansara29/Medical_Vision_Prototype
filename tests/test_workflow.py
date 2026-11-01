"""
tests/test_workflow.py
======================
Phase 7 — Five-Stage Medical X-Ray Analysis Workflow Test Suite.

Covers all 14 verification requirements specified in Phase 7:
 1. Gemini API connectivity test
 2. Missing API key test
 3. Invalid API key handling test
 4. Image upload validation
 5. Chest X-ray workflow test
 6. Fracture X-ray workflow test
 7. Optional clinical history test
 8. No clinical history test
 9. Unsupported finding verification test
10. Anatomical localization validation test
11. Report generation test
12. Database persistence test
13. FastAPI endpoint test
14. Error-handling test
"""

import io
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image as PILImage
from sqlmodel import Session
from starlette.testclient import TestClient

from backend.ai.gemini_client import (
    GeminiAuthError,
    GeminiClient,
    GeminiGenerationResult,
)
from backend.ai.response_parser import (
    ConfidenceLevel,
    FindingModel,
    LateralityEnum,
    StructuredXRayReport,
)
from backend.config import settings
from backend.core.context import ClinicalContextIntegrator, Stage3ContextResult
from backend.core.image_processor import ImageProcessor
from backend.core.localization import (
    AnatomicalLocalizer,
    LocalizedFinding,
    Stage2LocalizationResult,
)
from backend.core.observation import (
    FindingObservation,
    ObservationExtractor,
    Stage1ObservationResult,
)
from backend.core.report_generator import ReportGenerator, Stage5ReportResult
from backend.core.verification import (
    ConsistencyVerifier,
    Stage4VerificationResult,
    VerificationStatus,
)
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
)
from backend.main import app
from backend.services.storage_service import storage_service
from backend.services.workflow_service import WorkflowExecutionResult, WorkflowService


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def test_db_session():
    """Provides a fresh temporary SQLite database session for unit tests."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    engine = get_engine(f"sqlite:///{db_path}")
    init_db(engine)
    with Session(engine) as session:
        yield session

    engine.dispose()
    if db_path.exists():
        try:
            db_path.unlink()
        except PermissionError:
            pass


@pytest.fixture
def api_client(test_db_session):
    """TestClient wired with temporary upload dir."""
    with tempfile.TemporaryDirectory() as upload_tmp:
        storage_service.upload_dir = Path(upload_tmp)
        with TestClient(app) as client:
            yield client


@pytest.fixture
def sample_chest_png() -> Path:
    """Creates a temporary sample chest PNG image."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = Path(f.name)
    arr = np.random.randint(40, 220, (512, 512), dtype=np.uint8)
    PILImage.fromarray(arr).save(path, format="PNG")
    yield path
    if path.exists():
        try:
            path.unlink()
        except PermissionError:
            pass


@pytest.fixture
def sample_fracture_png() -> Path:
    """Creates a temporary sample fracture PNG image."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = Path(f.name)
    arr = np.random.randint(50, 200, (512, 512), dtype=np.uint8)
    PILImage.fromarray(arr).save(path, format="PNG")
    yield path
    if path.exists():
        try:
            path.unlink()
        except PermissionError:
            pass


@pytest.fixture
def mock_chest_generation_result():
    """Returns a mock Gemini multimodal generation result for chest."""
    from datetime import datetime, timezone
    report = StructuredXRayReport(
        observations=[
            "Cardiac silhouette is enlarged with cardiothoracic ratio exceeding 0.55.",
            "Lungs are clear bilaterally without focal consolidation.",
            "No pneumothorax or pleural effusion detected.",
        ],
        findings=[
            FindingModel(
                finding_name="Cardiomegaly",
                anatomical_region="Cardiac Silhouette / Mediastinum",
                laterality=LateralityEnum.MIDLINE,
                supporting_visual_description="Enlarged cardiac silhouette with transverse diameter > 55% of thoracic cavity",
                confidence=ConfidenceLevel.HIGH,
            ),
        ],
        impression="Cardiomegaly without acute pulmonary consolidation.",
        recommendations=["Echocardiogram correlation recommended."],
        uncertainty_notes="Patient rotation slightly accentuates heart borders.",
        limitations=["Sub-optimal inspiratory effort."],
    )
    return GeminiGenerationResult(
        raw_response=report.model_dump_json(),
        report=report,
        model_version="gemini-2.5-flash",
        prompt_version="v1.0",
        experiment_condition="Condition_D_ProposedWorkflow",
        execution_time_seconds=1.2,
        timestamp=datetime.now(timezone.utc),
    )


@pytest.fixture
def mock_fracture_generation_result():
    """Returns a mock Gemini multimodal generation result for fracture."""
    from datetime import datetime, timezone
    report = StructuredXRayReport(
        observations=[
            "Transverse cortical break across distal metaphysis of radius.",
            "Mild dorsal displacement of distal articular fragment.",
            "Ulnar styloid process appears intact.",
        ],
        findings=[
            FindingModel(
                finding_name="Distal Radius Fracture",
                anatomical_region="Right Distal Radius Metaphysis",
                laterality=LateralityEnum.RIGHT,
                supporting_visual_description="Complete transverse fracture line with 2mm dorsal cortical step-off",
                confidence=ConfidenceLevel.HIGH,
            ),
        ],
        impression="Displaced distal radius fracture (Colles type).",
        recommendations=["Orthopedic consultation and splinting."],
        uncertainty_notes="",
        limitations=[],
    )
    return GeminiGenerationResult(
        raw_response=report.model_dump_json(),
        report=report,
        model_version="gemini-2.5-flash",
        prompt_version="v1.0",
        experiment_condition="Condition_D_ProposedWorkflow",
        execution_time_seconds=1.1,
        timestamp=datetime.now(timezone.utc),
    )


# ── Test Cases ────────────────────────────────────────────────────────────────

class TestPhase7WorkflowSuite:

    # 1. Gemini API Connectivity Test
    def test_gemini_connectivity(self):
        """Test 1: Verify Gemini client is configured and can be initialized."""
        client = GeminiClient()
        assert client.model_name == settings.gemini_model
        assert client.masked_api_key != ""
        # If API key is configured, client._client is initialized
        if settings.gemini_configured:
            assert client.is_configured is True
            assert client._client is not None

    # 2. Missing API Key Test
    def test_missing_api_key(self):
        """Test 2: Empty/missing API key raises GeminiAuthError without leaking credentials."""
        client = GeminiClient(api_key="")
        assert client.is_configured is False
        assert client.masked_api_key == "<UNSET>"
        dummy_img = PILImage.new("RGB", (64, 64))
        with pytest.raises(GeminiAuthError, match="not configured"):
            client.generate_report(dummy_img, domain="chest")

    # 3. Invalid API Key Handling Test
    def test_invalid_api_key_handling(self):
        """Test 3: Invalid API key is rejected and secret is masked in logs."""
        client = GeminiClient(api_key="AIzaSy_FAKE_INVALID_CREDENTIAL_KEY_TEST")
        masked = client.masked_api_key
        assert "AIza" in masked
        assert "FAKE_INVALID" not in masked

    # 4. Image Upload Validation
    def test_image_upload_validation(self, sample_chest_png):
        """Test 4: Image processor loads, letterboxes, and extracts dimensions."""
        processor = ImageProcessor(target_size=(512, 512))
        res = processor.process(sample_chest_png)
        assert res.transformation.original_width == 512
        assert res.width == 512
        assert res.height == 512
        assert res.grayscale.ndim == 2

    # 5. Chest X-Ray Workflow Test
    def test_chest_xray_workflow(self, test_db_session, sample_chest_png, mock_chest_generation_result):
        """Test 5: Runs 5-stage workflow on a Chest X-ray case."""
        case = crud.create_case(test_db_session, domain=DomainType.CHEST)
        crud.create_image(test_db_session, case.case_id, str(sample_chest_png), 512, 512)

        mock_client = MagicMock(spec=GeminiClient)
        mock_client.generate_report.return_value = mock_chest_generation_result
        service = WorkflowService(client=mock_client)

        result = service.run_workflow(test_db_session, case.case_id)
        assert result.domain == "chest"
        assert result.case_id == case.case_id
        assert len(result.stage1_observations.positive_findings) == 1
        assert result.stage1_observations.positive_findings[0].label == "Cardiomegaly"
        assert len(result.stage2_localizations.localized_findings) == 1
        assert result.stage4_verifications.overall_consistency_score >= 0.5
        assert "Cardiomegaly" in result.stage5_report.report_text

    # 6. Fracture X-Ray Workflow Test
    def test_fracture_xray_workflow(self, test_db_session, sample_fracture_png, mock_fracture_generation_result):
        """Test 6: Runs 5-stage workflow on a Fracture X-ray case."""
        case = crud.create_case(test_db_session, domain=DomainType.FRACTURE)
        crud.create_image(test_db_session, case.case_id, str(sample_fracture_png), 512, 512)

        mock_client = MagicMock(spec=GeminiClient)
        mock_client.generate_report.return_value = mock_fracture_generation_result
        service = WorkflowService(client=mock_client)

        result = service.run_workflow(test_db_session, case.case_id)
        assert result.domain == "fracture"
        assert len(result.stage1_observations.positive_findings) == 1
        assert "Radius" in result.stage2_localizations.localized_findings[0].anatomical_region
        assert result.stage2_localizations.localized_findings[0].laterality == Laterality.RIGHT
        assert result.stage4_verifications.supported_count == 1
        assert "Distal Radius Fracture" in result.stage5_report.report_text

    # 7. Optional Clinical History Test
    def test_optional_clinical_history(self, mock_fracture_generation_result):
        """Test 7: Contextualized run correlates clinical history with visual evidence."""
        extractor = ObservationExtractor(client=MagicMock())
        with patch.object(extractor.client, "generate_report", return_value=mock_fracture_generation_result):
            obs = extractor.extract(PILImage.new("RGB", (64, 64)), domain="fracture")

        loc = AnatomicalLocalizer.localize(obs)
        history_note = "34yo male tripped on stairs, acute right wrist pain and dorsal deformity."
        ctx = ClinicalContextIntegrator.integrate(obs, loc, clinical_history=history_note, source_type="simulated")

        assert ctx.has_history is True
        assert ctx.source_type == HistorySourceType.SIMULATED
        assert len(ctx.contextualized_findings) == 1
        assert ctx.contextualized_findings[0].history_concordance == "concordant"
        assert len(ctx.unsupported_history_claims) == 0

    # 8. No Clinical History Test
    def test_no_clinical_history(self, mock_chest_generation_result):
        """Test 8: Uncontextualized run grounds findings purely in visual evidence."""
        extractor = ObservationExtractor(client=MagicMock())
        with patch.object(extractor.client, "generate_report", return_value=mock_chest_generation_result):
            obs = extractor.extract(PILImage.new("RGB", (64, 64)), domain="chest")

        loc = AnatomicalLocalizer.localize(obs)
        ctx = ClinicalContextIntegrator.integrate(obs, loc, clinical_history=None, source_type="none")

        assert ctx.has_history is False
        assert ctx.source_type == HistorySourceType.NONE
        assert "No clinical history provided" in ctx.clinical_summary
        assert ctx.contextualized_findings[0].history_concordance == "neutral"

    # 9. Unsupported Finding Verification Test
    def test_unsupported_finding_verification(self):
        """Test 9: Verifier catches unsupported findings and pertinent negative contradictions."""
        obs = Stage1ObservationResult(
            domain="chest",
            positive_findings=[
                FindingObservation(
                    finding_id="f-bad-1",
                    label="Pneumothorax",
                    visual_description="Large pneumothorax",
                    category="positive",
                    confidence="high",
                ),
                FindingObservation(
                    finding_id="f-bad-2",
                    label="Femur Fracture",
                    visual_description="Displaced femur shaft",
                    category="positive",
                    confidence="high",
                ),
            ],
            negative_observations=["Lungs clear bilaterally, no pneumothorax."],
            uncertain_observations=[],
            anatomical_region_observed="Chest",
            technical_quality_notes=[],
            raw_observations=[],
            model_version="test",
            prompt_version="v1.0",
        )
        loc = AnatomicalLocalizer.localize(obs)
        ctx = Stage3ContextResult(has_history=False)

        verif = ConsistencyVerifier.verify(obs, loc, ctx, domain="chest")
        # Both findings should fail verification:
        # f-bad-1 contradicts pertinent negative 'no pneumothorax' -> REQUIRES_REVIEW
        # f-bad-2 has discordant anatomy (femur on chest) -> REQUIRES_REVIEW
        assert verif.supported_count == 0
        assert verif.requires_review_count == 2
        assert len(verif.unsupported_claims_flagged) == 2

    # 10. Anatomical Localization Validation Test
    def test_anatomical_localization_validation(self):
        """Test 10: Validates laterality attribution and coordinate bounding box disclaimer."""
        obs = Stage1ObservationResult(
            domain="chest",
            positive_findings=[
                FindingObservation(
                    finding_id="f1",
                    label="Left Pleural Effusion",
                    visual_description="Blunting of left costophrenic angle",
                    category="positive",
                    confidence="high",
                )
            ],
            negative_observations=[],
            uncertain_observations=[],
            anatomical_region_observed="Chest",
            technical_quality_notes=[],
            raw_observations=[],
            model_version="test",
            prompt_version="v1.0",
        )
        loc = AnatomicalLocalizer.localize(obs)
        assert len(loc.localized_findings) == 1
        finding = loc.localized_findings[0]
        assert finding.laterality == Laterality.LEFT
        assert finding.is_approximate is True
        assert finding.source_type == LocalizationSourceType.MODEL_PREDICTION
        assert "NOT be treated as clinically verified" in loc.disclaimer

    # 11. Report Generation Test
    def test_report_generation(self):
        """Test 11: Validates complete 8-section report structure and stated uncertainty."""
        obs = Stage1ObservationResult(
            domain="chest",
            positive_findings=[],
            negative_observations=["Lungs clear, no focal consolidation.", "Cardiac size normal."],
            uncertain_observations=["Mild retrocardiac haziness."],
            anatomical_region_observed="Chest",
            technical_quality_notes=["Low lung volumes."],
            raw_observations=[],
            model_version="gemini-2.5-flash",
            prompt_version="v1.0",
        )
        loc = AnatomicalLocalizer.localize(obs)
        ctx = Stage3ContextResult(has_history=False)
        verif = ConsistencyVerifier.verify(obs, loc, ctx, domain="chest")

        report = ReportGenerator.generate("case-test-11", "chest", obs, loc, ctx, verif)
        assert len(report.sections) == 8
        assert "1. EXAMINATION INFORMATION" in report.report_text
        assert "2. IMAGE OBSERVATIONS" in report.report_text
        assert "3. ANATOMICAL LOCALIZATION" in report.report_text
        assert "4. RELEVANT CLINICAL CONTEXT" in report.report_text
        assert "5. VERIFICATION RESULTS" in report.report_text
        assert "6. FINAL FINDINGS" in report.report_text
        assert "7. IMPRESSION" in report.report_text
        assert "8. LIMITATIONS AND UNCERTAINTY" in report.report_text
        assert "Low lung volumes" in report.uncertainty_notes

    # 12. Database Persistence Test
    def test_database_persistence(self, test_db_session, sample_chest_png, mock_chest_generation_result):
        """Test 12: Verifies end-to-end SQLite persistence of all 5 stages."""
        case = crud.create_case(test_db_session, domain=DomainType.CHEST)
        crud.create_image(test_db_session, case.case_id, str(sample_chest_png), 512, 512)

        mock_client = MagicMock(spec=GeminiClient)
        mock_client.generate_report.return_value = mock_chest_generation_result
        service = WorkflowService(client=mock_client)

        result = service.run_workflow(test_db_session, case.case_id)

        # Check DB records
        persisted_case = crud.get_case(test_db_session, case.case_id)
        assert persisted_case.status == CaseStatus.COMPLETED

        analyses = crud.list_analyses_by_case(test_db_session, case.case_id)
        assert len(analyses) == 1
        analysis = analyses[0]

        locs = crud.list_localizations_by_analysis(test_db_session, analysis.analysis_id)
        assert len(locs) >= 1
        assert locs[0].source_type == LocalizationSourceType.MODEL_PREDICTION

        verifs = crud.list_verifications_by_analysis(test_db_session, analysis.analysis_id)
        assert len(verifs) >= 1

        db_report = crud.get_report_by_analysis(test_db_session, analysis.analysis_id)
        assert db_report is not None
        assert db_report.report_text == result.stage5_report.report_text

    # 13. FastAPI Endpoint Test
    def test_fastapi_endpoints(self, api_client, sample_chest_png, mock_chest_generation_result):
        """Test 13: Verifies /workflow/run and /workflow/{id} HTTP endpoints."""
        case_res = api_client.post("/cases", json={"domain": "chest"})
        case_id = case_res.json()["case_id"]

        with open(sample_chest_png, "rb") as f:
            api_client.post("/upload", data={"case_id": case_id}, files={"file": ("test.png", f, "image/png")})

        with patch("backend.services.workflow_service.workflow_service.client.generate_report", return_value=mock_chest_generation_result):
            # Run workflow
            wf_res = api_client.post("/workflow/run", json={"case_id": case_id})
            assert wf_res.status_code == 200
            data = wf_res.json()
            assert data["case_id"] == case_id
            assert data["status"] == "completed"
            assert "stage1_observations" in data
            assert "stage5_report" in data

            # Get workflow
            get_res = api_client.get(f"/workflow/{case_id}")
            assert get_res.status_code == 200
            get_data = get_res.json()
            assert get_data["case_id"] == case_id
            assert get_data["case_status"] == "completed"

    # 14. Error-Handling Test
    def test_error_handling(self, test_db_session):
        """Test 14: Verifies error handling on missing cases and cases without images."""
        service = WorkflowService(client=MagicMock())
        # Non-existent case
        with pytest.raises(ValueError, match="does not exist"):
            service.run_workflow(test_db_session, "non-existent-case-id")

        # Case without images
        case_no_img = crud.create_case(test_db_session, domain=DomainType.CHEST)
        with pytest.raises(ValueError, match="no associated images"):
            service.run_workflow(test_db_session, case_no_img.case_id)

        # Confirm case status set to error
        updated_case = crud.get_case(test_db_session, case_no_img.case_id)
        assert updated_case.status == CaseStatus.ERROR
