"""
backend/services/workflow_service.py
====================================
Phase 7 — Five-Stage Research Workflow Orchestration Service.

Purpose:
    Orchestrates the complete 5-stage medical vision pipeline:
      Stage 1: Observation          (What is visible?)
      Stage 2: Anatomical Location  (Where is it?)
      Stage 3: Clinical Context     (What does history tell us?)
      Stage 4: Verification         (Is the finding supported?)
      Stage 5: Report Generation    (What is the final result?)

Database Integration:
    Persists:
      - Analysis record (provenance, raw response, condition)
      - Localization records (anatomy, laterality, coordinates, source_type)
      - Verification records (claims, status, method)
      - Report record (synthesized report text, uncertainty notes)
      - Updates Case status to COMPLETED (or ERROR on failure).
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Import symbols from dataclasses
from dataclasses import dataclass
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, Optional, Union

# Define SQLite ORM models and database queries
from sqlmodel import Session

# Import Gemini AI client, prompts, and response parsers
from backend.ai.gemini_client import GeminiClient, gemini_client
# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.context import ClinicalContextIntegrator, Stage3ContextResult
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor
# Import core analysis, localization, and verification logic
from backend.core.localization import AnatomicalLocalizer, Stage2LocalizationResult
# Import core analysis, localization, and verification logic
from backend.core.observation import ObservationExtractor, Stage1ObservationResult
# Import core analysis, localization, and verification logic
from backend.core.report_generator import ReportGenerator, Stage5ReportResult
# Import core analysis, localization, and verification logic
from backend.core.verification import ConsistencyVerifier, Stage4VerificationResult
# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.models import (
    Case,
    CaseStatus,
    DomainType,
    HistorySourceType,
    Image,
    Laterality,
    LocalizationSourceType,
)

logger = logging.getLogger(__name__)


@dataclass
class WorkflowExecutionResult:
    """Complete container encapsulating results across all 5 stages."""
    case_id: str
    analysis_id: str
    report_id: str
    domain: str
    condition: str
    stage1_observations: Stage1ObservationResult
    stage2_localizations: Stage2LocalizationResult
    stage3_context: Stage3ContextResult
    stage4_verifications: Stage4VerificationResult
    stage5_report: Stage5ReportResult
    execution_time_seconds: float
    timestamp: datetime


class WorkflowService:
    """
    Coordinates end-to-end execution of the five-stage analysis pipeline.
    """

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        processor: Optional[ImageProcessor] = None,
    ):
        """Initialize the instance."""
        self.client = client or gemini_client
        self.processor = processor or ImageProcessor()
        self.observation_extractor = ObservationExtractor(client=self.client)

    def resolve_image_path(self, raw_path: str) -> Path:
        """Resolves relative or absolute image path against project root."""
        p = Path(raw_path)
        if p.is_file():
            return p.resolve()

        # Try relative to project root
        project_root = Path(__file__).resolve().parent.parent.parent
        resolved = (project_root / p).resolve()
        if resolved.is_file():
            return resolved

        # Try checking in outputs/images
        fallback = (settings.image_storage_path / p.name).resolve()
        if fallback.is_file():
            return fallback

        raise FileNotFoundError(f"Could not locate image file at '{raw_path}' or '{resolved}'")

    def run_workflow(
        self,
        session: Session,
        case_id: str,
        image_id: Optional[str] = None,
        clinical_history: Optional[str] = None,
        history_source: str = "none",
        condition: str = "Condition_D_ProposedWorkflow",
    ) -> WorkflowExecutionResult:
        """
        Executes all 5 stages for a given case and commits findings to the database.
        """
        start_time = datetime.now(timezone.utc)

        # 1. Fetch Case
        case: Optional[Case] = crud.get_case(session, case_id)
        if not case:
            raise ValueError(f"Case with ID '{case_id}' does not exist.")

        # Update case status to processing
        crud.update_case_status(session, case_id, CaseStatus.PROCESSING)

        # 2. Fetch Image
        images = crud.list_images_by_case(session, case_id)
        if not images:
            crud.update_case_status(session, case_id, CaseStatus.ERROR)
            raise ValueError(f"Case '{case_id}' has no associated images. Upload an image first.")

        target_image: Image
        if image_id:
            target_image = next((img for img in images if img.image_id == image_id), images[0])
        else:
            target_image = images[0]

        resolved_img_path = self.resolve_image_path(target_image.file_path)

        # 3. Resolve Clinical History
        # Priority: explicit arg > database record
        active_history_text = clinical_history
        active_source_type = history_source

        if not active_history_text:
            existing_hist = crud.get_clinical_history_by_case(session, case_id)
            if existing_hist and existing_hist.history_text:
                active_history_text = existing_hist.history_text
                active_source_type = existing_hist.source_type.value

        # Preprocess/validate image
        processed_image = self.processor.process(resolved_img_path)
        pil_img = processed_image.pil_image

        try:
            # ── STAGE 1: OBSERVATION ──────────────────────────────────────────
            logger.info(f"Executing Stage 1 (Observation) for case {case_id} [{case.domain.value}]")
            stage1_result = self.observation_extractor.extract(
                image_input=pil_img,
                domain=case.domain.value,
                condition=condition,
                clinical_history=active_history_text,
                history_source=active_source_type,
            )

            # ── STAGE 2: ANATOMICAL LOCALIZATION ──────────────────────────────
            logger.info(f"Executing Stage 2 (Localization) for case {case_id}")
            stage2_result = AnatomicalLocalizer.localize(
                observations=stage1_result,
                image_dims=(target_image.width, target_image.height),
            )

            # ── STAGE 3: CLINICAL CONTEXT ─────────────────────────────────────
            logger.info(f"Executing Stage 3 (Clinical Context) for case {case_id}")
            stage3_result = ClinicalContextIntegrator.integrate(
                observations=stage1_result,
                localizations=stage2_result,
                clinical_history=active_history_text,
                source_type=active_source_type,
            )

            # ── STAGE 4: CONSISTENCY VERIFICATION ─────────────────────────────
            logger.info(f"Executing Stage 4 (Verification) for case {case_id}")
            stage4_result = ConsistencyVerifier.verify(
                observations=stage1_result,
                localizations=stage2_result,
                context=stage3_result,
                domain=case.domain.value,
            )

            # ── STAGE 5: REPORT GENERATION ────────────────────────────────────
            logger.info(f"Executing Stage 5 (Report Generation) for case {case_id}")
            stage5_result = ReportGenerator.generate(
                case_id=case_id,
                domain=case.domain.value,
                observations=stage1_result,
                localizations=stage2_result,
                context=stage3_result,
                verifications=stage4_result,
                model_version=stage1_result.model_version,
                prompt_version=stage1_result.prompt_version,
            )

            # ── DATABASE PERSISTENCE ──────────────────────────────────────────
            # 1. Update clinical history record if provided
            if active_history_text:
                existing_hist = crud.get_clinical_history_by_case(session, case_id)
                if existing_hist:
                    crud.update_clinical_history(
                        session=session,
                        history_id=existing_hist.history_id,
                        history_text=active_history_text,
                        source_type=active_source_type,
                    )
                else:
                    crud.create_clinical_history(
                        session=session,
                        case_id=case_id,
                        history_text=active_history_text,
                        source_type=active_source_type,
                    )

            # 2. Persist Analysis record
            raw_payload = json.dumps(
                {
                    "stage1_observations": stage1_result.model_dump(),
                    "stage2_localizations": stage2_result.model_dump(),
                    "stage3_context": stage3_result.model_dump(),
                    "stage4_verifications": stage4_result.model_dump(),
                }
            )
            analysis = crud.create_analysis(
                session=session,
                case_id=case_id,
                model_version=stage1_result.model_version,
                prompt_version=stage1_result.prompt_version,
                experiment_condition=condition,
                raw_response=raw_payload,
            )

            # 3. Persist Localizations
            for lf in stage2_result.localized_findings:
                crud.create_localization(
                    session=session,
                    analysis_id=analysis.analysis_id,
                    anatomy=lf.anatomical_region,
                    laterality=lf.laterality,
                    coordinates=lf.coordinates,
                    source_type=LocalizationSourceType.MODEL_PREDICTION,
                )

            # 4. Persist Verifications
            for rec in stage4_result.records:
                crud.create_verification(
                    session=session,
                    analysis_id=analysis.analysis_id,
                    claim=rec.claim,
                    evidence_status=rec.evidence_status,
                    localization_status=rec.localization_status,
                    verification_method=rec.verification_method,
                )

            # 5. Persist Report
            report = crud.create_report(
                session=session,
                analysis_id=analysis.analysis_id,
                report_text=stage5_result.report_text,
                uncertainty_notes=stage5_result.uncertainty_notes,
            )

            # 6. Save text file to disk
            settings.ensure_output_dirs()
            report_file = settings.report_storage_path / f"report_{case_id}_{analysis.analysis_id[:8]}.md"
            report_file.write_text(stage5_result.report_text, encoding="utf-8")

            # 7. Update Case Status to COMPLETED
            crud.update_case_status(session, case_id, CaseStatus.COMPLETED)

            elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
            logger.info(f"5-stage workflow completed successfully for case {case_id} in {elapsed:.2f}s")

            return WorkflowExecutionResult(
                case_id=case_id,
                analysis_id=analysis.analysis_id,
                report_id=report.report_id,
                domain=case.domain.value,
                condition=condition,
                stage1_observations=stage1_result,
                stage2_localizations=stage2_result,
                stage3_context=stage3_result,
                stage4_verifications=stage4_result,
                stage5_report=stage5_result,
                execution_time_seconds=elapsed,
                timestamp=start_time,
            )

        except Exception as exc:
            crud.update_case_status(session, case_id, CaseStatus.ERROR)
            logger.error(f"5-stage workflow failed for case {case_id}: {exc}", exc_info=True)
            raise


# Global singleton
workflow_service = WorkflowService()
