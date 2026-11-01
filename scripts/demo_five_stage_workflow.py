"""
scripts/demo_five_stage_workflow.py
===================================
Phase 7 Demonstration — Five-Stage Medical X-Ray Analysis Workflow.

Demonstrates:
1. End-to-end execution of a Chest X-ray study (Stage 1 -> Stage 5).
2. End-to-end execution of a Fracture X-ray study (Stage 1 -> Stage 5).
3. Inspection of generated structured 8-section clinical reports.
4. Audit of database persistence (Cases, Analyses, Localizations, Verifications, Reports).
5. Verification that secrets (GEMINI_API_KEY) are never exposed.
"""

import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image as PILImage
from sqlmodel import Session

from backend.config import settings
from backend.database import crud
from backend.database.connection import get_engine, init_db
from backend.database.models import CaseStatus, DomainType, HistorySourceType
from backend.services.workflow_service import workflow_service


def generate_synthetic_xray(path: Path, domain: str) -> None:
    """Generates a synthetic radiographic canvas for testing."""
    np.random.seed(42 if domain == "chest" else 99)
    # 512x512 grayscale synthetic radiographic pattern
    arr = np.random.randint(40, 210, (512, 512), dtype=np.uint8)
    PILImage.fromarray(arr).save(path, format="PNG")


def main() -> int:
    print("=" * 80)
    print("PHASE 7: FIVE-STAGE MEDICAL VISION WORKFLOW DEMONSTRATION")
    print("=" * 80)

    # 1. Initialize temporary test database
    temp_dir = tempfile.mkdtemp()
    db_file = Path(temp_dir) / "demo_workflow.db"
    engine = get_engine(f"sqlite:///{db_file}")
    init_db(engine)

    print(f"\n[Environment] Model: {settings.gemini_model} | Prompt Version: {settings.prompt_version}")
    print(f"[Security] API Key Configured: {settings.gemini_configured} | Masked Key: {workflow_service.client.masked_api_key}")

    with Session(engine) as session:
        # ── DEMO 1: CHEST X-RAY STUDY ─────────────────────────────────────────
        print("\n" + "-" * 80)
        print("DEMO 1: CHEST X-RAY WORKFLOW (Domain: chest)")
        print("-" * 80)

        chest_img_path = Path(temp_dir) / "demo_chest.png"
        generate_synthetic_xray(chest_img_path, "chest")

        # Create case
        chest_case = crud.create_case(session, domain=DomainType.CHEST)
        crud.create_image(session, chest_case.case_id, str(chest_img_path), 512, 512)
        print(f"Created Chest Case: {chest_case.case_id} (Status: {chest_case.status.value})")

        chest_history = "68yo female with chronic shortness of breath and pedal edema."
        print(f"Simulated Clinical Context: '{chest_history}'")

        print("Executing 5-stage pipeline for Chest case...")
        chest_result = workflow_service.run_workflow(
            session=session,
            case_id=chest_case.case_id,
            clinical_history=chest_history,
            history_source="simulated",
            condition="Condition_D_ProposedWorkflow",
        )

        print(f"Workflow Completed in {chest_result.execution_time_seconds:.2f}s")
        print(f"  Stage 1 (Observation)   : {len(chest_result.stage1_observations.positive_findings)} positive, {len(chest_result.stage1_observations.negative_observations)} pertinent negatives")
        print(f"  Stage 2 (Localization)  : {len(chest_result.stage2_localizations.localized_findings)} anatomical findings localized")
        print(f"  Stage 3 (Context)       : {len(chest_result.stage3_context.contextualized_findings)} correlated, {len(chest_result.stage3_context.unsupported_history_claims)} unobserved history suspicions")
        print(f"  Stage 4 (Verification)  : Consistency Score: {chest_result.stage4_verifications.overall_consistency_score * 100:.1f}% ({chest_result.stage4_verifications.supported_count} supported)")
        print(f"  Stage 5 (Report)        : {len(chest_result.stage5_report.sections)} structured sections generated")

        print("\n--- GENERATED CHEST X-RAY REPORT SNIPPET ---")
        report_preview = "\n".join(chest_result.stage5_report.report_text.splitlines()[:35])
        print(report_preview)
        print("... [Full report truncated for preview] ...")

        # ── DEMO 2: FRACTURE X-RAY STUDY ──────────────────────────────────────
        print("\n" + "-" * 80)
        print("DEMO 2: FRACTURE X-RAY WORKFLOW (Domain: fracture)")
        print("-" * 80)

        frac_img_path = Path(temp_dir) / "demo_fracture.png"
        generate_synthetic_xray(frac_img_path, "fracture")

        # Create case
        frac_case = crud.create_case(session, domain=DomainType.FRACTURE)
        crud.create_image(session, frac_case.case_id, str(frac_img_path), 512, 512)
        print(f"Created Fracture Case: {frac_case.case_id} (Status: {frac_case.status.value})")

        frac_history = "45yo male fell on outstretched left arm, severe distal wrist pain."
        print(f"Simulated Clinical Context: '{frac_history}'")

        print("Executing 5-stage pipeline for Fracture case...")
        frac_result = workflow_service.run_workflow(
            session=session,
            case_id=frac_case.case_id,
            clinical_history=frac_history,
            history_source="simulated",
            condition="Condition_D_ProposedWorkflow",
        )

        print(f"Workflow Completed in {frac_result.execution_time_seconds:.2f}s")
        print(f"  Stage 1 (Observation)   : {len(frac_result.stage1_observations.positive_findings)} positive, {len(frac_result.stage1_observations.negative_observations)} pertinent negatives")
        print(f"  Stage 2 (Localization)  : {len(frac_result.stage2_localizations.localized_findings)} anatomical findings localized")
        print(f"  Stage 3 (Context)       : {len(frac_result.stage3_context.contextualized_findings)} correlated, {len(frac_result.stage3_context.unsupported_history_claims)} unobserved history suspicions")
        print(f"  Stage 4 (Verification)  : Consistency Score: {frac_result.stage4_verifications.overall_consistency_score * 100:.1f}% ({frac_result.stage4_verifications.supported_count} supported)")
        print(f"  Stage 5 (Report)        : {len(frac_result.stage5_report.sections)} structured sections generated")

        print("\n--- GENERATED FRACTURE X-RAY REPORT SNIPPET ---")
        report_preview_frac = "\n".join(frac_result.stage5_report.report_text.splitlines()[:35])
        print(report_preview_frac)
        print("... [Full report truncated for preview] ...")

        # ── DATABASE PERSISTENCE VERIFICATION ─────────────────────────────────
        print("\n" + "-" * 80)
        print("DATABASE PERSISTENCE AUDIT")
        print("-" * 80)
        cases = crud.list_cases(session)
        print(f"Total Cases in DB         : {len(cases)} (All completed: {all(c.status == CaseStatus.COMPLETED for c in cases)})")
        for c in cases:
            analyses = crud.list_analyses_by_case(session, c.case_id)
            print(f"  Case {c.case_id[:8]}... [{c.domain.value}] -> {len(analyses)} Analysis record(s)")
            if analyses:
                a = analyses[0]
                locs = crud.list_localizations_by_analysis(session, a.analysis_id)
                verifs = crud.list_verifications_by_analysis(session, a.analysis_id)
                rep = crud.get_report_by_analysis(session, a.analysis_id)
                print(f"    Analysis {a.analysis_id[:8]}... -> {len(locs)} Localizations, {len(verifs)} Verifications, Report exists: {rep is not None}")

    # Clean up temp files
    try:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    except Exception:
        pass

    print("\n" + "=" * 80)
    print("PHASE 7 FIVE-STAGE WORKFLOW DEMONSTRATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
