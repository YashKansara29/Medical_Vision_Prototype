"""
backend/core/report_generator.py
================================
Phase 7 — Stage 5: Structured Report Generation (What is the final result?).

Purpose:
    Synthesizes verified visual evidence, anatomical localizations, clinical
    context, and audit checks into a transparent, structured diagnostic report.

Scientific & Reporting Guarantees:
    1. Zero Fabrication (Evidence-First):
       Only findings verified in Stage 4 as SUPPORTED, PARTIALLY_SUPPORTED,
       or UNCERTAIN (with explicit caveats) are included in the final report.
       UNSUPPORTED or CONTRADICTED claims are omitted or flagged under verification audit.
    2. Transparent 8-Section Structure:
       - 1. Examination Information
       - 2. Image Observations
       - 3. Anatomical Localization
       - 4. Relevant Clinical Context
       - 5. Verification Results
       - 6. Final Findings
       - 7. Impression
       - 8. Limitations & Diagnostic Uncertainty
    3. Stated Uncertainty:
       When evidence is equivocal, low-confidence, or obscured by technical
       factors, the report explicitly states uncertainty rather than guessing.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Provide static type hint annotations
from typing import Any, List, Optional
# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import core analysis, localization, and verification logic
from backend.core.context import Stage3ContextResult
# Import core analysis, localization, and verification logic
from backend.core.localization import Stage2LocalizationResult
# Import core analysis, localization, and verification logic
from backend.core.observation import Stage1ObservationResult
# Import core analysis, localization, and verification logic
from backend.core.verification import Stage4VerificationResult, VerificationStatus

logger = logging.getLogger(__name__)


class StructuredSection(BaseModel):
    """An individual section of the structured clinical report."""
    title: str
    content: str
    items: List[str] = Field(default_factory=list)


class Stage5ReportResult(BaseModel):
    """
    Standardized final result from Stage 5: Report Generation.
    """
    case_id: str
    domain: str
    created_at: datetime
    model_version: str
    prompt_version: str
    report_text: str = Field(description="Formatted markdown/clinical report text")
    findings_summary: List[str] = Field(default_factory=list)
    impressions_summary: List[str] = Field(default_factory=list)
    uncertainty_notes: str = ""
    verification_summary: str = ""
    is_verified: bool = True
    sections: List[StructuredSection] = Field(default_factory=list)


class ReportGenerator:
    """
    Stage 5 Processor: Compiles verified analysis into an evidence-based report.
    """

    @classmethod
    def generate(
        cls,
        case_id: str,
        domain: str,
        observations: Stage1ObservationResult,
        localizations: Stage2LocalizationResult,
        context: Stage3ContextResult,
        verifications: Stage4VerificationResult,
        model_version: str = "gemini-2.5-flash",
        prompt_version: str = "v1.0",
    ) -> Stage5ReportResult:
        """
        Compiles the complete 8-section structured clinical report.
        """
        domain_title = "Chest X-Ray" if domain.lower() == "chest" else "Musculoskeletal Fracture X-Ray"
        now_utc = datetime.now(timezone.utc)
        timestamp_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

        # ── 1. Examination Information ─────────────────────────────────────────
        exam_lines = [
            f"- Study Case ID: {case_id}",
            f"- Clinical Domain: {domain_title}",
            f"- Examination Modality: Plain Radiography (X-Ray)",
            f"- AI Foundation Model: {model_version}",
            f"- Prompt Architecture: {prompt_version} (5-Stage Evidence Workflow)",
            f"- Analysis Timestamp: {timestamp_str}",
        ]

        # ── 2. Image Observations ─────────────────────────────────────────────
        obs_lines = []
        if observations.positive_findings:
            obs_lines.append("**Visual Abnormalities Identified:**")
            for pf in observations.positive_findings:
                obs_lines.append(f"  • {pf.label}: {pf.visual_description} (Confidence: {pf.confidence})")
        else:
            obs_lines.append("**Visual Abnormalities:** No definite radiographic abnormality detected.")

        if observations.negative_observations:
            obs_lines.append("\n**Pertinent Negative Observations:**")
            for neg in observations.negative_observations[:5]:
                obs_lines.append(f"  • {neg}")

        if observations.technical_quality_notes:
            obs_lines.append("\n**Technical Quality & Limitations:**")
            for qual in observations.technical_quality_notes:
                obs_lines.append(f"  • {qual}")

        # ── 3. Anatomical Localization ─────────────────────────────────────────
        loc_lines = []
        if localizations.localized_findings:
            for lf in localizations.localized_findings:
                lat_str = lf.laterality.value.capitalize() if lf.laterality.value != "none" else "Midline/Axial"
                coords_str = f"[{lf.coordinates[0]:.2f}, {lf.coordinates[1]:.2f}, {lf.coordinates[2]:.2f}, {lf.coordinates[3]:.2f}]"
                loc_lines.append(
                    f"- **{lf.label}**: Anatomical Region: {lf.anatomical_region} | Laterality: {lat_str} | Approximate ROI: {coords_str} *(AI approximation)*"
                )
        else:
            loc_lines.append("- No focal pathology localized to specific anatomical coordinates.")

        loc_lines.append(f"\n*Note: {localizations.disclaimer}*")

        # ── 4. Clinical Context ───────────────────────────────────────────────
        context_lines = []
        if context.has_history:
            src_str = context.source_type.value.capitalize()
            context_lines.append(f"- **Patient Indication / History ({src_str})**: {context.history_text}")
            for cf in context.contextualized_findings:
                if cf.clinical_correlation:
                    context_lines.append(f"  • {cf.label}: {cf.clinical_correlation} ({cf.history_concordance})")
            if context.unsupported_history_claims:
                context_lines.append("\n**Anti-Hallucination Audit (Unobserved Suspicions):**")
                for unsupp in context.unsupported_history_claims:
                    context_lines.append(f"  • {unsupp}")
        else:
            context_lines.append("- No clinical history provided. Analysis evaluated purely on objective radiographic evidence.")

        # ── 5. Verification Audit Results ─────────────────────────────────────
        verif_lines = [
            f"- **Overall Consistency Score**: {verifications.overall_consistency_score * 100:.1f}%",
            f"- **Findings Evaluated**: {verifications.total_findings_evaluated} (Supported: {verifications.supported_count}, Partially Supported: {verifications.partially_supported_count}, Unsupported: {verifications.unsupported_count}, Uncertain: {verifications.uncertain_count})",
        ]
        for rec in verifications.records:
            status_badge = rec.status.value.upper()
            verif_lines.append(f"  • [{status_badge}] {rec.claim}: {rec.audit_notes}")

        if verifications.unsupported_claims_flagged:
            verif_lines.append("\n**Flagged Inconsistencies / Excluded Claims:**")
            for flag in verifications.unsupported_claims_flagged:
                verif_lines.append(f"  • {flag}")

        verif_lines.append(f"\n*{verifications.verification_disclaimer}*")

        # ── 6. Final Verified Findings ─────────────────────────────────────────
        findings_lines = []
        final_findings_summary = []

        # Only include findings that passed verification (supported, partially supported, or flagged uncertain)
        valid_records = {r.finding_id: r for r in verifications.records if r.status in (VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED, VerificationStatus.UNCERTAIN)}

        for lf in localizations.localized_findings:
            if lf.finding_id in valid_records:
                rec = valid_records[lf.finding_id]
                lat_text = f" ({lf.laterality.value})" if lf.laterality.value not in ("none", "unknown") else ""
                item_text = f"{lf.label}{lat_text} in {lf.anatomical_region}: {lf.visual_description}"
                if rec.status == VerificationStatus.UNCERTAIN:
                    item_text += " [Uncertain / Equivocal]"
                findings_lines.append(f"- {item_text}")
                final_findings_summary.append(f"{lf.label} ({lf.anatomical_region})")

        if not findings_lines:
            findings_lines.append("- No confirmed abnormal radiographic findings.")
            final_findings_summary.append("Normal Study")

        # ── 7. Diagnostic Impression ──────────────────────────────────────────
        impressions_lines = []
        impressions_summary = []

        if final_findings_summary == ["Normal Study"]:
            impressions_lines.append(f"1. No acute {domain.lower()} radiographic abnormality.")
            impressions_summary.append(f"No acute {domain.lower()} abnormality.")
        else:
            for idx, f_item in enumerate(final_findings_summary, 1):
                impressions_lines.append(f"{idx}. {f_item} as described above.")
                impressions_summary.append(f_item)

        if context.has_history:
            impressions_lines.append(f"\nClinical Correlation: Correlate with patient's presenting symptoms: {context.history_text}.")

        # ── 8. Limitations & Diagnostic Uncertainty ────────────────────────────
        limitations_lines = []
        if observations.technical_quality_notes:
            for tq in observations.technical_quality_notes:
                limitations_lines.append(f"- Technical Limitation: {tq}")
        if verifications.uncertain_count > 0:
            limitations_lines.append(f"- Diagnostic Uncertainty: {verifications.uncertain_count} finding(s) exhibited equivocal or low-confidence visual features.")
        limitations_lines.append("- Academic Research Notice: This structured report is generated by an experimental research AI workflow. It is NOT validated for primary clinical diagnosis or autonomous patient management.")

        uncertainty_notes_str = "\n".join(limitations_lines)
        verification_summary_str = f"Score: {verifications.overall_consistency_score * 100:.1f}% ({verifications.supported_count}/{verifications.total_findings_evaluated} supported)"

        # ── Build Full Report Markdown ────────────────────────────────────────
        full_report_md = f"""# Structured Radiographic Diagnostic Report
**Domain**: {domain_title} | **Case ID**: `{case_id}`

---

### 1. EXAMINATION INFORMATION
{chr(10).join(exam_lines)}

---

### 2. IMAGE OBSERVATIONS
{chr(10).join(obs_lines)}

---

### 3. ANATOMICAL LOCALIZATION
{chr(10).join(loc_lines)}

---

### 4. RELEVANT CLINICAL CONTEXT
{chr(10).join(context_lines)}

---

### 5. VERIFICATION RESULTS
{chr(10).join(verif_lines)}

---

### 6. FINAL FINDINGS
{chr(10).join(findings_lines)}

---

### 7. IMPRESSION
{chr(10).join(impressions_lines)}

---

### 8. LIMITATIONS AND UNCERTAINTY
{uncertainty_notes_str}
"""

        sections = [
            StructuredSection(title="1. Examination Information", content="\n".join(exam_lines), items=exam_lines),
            StructuredSection(title="2. Image Observations", content="\n".join(obs_lines), items=obs_lines),
            StructuredSection(title="3. Anatomical Localization", content="\n".join(loc_lines), items=loc_lines),
            StructuredSection(title="4. Relevant Clinical Context", content="\n".join(context_lines), items=context_lines),
            StructuredSection(title="5. Verification Results", content="\n".join(verif_lines), items=verif_lines),
            StructuredSection(title="6. Final Findings", content="\n".join(findings_lines), items=findings_lines),
            StructuredSection(title="7. Impression", content="\n".join(impressions_lines), items=impressions_lines),
            StructuredSection(title="8. Limitations and Uncertainty", content=uncertainty_notes_str, items=limitations_lines),
        ]

        return Stage5ReportResult(
            case_id=case_id,
            domain=domain,
            created_at=now_utc,
            model_version=model_version,
            prompt_version=prompt_version,
            report_text=full_report_md.strip(),
            findings_summary=final_findings_summary,
            impressions_summary=impressions_summary,
            uncertainty_notes=uncertainty_notes_str,
            verification_summary=verification_summary_str,
            is_verified=verifications.overall_consistency_score >= 0.5,
            sections=sections,
        )
