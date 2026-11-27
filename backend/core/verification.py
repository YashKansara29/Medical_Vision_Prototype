"""
backend/core/verification.py
============================
Phase 7 — Stage 4: Verification Engine (Is the finding supported?).

Purpose:
    Performs multi-criteria consistency checking and validation on each
    clinical finding before including it in the final diagnostic report.

Verification Dimensions:
    1. Visual Evidence Support:
       Is the finding backed by explicit descriptive observations from Stage 1?
    2. Anatomical Consistency:
       Does the localized anatomy belong to the target anatomical domain
       (e.g., lungs in chest X-ray; bones in fracture X-ray)?
    3. Laterality Concordance:
       Does the specified laterality (left/right/bilateral) match the visual
       descriptor without contradiction?
    4. Clinical Context Interpretation:
       Was the finding manufactured purely out of clinical history without visual grounding?
    5. Pertinent Negative / Contradiction Check:
       Does the finding contradict any pertinent negative observations
       (e.g., claiming "pneumothorax present" when Stage 1 recorded "lungs clear, no pneumothorax")?

Verification Statuses:
    - SUPPORTED: Fully backed by visual observation, anatomically sound, laterality concordant.
    - PARTIALLY_SUPPORTED: Visual evidence present but laterality or anatomical sub-region is ambiguous.
    - UNSUPPORTED: Lacks visual evidence, domain-discordant, or introduced purely from history.
    - UNCERTAIN: Visual evidence is equivocal, low-confidence, or obscured.
    - REQUIRES_REVIEW: Contradictory statements detected or gross clinical discrepancy.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Define enumeration types
from enum import Enum
# Provide static type hint annotations
from typing import Any, List, Optional
# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import core analysis, localization, and verification logic
from backend.core.context import Stage3ContextResult
# Import core analysis, localization, and verification logic
from backend.core.localization import LocalizedFinding, Stage2LocalizationResult
# Import core analysis, localization, and verification logic
from backend.core.observation import Stage1ObservationResult
# Import database models, CRUD helpers, and session setup
from backend.database.models import EvidenceStatus, Laterality, LocalizationStatus

logger = logging.getLogger(__name__)


class VerificationStatus(str, Enum):
    """Transparent verification outcomes for clinical findings."""
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"
    REQUIRES_REVIEW = "requires_review"

    def to_evidence_status(self) -> EvidenceStatus:
        """Maps to database EvidenceStatus model enum."""
        mapping = {
            VerificationStatus.SUPPORTED: EvidenceStatus.SUPPORTED,
            VerificationStatus.PARTIALLY_SUPPORTED: EvidenceStatus.PARTIALLY_SUPPORTED,
            VerificationStatus.UNSUPPORTED: EvidenceStatus.UNSUPPORTED,
            VerificationStatus.UNCERTAIN: EvidenceStatus.INCONCLUSIVE,
            VerificationStatus.REQUIRES_REVIEW: EvidenceStatus.UNSUPPORTED,
        }
        return mapping.get(self, EvidenceStatus.INCONCLUSIVE)


class FindingVerificationRecord(BaseModel):
    """Detailed verification audit record for an individual finding."""
    finding_id: str
    claim: str
    status: VerificationStatus
    evidence_status: EvidenceStatus
    localization_status: LocalizationStatus
    visual_support_passed: bool
    anatomical_consistency_passed: bool
    laterality_consistency_passed: bool
    context_grounding_passed: bool
    contradiction_free: bool
    verification_method: str = "deterministic_rule_crosscheck"
    audit_notes: str = ""


class Stage4VerificationResult(BaseModel):
    """
    Standardized result from Stage 4: Verification.
    """
    total_findings_evaluated: int
    supported_count: int
    partially_supported_count: int
    unsupported_count: int
    uncertain_count: int
    requires_review_count: int
    overall_consistency_score: float = Field(
        description="Ratio of supported findings to total findings (0.0 to 1.0)",
    )
    records: List[FindingVerificationRecord] = Field(default_factory=list)
    unsupported_claims_flagged: List[str] = Field(default_factory=list)
    verification_disclaimer: str = Field(
        default="Verification is performed using deterministic consistency checks and rule cross-checking. Gemini is NOT an independent medical verifier or clinical authority.",
    )


class ConsistencyVerifier:
    """
    Stage 4 Processor: Validates findings across observations, localizations, and context.
    """

    @classmethod
    def verify(
        cls,
        observations: Stage1ObservationResult,
        localizations: Stage2LocalizationResult,
        context: Stage3ContextResult,
        domain: str,
    ) -> Stage4VerificationResult:
        """
        Executes multi-criteria deterministic verification across all clinical findings.
        """
        domain_norm = domain.lower()
        records: List[FindingVerificationRecord] = []
        unsupported_flags: List[str] = []

        total = len(localizations.localized_findings)
        if total == 0:
            return Stage4VerificationResult(
                total_findings_evaluated=0,
                supported_count=0,
                partially_supported_count=0,
                unsupported_count=0,
                uncertain_count=0,
                requires_review_count=0,
                overall_consistency_score=1.0,
                records=[],
                unsupported_claims_flagged=[],
            )

        for lf in localizations.localized_findings:
            label = lf.label
            claim = f"{label} in {lf.anatomical_region}"
            desc = lf.visual_description.lower()
            label_lower = label.lower()
            anat_lower = lf.anatomical_region.lower()

            audit_reasons: List[str] = []

            # Check 1: Visual Support
            # Must have non-empty visual description and not be marked completely empty
            has_visual_support = bool(desc.strip()) and len(desc) > 5
            if not has_visual_support:
                audit_reasons.append("Lacks explicit descriptive visual features from Stage 1.")

            # Check 2: Anatomical Consistency with Domain
            anat_consistent = True
            if domain_norm == "chest":
                discordant_bones = ["femur", "tibia", "fibula", "patella", "radius", "ulna", "scaphoid", "foot", "wrist", "hand", "finger", "toe", "ankle", "knee", "extrathoracic"]
                if any(bone in anat_lower or bone in label_lower for bone in discordant_bones):
                    anat_consistent = False
                    audit_reasons.append(f"Anatomical region '{lf.anatomical_region}' / finding '{label}' is discordant with Chest X-ray domain.")
            elif domain_norm == "fracture":
                # Pulmonary/mediastinal findings are discordant for musculoskeletal fracture X-rays
                discordant_chest = ["lung", "pleura", "cardiomegaly", "mediastinum", "infiltrate", "pneumothorax"]
                if any(term in anat_lower or term in label_lower for term in discordant_chest):
                    anat_consistent = False
                    audit_reasons.append(f"Finding '{label}' is discordant with Fracture X-ray domain.")

            # Check 3: Laterality Consistency
            lat_consistent = True
            if lf.laterality == Laterality.LEFT and "right" in desc and "left" not in desc:
                lat_consistent = False
                audit_reasons.append("Laterality conflict: assigned 'left' but visual text mentions 'right'.")
            elif lf.laterality == Laterality.RIGHT and "left" in desc and "right" not in desc:
                lat_consistent = False
                audit_reasons.append("Laterality conflict: assigned 'right' but visual text mentions 'left'.")

            # Check 4: Context Grounding (Anti-Hallucination)
            # Check if this finding was flagged as an unobserved clinical suspicion in Stage 3
            context_grounded = True
            for unsupp in context.unsupported_history_claims:
                if label_lower in unsupp.lower():
                    context_grounded = False
                    audit_reasons.append(f"Finding matches clinical suspicion that was explicitly ruled unobserved: {unsupp}")

            # Check 5: Contradiction Check with Pertinent Negatives
            contradiction_free = True
            for neg in observations.negative_observations:
                neg_lower = neg.lower()
                # If negative explicitly covers this label
                if label_lower in neg_lower and any(w in neg_lower for w in ["no", "normal", "clear", "intact", "without"]):
                    contradiction_free = False
                    audit_reasons.append(f"Contradicts recorded pertinent negative: '{neg}'.")

            # Determine Verification Status
            status: VerificationStatus
            loc_status: LocalizationStatus = LocalizationStatus.CONCORDANT

            if not contradiction_free or not anat_consistent:
                status = VerificationStatus.REQUIRES_REVIEW
                loc_status = LocalizationStatus.DISCORDANT
                unsupported_flags.append(f"{claim}: {'; '.join(audit_reasons)}")
            elif not has_visual_support or not context_grounded:
                status = VerificationStatus.UNSUPPORTED
                loc_status = LocalizationStatus.DISCORDANT
                unsupported_flags.append(f"{claim}: {'; '.join(audit_reasons)}")
            elif not lat_consistent:
                status = VerificationStatus.PARTIALLY_SUPPORTED
                loc_status = LocalizationStatus.DISCORDANT
            elif any(unc in desc for unc in ["possible", "equivocal", "subtle", "low confidence", "cannot exclude"]):
                status = VerificationStatus.UNCERTAIN
            else:
                status = VerificationStatus.SUPPORTED

            evidence_stat = status.to_evidence_status()
            note = "; ".join(audit_reasons) if audit_reasons else "All 5 consistency checks passed."

            records.append(
                FindingVerificationRecord(
                    finding_id=lf.finding_id,
                    claim=claim,
                    status=status,
                    evidence_status=evidence_stat,
                    localization_status=loc_status,
                    visual_support_passed=has_visual_support,
                    anatomical_consistency_passed=anat_consistent,
                    laterality_consistency_passed=lat_consistent,
                    context_grounding_passed=context_grounded,
                    contradiction_free=contradiction_free,
                    verification_method="deterministic_rule_crosscheck",
                    audit_notes=note,
                )
            )

        # Count tallies
        supp = sum(1 for r in records if r.status == VerificationStatus.SUPPORTED)
        part = sum(1 for r in records if r.status == VerificationStatus.PARTIALLY_SUPPORTED)
        unsupp = sum(1 for r in records if r.status == VerificationStatus.UNSUPPORTED)
        unc = sum(1 for r in records if r.status == VerificationStatus.UNCERTAIN)
        req = sum(1 for r in records if r.status == VerificationStatus.REQUIRES_REVIEW)

        consistency_score = round((supp + 0.5 * part) / max(total, 1), 3)

        return Stage4VerificationResult(
            total_findings_evaluated=total,
            supported_count=supp,
            partially_supported_count=part,
            unsupported_count=unsupp,
            uncertain_count=unc,
            requires_review_count=req,
            overall_consistency_score=consistency_score,
            records=records,
            unsupported_claims_flagged=unsupported_flags,
        )
