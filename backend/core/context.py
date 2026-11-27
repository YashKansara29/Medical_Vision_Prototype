"""
backend/core/context.py
=======================
Phase 7 — Stage 3: Clinical Context Integration (What does the history tell us?).

Purpose:
    Contextualizes visual observations using patient clinical background
    (e.g., presenting complaints, trauma mechanism, prior history, age/sex)
    while enforcing strict anti-hallucination guardrails.

Scientific & Anti-Hallucination Guardrails:
    1. Visual Primacy (Evidence-First):
       Clinical history CANNOT manufacture or inject radiographic findings that
       have no visual evidence in Stage 1 observations.
       For instance, if clinical history states "Fall from ladder, suspected hip fracture"
       but Stage 1 shows normal pelvic anatomy, the history remains an indication,
       and NO fracture finding is created.
    2. Provenance Tracking:
       Explicitly tracks whether history is:
       - 'real': Genuine clinical history notes.
       - 'simulated': Synthetic clinical context created for experimental ablation.
       - 'none': Uncontextualized baseline study.
    3. Separation of Context from Evidence:
       Distinguishes:
       - Primary image evidence (what is seen).
       - Clinical context (why the scan was ordered, what was suspected).
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, List, Optional
# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import core analysis, localization, and verification logic
from backend.core.localization import LocalizedFinding, Stage2LocalizationResult
# Import core analysis, localization, and verification logic
from backend.core.observation import Stage1ObservationResult
# Import database models, CRUD helpers, and session setup
from backend.database.models import HistorySourceType

logger = logging.getLogger(__name__)


class ContextualizedFinding(BaseModel):
    """A finding correlated with clinical history while preserving visual grounding."""
    finding_id: str
    label: str
    anatomical_region: str
    visual_evidence: str
    clinical_correlation: str = Field(
        default="",
        description="Explanation of how clinical history correlates with or explains this finding",
    )
    is_visually_supported: bool = Field(
        default=True,
        description="True if finding is grounded in visual image observation",
    )
    history_concordance: str = Field(
        default="neutral",
        description="'concordant' (matches symptoms), 'discordant' (conflicts), 'incidental' (unrelated finding), or 'neutral' (no history provided)",
    )


class Stage3ContextResult(BaseModel):
    """
    Standardized result from Stage 3: Clinical Context Integration.
    """
    has_history: bool
    history_text: str = ""
    source_type: HistorySourceType = HistorySourceType.NONE
    contextualized_findings: List[ContextualizedFinding] = Field(default_factory=list)
    unsupported_history_claims: List[str] = Field(
        default_factory=list,
        description="Pathologies mentioned in history that were NOT observed visually (anti-hallucination audit)",
    )
    clinical_summary: str = Field(
        default="No clinical history provided; report grounded solely on visual evidence.",
    )


class ClinicalContextIntegrator:
    """
    Stage 3 Processor: Correlates visual observations with clinical background.
    """

    # Primary radiographic pathology diagnostic entities to check against visual observations
    RELEVANT_PATHOLOGY_TERMS = [
        "fracture", "pneumothorax", "effusion", "pneumonia", "consolidation",
        "cardiomegaly", "dislocation", "edema", "hemothorax", "atelectasis"
    ]

    @classmethod
    def integrate(
        cls,
        observations: Stage1ObservationResult,
        localizations: Stage2LocalizationResult,
        clinical_history: Optional[str] = None,
        source_type: HistorySourceType | str = HistorySourceType.NONE,
    ) -> Stage3ContextResult:
        """
        Integrates clinical history with visual observations from Stages 1 and 2.
        """
        src_enum = HistorySourceType(source_type) if isinstance(source_type, str) else source_type

        # Check if clinical history is present
        hist_clean = (clinical_history or "").strip()
        if not hist_clean or src_enum == HistorySourceType.NONE:
            # Baseline uncontextualized pass
            contextualized = [
                ContextualizedFinding(
                    finding_id=lf.finding_id,
                    label=lf.label,
                    anatomical_region=lf.anatomical_region,
                    visual_evidence=lf.visual_description,
                    clinical_correlation="Evaluated without clinical history (direct visual analysis).",
                    is_visually_supported=True,
                    history_concordance="neutral",
                )
                for lf in localizations.localized_findings
            ]
            return Stage3ContextResult(
                has_history=False,
                history_text="",
                source_type=HistorySourceType.NONE,
                contextualized_findings=contextualized,
                unsupported_history_claims=[],
                clinical_summary="No clinical history provided; findings reflect unassisted visual evidence.",
            )

        # Context is present: correlate findings
        hist_lower = hist_clean.lower()
        contextualized: List[ContextualizedFinding] = []
        observed_labels = [lf.label.lower() for lf in localizations.localized_findings]

        # Correlate each localized finding with history
        for lf in localizations.localized_findings:
            label_lower = lf.label.lower()
            region_lower = lf.anatomical_region.lower()

            concordance = "neutral"
            correlation_note = ""

            # Check for direct or indirect mentions in history
            words_in_label = [w for w in label_lower.split() if len(w) > 3]
            is_mentioned = any(w in hist_lower for w in words_in_label) or any(w in hist_lower for w in region_lower.split() if len(w) > 3)

            if is_mentioned:
                concordance = "concordant"
                correlation_note = f"Visual finding '{lf.label}' correlates directly with presenting clinical history."
            elif any(symptom in hist_lower for symptom in ["pain", "trauma", "fall", "cough", "fever", "dyspnea"]):
                concordance = "concordant"
                correlation_note = f"Finding is consistent with clinical presentation of symptoms."
            else:
                concordance = "incidental"
                correlation_note = f"Finding appears incidental to primary presenting complaint."

            contextualized.append(
                ContextualizedFinding(
                    finding_id=lf.finding_id,
                    label=lf.label,
                    anatomical_region=lf.anatomical_region,
                    visual_evidence=lf.visual_description,
                    clinical_correlation=correlation_note,
                    is_visually_supported=True,
                    history_concordance=concordance,
                )
            )

        # Anti-hallucination check: detect suspected pathologies in history NOT seen on image
        unsupported_suspicions: List[str] = []
        for term in cls.RELEVANT_PATHOLOGY_TERMS:
            if term in hist_lower:
                # Check if this suspected entity was found visually
                matching_visual = any(term in ol or term in lf.visual_description.lower() for ol, lf in zip(observed_labels, localizations.localized_findings))
                if not matching_visual:
                    # Check negative observations from Stage 1 to confirm pertinent negative
                    pertinent_neg = [neg for neg in observations.negative_observations if term in neg.lower()]
                    if pertinent_neg:
                        unsupported_suspicions.append(
                            f"Clinical suspicion of '{term}' is NOT observed on image (confirmed negative: '{pertinent_neg[0]}')."
                        )
                    else:
                        unsupported_suspicions.append(
                            f"Clinical history mentions '{term}', but no visual evidence was detected in image observations."
                        )

        summary = (
            f"Clinical Context ({src_enum.value.capitalize()}): '{hist_clean}'. "
            f"{len(contextualized)} visual findings correlated. "
            f"{len(unsupported_suspicions)} unobserved clinical suspicions isolated."
        )

        return Stage3ContextResult(
            has_history=True,
            history_text=hist_clean,
            source_type=src_enum,
            contextualized_findings=contextualized,
            unsupported_history_claims=unsupported_suspicions,
            clinical_summary=summary,
        )
