"""
backend/core/observation.py
===========================
Phase 7 — Stage 1: Visual Evidence Observation (What is visible?).

Purpose:
    Extracts structured observations from preprocessed X-ray images using
    the pretrained Gemini multimodal model.

Principles:
    1. Visual Evidence Grounding:
       Observations are strictly grounded in visible radiographic features.
       The model is directed to avoid inventing findings without visual support.
    2. Categorization:
       Separates observations into:
       - positive_findings: Evidence of radiographic pathology or abnormality.
       - negative_observations: Pertinent negative findings (e.g. no pneumothorax,
         no cortical discontinuity).
       - uncertain_observations: Equivocal or partially obscured findings.
    3. Dual Domain Specialization:
       - Chest X-rays: Lungs, pleura, cardiac silhouette, mediastinum, bony thorax.
       - Fracture X-rays: Specific bone cortices, joint alignment, soft tissues.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Import symbols from dataclasses
from dataclasses import dataclass, field
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, List, Optional, Union

# Perform numerical array and matrix operations
import numpy as np
# Load, inspect, and convert standard image formats
from PIL import Image as PILImage
# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import Gemini AI client, prompts, and response parsers
from backend.ai.gemini_client import GeminiClient, gemini_client
# Import Gemini AI client, prompts, and response parsers
from backend.ai.response_parser import StructuredXRayReport

logger = logging.getLogger(__name__)


class FindingObservation(BaseModel):
    """Granular observation item extracted during Stage 1."""
    finding_id: str = Field(description="Unique identifier for the finding")
    label: str = Field(description="Pathology or feature name (e.g. 'Cardiomegaly', 'Distal Radius Fracture')")
    visual_description: str = Field(description="Detailed visual evidence (density, margin, contour, size)")
    category: str = Field(
        default="positive",
        description="Category: 'positive' (abnormality), 'negative' (pertinent negative), or 'uncertain'",
    )
    confidence: str = Field(default="medium", description="Confidence level: high, medium, low")
    anatomical_region: str = Field(default="", description="Specific anatomical location")
    laterality: str = Field(default="none", description="left, right, bilateral, midline, none, unknown")
    bounding_box: Optional[List[float]] = Field(
        default=None,
        description="Optional [ymin, xmin, ymax, xmax] normalized [0, 1000] bounding coordinates from VLM",
    )


class Stage1ObservationResult(BaseModel):
    """
    Standardized result from Stage 1: Observation.
    """
    domain: str = Field(description="'chest' or 'fracture'")
    positive_findings: List[FindingObservation] = Field(default_factory=list)
    negative_observations: List[str] = Field(default_factory=list)
    uncertain_observations: List[str] = Field(default_factory=list)
    anatomical_region_observed: str = Field(description="Primary anatomical region identified")
    technical_quality_notes: List[str] = Field(default_factory=list)
    raw_observations: List[str] = Field(default_factory=list)
    model_version: str
    prompt_version: str


class ObservationExtractor:
    """
    Stage 1 Processor: Extracts visual observations from X-ray imagery.
    """

    def __init__(self, client: Optional[GeminiClient] = None):
        """Initialize the instance."""
        self.client = client or gemini_client

    def extract(
        self,
        image_input: Union[str, Path, PILImage.Image, np.ndarray],
        domain: str,
        condition: str = "Condition_C_StructuredObservation",
        clinical_history: Optional[str] = None,
        history_source: str = "none",
    ) -> Stage1ObservationResult:
        """
        Executes Stage 1 visual observation pass.
        """
        domain_norm = domain.lower().strip()
        if domain_norm not in ("chest", "fracture"):
            raise ValueError(f"Unsupported domain '{domain}'. Must be 'chest' or 'fracture'.")

        # Invoke Gemini multimodal inference
        generation_result = self.client.generate_report(
            image_input=image_input,
            domain=domain_norm,
            condition=condition,
            clinical_history=clinical_history,
            history_source=history_source,
        )

        parsed_report: StructuredXRayReport = generation_result.report

        # Separate positive, negative, and uncertain findings
        positives: List[FindingObservation] = []
        negatives: List[str] = []
        uncertains: List[str] = []

        # Process structured findings
        for idx, f in enumerate(parsed_report.findings):
            fid = getattr(f, "finding_id", None) or f"find-{idx+1:02d}"
            fname = getattr(f, "finding_name", "") or getattr(f, "label", f"Finding {idx+1}")
            vdesc = getattr(f, "supporting_visual_description", "") or getattr(f, "visual_description", "")
            anat_reg = getattr(f, "anatomical_region", "") or getattr(f, "anatomical_location", "")
            lat_val = f.laterality.value if hasattr(getattr(f, "laterality", None), "value") else str(getattr(f, "laterality", "none"))
            conf = f.confidence.value if hasattr(f.confidence, "value") else str(f.confidence)

            label_lower = fname.lower()
            desc_lower = vdesc.lower()

            # Classify based on linguistic cues and confidence
            is_negation = any(neg in desc_lower or neg in label_lower for neg in ["no evidence", "normal", "clear", "unremarkable", "intact", "no fracture", "no pneumothorax"])
            is_uncertain = conf.lower() in ("low", "uncertain") or any(unc in desc_lower for unc in ["possible", "suspected", "equivocal", "borderline", "cannot exclude", "subtle"])

            if is_negation:
                negatives.append(f"{fname}: {vdesc}")
            elif is_uncertain:
                uncertains.append(f"{fname}: {vdesc}")
                positives.append(
                    FindingObservation(
                        finding_id=fid,
                        label=fname,
                        visual_description=vdesc,
                        category="uncertain",
                        confidence=conf,
                        anatomical_region=anat_reg,
                        laterality=lat_val,
                    )
                )
            else:
                positives.append(
                    FindingObservation(
                        finding_id=fid,
                        label=fname,
                        visual_description=vdesc,
                        category="positive",
                        confidence=conf,
                        anatomical_region=anat_reg,
                        laterality=lat_val,
                    )
                )

        # Process observations list from report
        for obs in parsed_report.observations:
            obs_lower = obs.lower()
            if any(neg in obs_lower for neg in ["no ", "normal", "clear", "without", "absent", "intact"]):
                if obs not in negatives:
                    negatives.append(obs)
            elif any(unc in obs_lower for unc in ["possible", "subtle", "equivocal", "questionable"]):
                if obs not in uncertains:
                    uncertains.append(obs)

        # Technical quality & limitations
        quality_notes = list(parsed_report.limitations)
        if parsed_report.uncertainty_notes:
            quality_notes.append(parsed_report.uncertainty_notes)

        anat_region = "Thorax / Lungs" if domain_norm == "chest" else "Musculoskeletal / Bone"
        if parsed_report.findings:
            anat_region = getattr(parsed_report.findings[0], "anatomical_region", anat_region)

        return Stage1ObservationResult(
            domain=domain_norm,
            positive_findings=positives,
            negative_observations=negatives,
            uncertain_observations=uncertains,
            anatomical_region_observed=anat_region,
            technical_quality_notes=quality_notes,
            raw_observations=parsed_report.observations,
            model_version=generation_result.model_version,
            prompt_version=generation_result.prompt_version,
        )
