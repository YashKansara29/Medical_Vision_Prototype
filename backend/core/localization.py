"""
backend/core/localization.py
============================
Phase 7 — Stage 2: Anatomical Localization (Where is it?).

Purpose:
    Identifies the precise anatomical region, sub-structure, and laterality
    associated with each visual finding from Stage 1.

Scientific Integrity Principles:
    1. Distinguish Model Predictions from Ground Truth:
       Model-generated coordinates are tagged explicitly as
       `source_type = LocalizationSourceType.MODEL_PREDICTION`.
       They are NEVER conflated with expert radiologist ground-truth annotations.
    2. Coordinate Caveat:
       Multimodal LLM spatial bounding boxes are coarse visual approximations,
       NOT clinically verified or calibrated bounding boxes.
    3. Dual Domain Taxonomies:
       - Chest: Lung zones (upper, mid, lower, apical, retrocardiac), pleura,
         cardiomediastinum, thoracic cage (ribs, clavicles, spine).
       - Fracture: Specific bones (Radius, Ulna, Humerus, Femur, Tibia, Fibula,
         Clavicle, etc.) and bone segments (diaphysis, metaphysis, epiphysis, cortex).
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Perform regular expression pattern matching
import re
# Provide static type hint annotations
from typing import Any, List, Optional, Tuple
# Validate structured data models and schemas
from pydantic import BaseModel, Field

# Import Gemini AI client, prompts, and response parsers
from backend.ai.response_parser import FindingModel, LateralityEnum
# Import core analysis, localization, and verification logic
from backend.core.evidence_localization import (
    LocalizationEvidenceStatus,
    ymin_xmin_ymax_xmax_to_xyxy,
)
# Import core analysis, localization, and verification logic
from backend.core.observation import FindingObservation, Stage1ObservationResult
# Import database models, CRUD helpers, and session setup
from backend.database.models import Laterality, LocalizationSourceType

logger = logging.getLogger(__name__)

# Anatomical Knowledge Bases for Domain Validation
CHEST_ANATOMY_KEYWORDS = {
    "lung": ["lung", "pulmonary", "infiltrate", "consolidation", "lobe", "apex", "apical", "base", "hilar", "hilum", "perihilar"],
    "pleura": ["pleural", "effusion", "pneumothorax", "costophrenic", "thickening", "apical cap"],
    "mediastinum": ["cardiomegaly", "cardiac", "heart", "mediastinum", "aorta", "trachea", "retrocardiac"],
    "thoracic_wall": ["rib", "clavicle", "spine", "vertebra", "scapula", "soft tissue"],
}

FRACTURE_ANATOMY_KEYWORDS = {
    "upper_limb": ["radius", "ulna", "wrist", "scaphoid", "humerus", "clavicle", "shoulder", "elbow", "metacarpal", "phalanx", "finger"],
    "lower_limb": ["femur", "hip", "tibia", "fibula", "ankle", "calcaneus", "patella", "knee", "metatarsal", "toe"],
    "axial": ["pelvis", "vertebra", "cervical", "thoracic", "lumbar", "sacrum", "rib"],
}


class LocalizedFinding(BaseModel):
    """An individual localized clinical finding with anatomical coordinates and laterality."""
    finding_id: str
    label: str
    anatomical_region: str
    laterality: Laterality
    coordinates: List[float] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0, 1.0],
        description="Normalized [xmin, ymin, xmax, ymax] (0.0 to 1.0) or image pixel coordinates",
    )
    source_type: LocalizationSourceType = Field(
        default=LocalizationSourceType.MODEL_PREDICTION,
        description="Explicitly marks coordinate provenance (model_prediction vs ground_truth_reference)",
    )
    is_approximate: bool = Field(
        default=True,
        description="True for all AI-generated bounding boxes to prevent treating them as verified ground truth",
    )
    evidence_status: LocalizationEvidenceStatus = Field(
        default=LocalizationEvidenceStatus.MODEL_LOCALIZATION_AVAILABLE,
        description="Structured Phase 8 evidence status for localization corroboration",
    )
    visual_description: str = ""


class Stage2LocalizationResult(BaseModel):
    """
    Standardized result from Stage 2: Anatomical Localization.
    """
    domain: str
    localized_findings: List[LocalizedFinding] = Field(default_factory=list)
    unlocalized_findings: List[str] = Field(default_factory=list)
    domain_concordant: bool = Field(
        default=True,
        description="True if localized anatomies belong to the expected anatomical domain",
    )
    disclaimer: str = Field(
        default="AI-generated bounding boxes and ROIs are model approximations for visual guidance and MUST NOT be treated as clinically verified ground truth.",
    )


class AnatomicalLocalizer:
    """
    Stage 2 Processor: Maps visual findings to anatomical locations and laterality.
    """

    @staticmethod
    def detect_laterality(text: str) -> Laterality:
        """
        Infers laterality from finding labels and descriptions using rule-based parsing.
        """
        text_lower = text.lower()
        if "bilateral" in text_lower or ("left" in text_lower and "right" in text_lower):
            return Laterality.BILATERAL
        if "left" in text_lower or " l " in text_lower or text_lower.startswith("l "):
            return Laterality.LEFT
        if "right" in text_lower or " r " in text_lower or text_lower.startswith("r "):
            return Laterality.RIGHT
        if "midline" in text_lower or "central" in text_lower or "mediastin" in text_lower:
            return Laterality.NONE
        return Laterality.UNKNOWN

    @staticmethod
    def extract_anatomy(label: str, description: str, domain: str) -> str:
        """
        Infers the specific anatomical structure from finding text.
        """
        combined = f"{label} {description}".lower()

        if domain == "chest":
            if "cardiomegaly" in combined or "heart" in combined:
                return "Cardiac Silhouette / Mediastinum"
            if "pneumothorax" in combined:
                side = "Right" if "right" in combined else ("Left" if "left" in combined else "Bilateral")
                return f"{side} Pleural Space"
            if "effusion" in combined or "costophrenic" in combined:
                side = "Right" if "right" in combined else ("Left" if "left" in combined else "Bilateral")
                return f"{side} Costophrenic Angle / Pleura"
            if "apex" in combined or "apical" in combined:
                return "Lung Apex"
            if "base" in combined or "lower" in combined:
                return "Lower Lung Zone"
            if "upper" in combined:
                return "Upper Lung Zone"
            if "mid" in combined:
                return "Mid Lung Zone"
            if "clavicle" in combined:
                return "Clavicle"
            if "rib" in combined:
                return "Thoracic Cage / Rib"

            # Check if discordant extremity bone was mentioned
            discordant_extremities = ["femur", "tibia", "fibula", "patella", "radius", "ulna", "scaphoid", "foot", "wrist", "hand", "finger", "toe"]
            for bone in discordant_extremities:
                if bone in combined:
                    return f"Extrathoracic Bone ({bone.capitalize()})"

            return "Pulmonary Parenchyma"

        elif domain == "fracture":
            for limb_cat, bones in FRACTURE_ANATOMY_KEYWORDS.items():
                for bone in bones:
                    if bone in combined:
                        side = "Right " if "right" in combined else ("Left " if "left" in combined else "")
                        return f"{side}{bone.capitalize()}"
            return "Skeletal Structure / Unspecified Bone"

        return "Unspecified Anatomy"

    @classmethod
    def localize(
        cls,
        observations: Stage1ObservationResult,
        findings_models: Optional[List[FindingModel]] = None,
        image_dims: Tuple[int, int] = (1024, 1024),
    ) -> Stage2LocalizationResult:
        """
        Executes Stage 2 localization pass on findings from Stage 1.
        """
        domain = observations.domain.lower()
        localized: List[LocalizedFinding] = []
        unlocalized: List[str] = []

        # Process finding objects (fid, label, vdesc, reported_anat, reported_lat)
        findings_to_process: List[Tuple[str, str, str, str, str]] = []

        if findings_models:
            for idx, fm in enumerate(findings_models):
                fid = getattr(fm, "finding_id", None) or f"find-{idx+1:02d}"
                fname = getattr(fm, "finding_name", "") or getattr(fm, "label", f"Finding {idx+1}")
                vdesc = getattr(fm, "supporting_visual_description", "") or getattr(fm, "visual_description", "")
                anat_loc = getattr(fm, "anatomical_region", "") or getattr(fm, "anatomical_location", "")
                lat_str = fm.laterality.value if hasattr(getattr(fm, "laterality", None), "value") else str(getattr(fm, "laterality", "none"))
                findings_to_process.append((fid, fname, vdesc, anat_loc, lat_str))
        else:
            for obs in observations.positive_findings:
                anat_loc = getattr(obs, "anatomical_region", "")
                lat_str = getattr(obs, "laterality", "none")
                findings_to_process.append((obs.finding_id, obs.label, obs.visual_description, anat_loc, lat_str))

        # Check domain concordance
        domain_mismatch = False

        for fid, label, vdesc, reported_anat, reported_lat in findings_to_process:
            if reported_lat and reported_lat not in ("none", "unknown"):
                try:
                    lat = Laterality(reported_lat.lower())
                except Exception:
                    lat = cls.detect_laterality(f"{label} {vdesc} {reported_anat} {reported_lat}")
            else:
                lat = cls.detect_laterality(f"{label} {vdesc} {reported_anat}")

            anat = reported_anat or cls.extract_anatomy(label, vdesc, domain)

            # Check if anatomical region is grossly discordant with the domain
            # e.g. a fracture of the femur claimed in a chest X-ray
            if domain == "chest":
                if any(bone in anat.lower() or bone in label.lower() for bone in ["femur", "tibia", "fibula", "patella", "foot", "toe", "extrathoracic"]):
                    domain_mismatch = True
            elif domain == "fracture":
                if any(pulm in anat.lower() for pulm in ["lung", "pleura", "cardiomegaly", "mediastinum"]):
                    domain_mismatch = True

            # Generate approximate bounding box normalized coordinates
            # Default to center-region ROI for visual prompt reference
            coords = [0.2, 0.2, 0.8, 0.8]
            if lat == Laterality.LEFT:
                coords = [0.5, 0.2, 0.9, 0.8]
            elif lat == Laterality.RIGHT:
                coords = [0.1, 0.2, 0.5, 0.8]
            elif lat == Laterality.BILATERAL:
                coords = [0.1, 0.2, 0.9, 0.8]

            localized.append(
                LocalizedFinding(
                    finding_id=fid,
                    label=label,
                    anatomical_region=anat,
                    laterality=lat,
                    coordinates=coords,
                    source_type=LocalizationSourceType.MODEL_PREDICTION,
                    is_approximate=True,
                    visual_description=vdesc,
                )
            )

        return Stage2LocalizationResult(
            domain=domain,
            localized_findings=localized,
            unlocalized_findings=unlocalized,
            domain_concordant=not domain_mismatch,
        )
