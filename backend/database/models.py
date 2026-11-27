"""
backend/database/models.py
==========================
Phase 4 — SQLModel Database Entities.

Purpose:
    Defines the relational schema for research cases, multimodal imagery,
    clinical context, AI analyses, visual localizations, evidence verifications,
    generated clinical reports, and structured experiment evaluations.

Scientific & Design Principles:
    1. Provenance & Reproducibility:
       Every AI analysis explicitly tracks model_version, prompt_version, and
       experiment_condition.
    2. Simulated vs. Real Context Distinction:
       ClinicalHistory strictly tracks source_type (real, simulated, none)
       so research evaluations can isolate the effect of simulated context.
    3. Ground Truth vs. Prediction Differentiation:
       Localizations explicitly record source_type (ground_truth_reference vs.
       model_prediction) to prevent conflating reference labels with AI output.
    4. Referential Integrity:
       Foreign keys enforce cascading deletes where appropriate to prevent
       orphaned records.
"""


# Serialize and parse JSON payloads
import json
# Generate unique case and record identifiers
import uuid
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Define enumeration types
from enum import Enum
# Provide static type hint annotations
from typing import Any, Optional

# Define SQLite ORM models and database queries
from sqlmodel import Field, Relationship, SQLModel


# ── Enumerations ──────────────────────────────────────────────────────────────

class DomainType(str, Enum):
    """Clinical anatomical domain."""
    CHEST = "chest"
    FRACTURE = "fracture"


class CaseStatus(str, Enum):
    """Workflow state of a diagnostic research case."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    ERROR = "error"


class HistorySourceType(str, Enum):
    """
    Source of clinical history.
    Datasets like VinDr-CXR and FracAtlas lack clinical context.
    Simulated histories used in experiments MUST be explicitly flagged.
    """
    REAL = "real"
    SIMULATED = "simulated"
    NONE = "none"


class LocalizationSourceType(str, Enum):
    """
    Origin of bounding box or spatial coordinates.
    Distinguishes ground-truth radiologist annotations from AI model detections.
    """
    GROUND_TRUTH_REFERENCE = "ground_truth_reference"
    MODEL_PREDICTION = "model_prediction"


class Laterality(str, Enum):
    """Anatomical laterality."""
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"
    NONE = "none"
    UNKNOWN = "unknown"


class EvidenceStatus(str, Enum):
    """Verification outcome of a clinical claim."""
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    PARTIALLY_SUPPORTED = "partially_supported"
    INCONCLUSIVE = "inconclusive"


class LocalizationStatus(str, Enum):
    """Spatial alignment status between claim and visual evidence."""
    CONCORDANT = "concordant"
    DISCORDANT = "discordant"
    NOT_APPLICABLE = "not_applicable"


# ── Database Models ───────────────────────────────────────────────────────────

class Case(SQLModel, table=True):
    """
    Primary diagnostic study/case record.
    Acts as the parent entity for images, clinical history, analyses, and evaluations.
    """
    __tablename__ = "cases"

    case_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
        description="Unique UUID string identifying the case",
    )
    domain: DomainType = Field(
        index=True,
        description="Domain branch: chest or fracture",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        index=True,
        description="UTC creation timestamp",
    )
    status: CaseStatus = Field(
        default=CaseStatus.PENDING,
        index=True,
        description="Lifecycle status of this case",
    )

    # Relationships
    images: list["Image"] = Relationship(
        back_populates="case",
        cascade_delete=True,
    )
    clinical_histories: list["ClinicalHistory"] = Relationship(
        back_populates="case",
        cascade_delete=True,
    )
    analyses: list["Analysis"] = Relationship(
        back_populates="case",
        cascade_delete=True,
    )
    experiment_results: list["ExperimentResult"] = Relationship(
        back_populates="case",
        cascade_delete=True,
    )


class Image(SQLModel, table=True):
    """
    Image metadata and storage location associated with a case.
    """
    __tablename__ = "images"

    image_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    case_id: str = Field(
        foreign_key="cases.case_id",
        index=True,
        ondelete="CASCADE",
    )
    file_path: str = Field(
        description="Relative path to processed/stored 8-bit image canvas",
    )
    image_format: str = Field(
        default="PNG",
        description="Format representation: PNG, DICOM, JPEG",
    )
    width: int = Field(ge=1, description="Image width in pixels")
    height: int = Field(ge=1, description="Image height in pixels")
    metadata_json: str = Field(
        default="{}",
        description="JSON serialized technical/DICOM metadata (e.g. window center/width)",
    )

    # Relationships
    case: Optional[Case] = Relationship(back_populates="images")

    @property
    def metadata_dict(self) -> dict[str, Any]:
        """Parsed dictionary of technical metadata."""
        try:
            return json.loads(self.metadata_json)
        except Exception:
            return {}


class ClinicalHistory(SQLModel, table=True):
    """
    Patient clinical history or presentation context.
    Tracks provenance to differentiate simulated synthetic history from real notes.
    """
    __tablename__ = "clinical_histories"

    history_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    case_id: str = Field(
        foreign_key="cases.case_id",
        index=True,
        ondelete="CASCADE",
    )
    history_text: str = Field(
        description="Clinical history text (e.g. '55yo male, shortness of breath, fever')",
    )
    source_type: HistorySourceType = Field(
        default=HistorySourceType.NONE,
        index=True,
        description="Origin: real, simulated, or none",
    )

    # Relationships
    case: Optional[Case] = Relationship(back_populates="clinical_histories")


class Analysis(SQLModel, table=True):
    """
    Record of a multimodal vision analysis pass.
    Logs model details, prompt version, experimental condition, and raw responses.
    """
    __tablename__ = "analyses"

    analysis_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    case_id: str = Field(
        foreign_key="cases.case_id",
        index=True,
        ondelete="CASCADE",
    )
    model_version: str = Field(
        description="Model identifier, e.g. 'gemini-2.5-flash'",
    )
    prompt_version: str = Field(
        description="Prompt template version, e.g. 'v1.0-structured'",
    )
    experiment_condition: str = Field(
        index=True,
        description="Experimental condition name, e.g. 'baseline', 'with_history', 'verified'",
    )
    raw_response: str = Field(
        default="",
        description="Raw unfiltered text/JSON returned by the multimodal API",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        index=True,
    )

    # Relationships
    case: Optional[Case] = Relationship(back_populates="analyses")
    localizations: list["Localization"] = Relationship(
        back_populates="analysis",
        cascade_delete=True,
    )
    verifications: list["Verification"] = Relationship(
        back_populates="analysis",
        cascade_delete=True,
    )
    reports: list["Report"] = Relationship(
        back_populates="analysis",
        cascade_delete=True,
    )


class Localization(SQLModel, table=True):
    """
    Spatial localization coordinates (bounding box / polygon) linked to an analysis.
    Explicitly tracks whether it represents Ground-Truth Reference or Model Prediction.
    """
    __tablename__ = "localizations"

    localization_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    analysis_id: str = Field(
        foreign_key="analyses.analysis_id",
        index=True,
        ondelete="CASCADE",
    )
    anatomy: str = Field(
        index=True,
        description="Target anatomy or pathology finding name, e.g. 'Cardiomegaly', 'Distal Radius'",
    )
    laterality: Laterality = Field(
        default=Laterality.NONE,
        description="Anatomical laterality: left, right, bilateral, none",
    )
    coordinates: str = Field(
        description="JSON serialized bounding box [xmin, ymin, xmax, ymax] or polygon points",
    )
    source_type: LocalizationSourceType = Field(
        default=LocalizationSourceType.MODEL_PREDICTION,
        index=True,
        description="ground_truth_reference vs. model_prediction",
    )

    # Relationships
    analysis: Optional[Analysis] = Relationship(back_populates="localizations")

    @property
    def coordinates_list(self) -> list[float] | list[list[float]]:
        """Parsed coordinates list."""
        try:
            return json.loads(self.coordinates)
        except Exception:
            return []


class Verification(SQLModel, table=True):
    """
    Evidence verification entry checking an individual clinical assertion/claim
    against visual evidence and anatomical localization.
    """
    __tablename__ = "verifications"

    verification_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    analysis_id: str = Field(
        foreign_key="analyses.analysis_id",
        index=True,
        ondelete="CASCADE",
    )
    claim: str = Field(
        description="The clinical claim or finding assertion being verified",
    )
    evidence_status: EvidenceStatus = Field(
        index=True,
        description="Verification outcome: supported, unsupported, partially_supported, inconclusive",
    )
    localization_status: LocalizationStatus = Field(
        default=LocalizationStatus.NOT_APPLICABLE,
        description="Spatial concordance: concordant, discordant, not_applicable",
    )
    verification_method: str = Field(
        description="Method used for verification, e.g. 'vlm_roi_reinspection', 'rule_crosscheck'",
    )

    # Relationships
    analysis: Optional[Analysis] = Relationship(back_populates="verifications")


class Report(SQLModel, table=True):
    """
    Synthesized final diagnostic report generated from verified analysis.
    """
    __tablename__ = "reports"

    report_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    analysis_id: str = Field(
        foreign_key="analyses.analysis_id",
        index=True,
        ondelete="CASCADE",
    )
    report_text: str = Field(
        description="Complete structured report text (Findings, Impression, Recommendations)",
    )
    uncertainty_notes: str = Field(
        default="",
        description="Diagnostic uncertainty notes, limitations, and recommendations for clinical follow-up",
    )

    # Relationships
    analysis: Optional[Analysis] = Relationship(back_populates="reports")


class Experiment(SQLModel, table=True):
    """
    Research experiment configuration run.
    Evaluates workflow variations (Condition A: Direct Prompt, Condition B: Context, Condition C: Verified).
    """
    __tablename__ = "experiments"

    experiment_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    condition: str = Field(
        index=True,
        description="Experiment condition, e.g. 'Condition_A_Baseline', 'Condition_C_Verified'",
    )
    configuration: str = Field(
        description="JSON serialized experiment hyperparameters and prompt configs",
    )
    execution_time: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        index=True,
        description="Execution timestamp",
    )

    # Relationships
    results: list["ExperimentResult"] = Relationship(
        back_populates="experiment",
        cascade_delete=True,
    )


class ExperimentResult(SQLModel, table=True):
    """
    Granular quantitative metric evaluation for a specific case in an experiment.
    """
    __tablename__ = "experiment_results"

    result_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        primary_key=True,
        index=True,
    )
    experiment_id: str = Field(
        foreign_key="experiments.experiment_id",
        index=True,
        ondelete="CASCADE",
    )
    case_id: str = Field(
        foreign_key="cases.case_id",
        index=True,
        ondelete="CASCADE",
    )
    metric_name: str = Field(
        index=True,
        description="Name of evaluated metric, e.g. 'iou_localization', 'hallucination_score'",
    )
    metric_value: float = Field(
        index=True,
        description="Computed quantitative metric value",
    )

    # Relationships
    experiment: Optional[Experiment] = Relationship(back_populates="results")
    case: Optional[Case] = Relationship(back_populates="experiment_results")
