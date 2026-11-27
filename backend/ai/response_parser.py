"""
backend/ai/response_parser.py
=============================
Phase 6 — Structured Output Validation & Response Parser.

Purpose:
    Defines Pydantic V2 schemas for multimodal X-ray interpretation and
    parses raw Gemini JSON responses with robust error recovery.

Scientific Requirements:
    1. Granular Finding Decomposition:
       Each finding must specify finding_name, anatomical_region, laterality,
       supporting_visual_description, and confidence.
    2. Explicit Uncertainty & Technical Limitations:
       The model must explicitly output uncertainty_notes and limitations,
       countering the tendency of foundation models to hallucinate certainty.
    3. Mandatory Clinical Research Disclaimer:
       Ensures reports cannot be mistaken for board-certified radiologist reads.
    4. Resilient JSON Extraction:
       Handles raw JSON, markdown-fenced code blocks (```json ... ```),
       minor syntax slips, and unexpected fields safely.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Perform regular expression pattern matching
import re
# Define enumeration types
from enum import Enum
# Provide static type hint annotations
from typing import Any, Optional

# Validate structured data models and schemas
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)


# ── Enumerations ──────────────────────────────────────────────────────────────

class LateralityEnum(str, Enum):
    """Anatomical laterality designation."""
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"
    MIDLINE = "midline"
    NONE = "none"
    UNKNOWN = "unknown"


class ConfidenceLevel(str, Enum):
    """Categorical confidence in clinical finding."""
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    UNCERTAIN = "uncertain"


# ── Structured Models ─────────────────────────────────────────────────────────

class FindingModel(BaseModel):
    """
    Discrete clinical observation or pathological finding.
    """
    finding_name: str = Field(
        ...,
        description="Name of finding or normal state (e.g. 'Cardiomegaly', 'Distal radius fracture', 'Normal')",
    )
    anatomical_region: str = Field(
        ...,
        description="Specific anatomical location (e.g. 'Left lower lung base', 'Distal radial metaphysis')",
    )
    laterality: LateralityEnum = Field(
        default=LateralityEnum.NONE,
        description="left, right, bilateral, midline, none, unknown",
    )
    supporting_visual_description: str = Field(
        ...,
        description="Detailed visual evidence observed (e.g. 'Transverse radiolucent fracture line with 2mm cortical displacement')",
    )
    confidence: ConfidenceLevel = Field(
        default=ConfidenceLevel.MODERATE,
        description="high, moderate, low, uncertain",
    )
    bounding_box: Optional[list[float]] = Field(
        default=None,
        description="Optional bounding box coordinates [ymin, xmin, ymax, xmax] normalized [0, 1] or [xmin, ymin, xmax, ymax]",
    )


class StructuredXRayReport(BaseModel):
    """
    Standardized structured diagnostic report schema.
    """
    observations: list[str] = Field(
        default_factory=list,
        description="List of raw visual observations across anatomical structures",
    )
    findings: list[FindingModel] = Field(
        default_factory=list,
        description="Structured pathological or normal findings",
    )
    impression: str = Field(
        ...,
        description="Overall diagnostic impression and synthesized conclusions",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Recommended clinical follow-up or additional radiographic projections",
    )
    uncertainty_notes: str = Field(
        default="",
        description="Diagnostic ambiguities, differential diagnoses, or equivocal visual features",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Technical limitations (e.g. patient positioning, lack of lateral view, underexposure)",
    )
    disclaimer: str = Field(
        default="RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS OR CLINICAL DECISION MAKING.",
        description="Mandatory medical research disclaimer",
    )


class ResponseParseError(Exception):
    """Raised when LLM output cannot be extracted or validated into StructuredXRayReport."""
    pass


# ── Parser Functions ──────────────────────────────────────────────────────────

def extract_json_block(text: str) -> str:
    """
    Extracts JSON content from raw LLM output text.
    Handles raw JSON, markdown-wrapped JSON (```json ... ```), and surrounded text.
    """
    cleaned = text.strip()

    # 1. Check for markdown code fences (```json ... ``` or ``` ...)
    fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    match = re.search(fence_pattern, cleaned, re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()

    # 2. Find outer curly braces { ... } if text contains conversational padding
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    return cleaned


def parse_gemini_json_response(raw_text: str) -> StructuredXRayReport:
    """
    Parses and validates Gemini multimodal API response into StructuredXRayReport.

    Handles:
    - Clean JSON
    - Markdown-fenced code blocks
    - Minor formatting quirks
    - Missing non-critical fields with safe fallbacks

    Raises:
        ResponseParseError: If text is empty or completely unrecoverable as JSON.
    """
    if not raw_text or not raw_text.strip():
        raise ResponseParseError("Received empty response from Gemini API.")

    json_str = extract_json_block(raw_text)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        logger.warning(f"Initial JSON decode failed: {e}. Attempting minor cleanup.")
        # Attempt simple cleanup: remove trailing commas before } or ]
        repaired = re.sub(r",\s*([\]}])", r"\1", json_str)
        try:
            data = json.loads(repaired)
        except json.JSONDecodeError as e2:
            raise ResponseParseError(
                f"Failed to parse Gemini output as JSON: {e2}\nRaw text snippet: {raw_text[:200]}"
            ) from e2

    if not isinstance(data, dict):
        raise ResponseParseError(f"Expected JSON object (dict), received {type(data).__name__}.")

    # Pydantic validation
    try:
        return StructuredXRayReport.model_validate(data)
    except ValidationError as e:
        logger.warning(f"Pydantic validation warning on Gemini response: {e}. Attempting graceful recovery.")
        # Fallback graceful recovery if required fields are present in raw form
        try:
            # Guarantee minimal fields
            recovered_data = {
                "observations": data.get("observations", []),
                "findings": [],
                "impression": data.get("impression") or data.get("summary") or "Diagnostic interpretation unavailable.",
                "recommendations": data.get("recommendations", []),
                "uncertainty_notes": str(data.get("uncertainty_notes", "")),
                "limitations": data.get("limitations", []),
                "disclaimer": data.get(
                    "disclaimer",
                    "RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS OR CLINICAL DECISION MAKING.",
                ),
            }

            # Attempt to rescue individual findings
            raw_findings = data.get("findings", [])
            if isinstance(raw_findings, list):
                for rf in raw_findings:
                    if isinstance(rf, dict) and "finding_name" in rf:
                        try:
                            # Normalize laterality
                            lat_raw = str(rf.get("laterality", "none")).lower()
                            lat = lat_raw if lat_raw in LateralityEnum.__members__.values() else LateralityEnum.NONE

                            # Normalize confidence
                            conf_raw = str(rf.get("confidence", "moderate")).lower()
                            conf = conf_raw if conf_raw in ConfidenceLevel.__members__.values() else ConfidenceLevel.MODERATE

                            f = FindingModel(
                                finding_name=str(rf.get("finding_name", "Unspecified finding")),
                                anatomical_region=str(rf.get("anatomical_region", "Unspecified region")),
                                laterality=lat,
                                supporting_visual_description=str(rf.get("supporting_visual_description", "")),
                                confidence=conf,
                                bounding_box=rf.get("bounding_box"),
                            )
                            recovered_data["findings"].append(f)
                        except Exception:
                            continue

            return StructuredXRayReport.model_validate(recovered_data)
        except Exception as recovery_err:
            raise ResponseParseError(f"Failed to validate response against schema: {e}") from recovery_err
