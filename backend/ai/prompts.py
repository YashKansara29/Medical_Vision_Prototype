"""
backend/ai/prompts.py
=====================
Phase 6 — Prompt Engineering & Experimental Condition Templates.

Purpose:
    Maintains separate, versioned prompt templates for the four research
    conditions across Chest and Fracture X-ray domains.

Ablation Conditions:
    - Condition A (Baseline): Direct Image-to-Report without context or scaffolding.
    - Condition B (Context-Aware): Image + Clinical History context.
    - Condition C (Structured Observation): Image + Systematic Anatomical Search.
    - Condition D (Proposed Framework): Full 5-stage evidence-based workflow
      (Observation -> Localization -> Context Integration -> Verification -> Report).
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Import symbols from dataclasses
from dataclasses import dataclass
# Provide static type hint annotations
from typing import Optional

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1.0"

JSON_SCHEMA_INSTRUCTION = """
You MUST return your analysis as a valid, parsable JSON object adhering exactly to this structure:
{
  "observations": ["Objective observation 1", "Objective observation 2"],
  "findings": [
    {
      "finding_name": "Name of finding or 'Normal'",
      "anatomical_region": "Specific anatomical structure",
      "laterality": "left | right | bilateral | midline | none | unknown",
      "supporting_visual_description": "Detailed visual radiographic evidence",
      "confidence": "high | moderate | low | uncertain",
      "bounding_box": [ymin, xmin, ymax, xmax]  // normalized [0, 1] if visualizable, else null
    }
  ],
  "impression": "Synthesized diagnostic impression",
  "recommendations": ["Recommended follow-up or additional views"],
  "uncertainty_notes": "Diagnostic ambiguities or alternative differentials",
  "limitations": ["Technical projection factors, patient rotation, exposure limits"],
  "disclaimer": "RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS OR CLINICAL DECISION MAKING."
}
Do not include any conversational preamble or postscript. Output ONLY the JSON object.
"""


# ── Domain-Specific Domain Instructions ───────────────────────────────────────

CHEST_ANATOMY_GUIDE = """
Anatomical Reference (Chest Radiograph):
- Trachea & Mediastinum: Midline position, paratracheal stripes, aortic arch contours, carina.
- Cardiac Silhouette: Transverse diameter (Cardiothoracic Ratio CTR <= 0.50 on PA view), left heart border (aortic knob, pulmonary trunk, left ventricle), right heart border (right atrium).
- Lung Fields & Pleura: Upper, middle, lower lung zones bilaterally; costophrenic and cardiophrenic angles; vascular markings tapering to periphery.
- Musculoskeletal & Soft Tissue: Clavicles, ribs, thoracic spine, bilateral hemidiaphragms, subdiaphragmatic air.
"""

FRACTURE_ANATOMY_GUIDE = """
Anatomical Reference (Musculoskeletal Radiograph):
- Cortical Integrity: Trace the continuous radiopaque cortical outline of each bone. Look for cortical breach, buckling (torus), greenstick deformity, or step-offs.
- Trabecular Architecture: Inspect trabecular bone patterns for impaction, lucency lines, or sclerotic lines.
- Joint Alignment & Space: Inspect joint space symmetry, subluxation, dislocation, and articular surface congruity.
- Soft Tissues: Look for focal soft tissue swelling, obliteration of fat pads (e.g. elbow sail sign, pronator quadratus sign), or joint effusion.
"""


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    condition: str
    domain: str
    version: str
    system_instruction: str
    user_prompt: str


# ── Prompt Generators ─────────────────────────────────────────────────────────

def build_condition_a_prompt(domain: str) -> str:
    """
    Condition A: Direct Baseline.
    Direct unguided prompt instructing the model to generate a report from the image.
    """
    domain_label = "chest" if domain.lower() == "chest" else "musculoskeletal/fracture"
    return f"""You are an AI radiology assistant evaluating a {domain_label} X-ray radiograph.

TASK:
Examine the provided X-ray image and generate a standard diagnostic radiology report.
Identify any abnormalities, describe their appearance, and provide a clinical impression.

{JSON_SCHEMA_INSTRUCTION}
"""


def build_condition_b_prompt(
    domain: str,
    clinical_history: str,
    history_source: str = "simulated",
) -> str:
    """
    Condition B: Context-Aware.
    Direct report generation informed by clinical history.
    """
    domain_label = "chest" if domain.lower() == "chest" else "musculoskeletal/fracture"
    return f"""You are an AI radiology assistant evaluating a {domain_label} X-ray radiograph.

PATIENT CLINICAL CONTEXT [Source: {history_source.upper()}]:
\"{clinical_history}\"

TASK:
Examine the provided X-ray image in light of the patient's clinical presentation.
Generate a diagnostic radiology report evaluating whether the visual findings explain or correlate with the reported clinical history.

{JSON_SCHEMA_INSTRUCTION}
"""


def build_condition_c_prompt(domain: str) -> str:
    """
    Condition C: Structured Anatomical Observation.
    Forces systematic anatomical checklist review without clinical history.
    """
    domain_label = "chest" if domain.lower() == "chest" else "musculoskeletal/fracture"
    guide = CHEST_ANATOMY_GUIDE if domain.lower() == "chest" else FRACTURE_ANATOMY_GUIDE

    return f"""You are an AI radiology assistant evaluating a {domain_label} X-ray radiograph.

SYSTEMATIC ANATOMICAL REVIEW INSTRUCTIONS:
Do not jump immediately to a final diagnosis. Perform a thorough, step-by-step anatomical search across all compartments.

{guide}

TASK:
1. Examine each anatomical structure systematically.
2. Note objective visual features (radiopacity, radiolucency, borders, displacement, contour).
3. Record exact anatomical location and laterality (left/right/bilateral).
4. Synthesize the findings into a structured diagnostic report.

{JSON_SCHEMA_INSTRUCTION}
"""


def build_condition_d_prompt(
    domain: str,
    clinical_history: Optional[str] = None,
    history_source: str = "simulated",
) -> str:
    """
    Condition D: Proposed Framework (Evidence-Based 5-Stage Workflow).
    Full structured reasoning: Observation -> Localization -> Context Integration -> Critical Verification -> Report Synthesis.
    """
    domain_label = "chest" if domain.lower() == "chest" else "musculoskeletal/fracture"
    guide = CHEST_ANATOMY_GUIDE if domain.lower() == "chest" else FRACTURE_ANATOMY_GUIDE

    history_block = (
        f"STAGE 3 CONTEXT [Source: {history_source.upper()}]:\n\"{clinical_history}\"\n"
        if clinical_history
        else "STAGE 3 CONTEXT: No prior clinical history provided.\n"
    )

    return f"""You are an expert AI radiology research assistant implementing a rigorous 5-Stage Evidence-Based Diagnostic Framework for {domain_label} radiographs.

FRAMEWORK WORKFLOW:
Stage 1: OBJECTIVE OBSERVATIONS
Extract observable radiographic visual features (contours, opacities, lucencies, lines). Avoid jumping to diagnostic labels without visual evidence.

Stage 2: ANATOMICAL LOCALIZATION & LATERALITY
Anchor every observation to an exact anatomical region. Rigorously confirm anatomical laterality (LEFT vs. RIGHT). Never leave laterality ambiguous if visible.

{guide}

{history_block}
Stage 3: CLINICAL CONTEXT INTEGRATION
Compare visual observations with patient clinical presentation:
- Do visual findings support the clinical presentation?
- Are visual findings inconsistent with or unrelated to the reported symptoms?
- Avoid anchoring bias: do not claim a finding merely because it was mentioned in the history if visual evidence is absent.

Stage 4: CRITICAL EVIDENCE VERIFICATION
For each candidate finding, verify:
- Is there unambiguous visual evidence supporting this finding?
- Could this appearance represent an artifact, anatomical variation, or projection distortion?
- If evidence is equivocal or absent, document high uncertainty or classify as unsupported.

Stage 5: REPORT SYNTHESIS
Synthesize verified findings into a structured report with explicit uncertainty notes and technical limitations.

{JSON_SCHEMA_INSTRUCTION}
"""


def get_prompt(
    condition: str,
    domain: str,
    clinical_history: Optional[str] = None,
    history_source: str = "simulated",
) -> str:
    """
    Factory function returning the exact prompt template for an experimental condition.
    """
    cond = condition.strip().lower()

    if "condition_a" in cond or "baseline" in cond:
        return build_condition_a_prompt(domain)
    elif "condition_b" in cond or "context" in cond:
        ctx = clinical_history or "No clinical history provided."
        return build_condition_b_prompt(domain, ctx, history_source=history_source)
    elif "condition_c" in cond or "structured" in cond:
        return build_condition_c_prompt(domain)
    elif "condition_d" in cond or "proposed" in cond or "verified" in cond:
        return build_condition_d_prompt(domain, clinical_history, history_source=history_source)
    else:
        logger.warning(f"Unknown condition '{condition}', falling back to Condition D (Proposed Framework).")
        return build_condition_d_prompt(domain, clinical_history, history_source=history_source)
