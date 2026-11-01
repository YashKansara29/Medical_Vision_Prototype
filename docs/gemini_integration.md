# Phase 6: Gemini Multimodal AI Integration Documentation

## 1. Overview & Research Objective

Phase 6 integrates Google's state-of-the-art multimodal model (**Gemini 2.5 Flash**) as the core visual reasoning engine for our research project:
> *"Medical Vision & Diagnostics: A Structured Evidence-Based Framework for Reliable X-Ray Report Generation"*

In alignment with the master research proposal:
1. **Pretrained Foundation Model**: We utilize Gemini as a pretrained vision-language foundation model via zero-shot/few-shot in-context reasoning. We do **not** train or fine-tune a custom foundation model from scratch.
2. **Explicit Evidence-Based Extraction**: Gemini is tasked with extracting structured observations, anatomical regions, laterality, visual descriptors, confidence levels, and explicit clinical uncertainties/limitations.
3. **No Fabricated Fallbacks**: In the event of network failure, rate limiting, authentication issues, or parsing exceptions, the system **never** fabricates a diagnostic report. Real clinical diagnostics demand truthfulness over artificial completeness.

---

## 2. Official Google Gen AI Python SDK Architecture

We use the official **Google Gen AI Python SDK** (`google-genai` version `2.34.0`+).
The package structure and client initialization follow modern v2.x conventions:

```python
from google import genai
from google.genai import types

client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[image_part, prompt_text],
    config=types.GenerateContentConfig(
        temperature=0.2, # Low temperature for clinical consistency
        response_mime_type="application/json",
    ),
)
```

Deprecated legacy libraries (such as `google.generativeai` or `google-ai-generativelanguage`) are strictly prohibited in this codebase.

---

## 3. API Key Security & Medical Privacy Safeguards

### 3.1 Security Principles
- **Environment Isolation**: The API key is loaded via `pydantic-settings` from `.env` (`GEMINI_API_KEY`). It is never hardcoded.
- **Secret Masking**: All logging, telemetry, and debugging outputs mask the key (e.g., `AIzaSy...KLMN` or `<UNSET>`). The full key is never printed to logs or standard output.
- **Fail-Fast Initialization**: If `GEMINI_API_KEY` is empty, unset, or set to placeholder values, `GeminiClient` raises a clear `GeminiAuthError` on inference calls rather than attempting invalid external requests.

### 3.2 Clinical & Dataset Privacy Compliance
- Under HIPAA, GDPR, and institutional research guidelines, identifiable patient health information (PHI) must never be transmitted to external cloud APIs without formal data use agreements (DUAs) and institutional approvals.
- Both research datasets in this repository (**VinDr-CXR** and **FracAtlas**) are publicly released, de-identified research datasets.
- The client validates image sizes (clamped to 20MB payload limit) and supports standard medical image formats (`PNG`, `JPEG`, `WEBP`) after windowing and grayscale normalization.

---

## 4. Prompt Architecture (Experimental Conditions)

To evaluate our research hypothesis, prompt templates are modularly decoupled into distinct experimental conditions. Each condition is tagged with `PROMPT_VERSION = "v1.0"`.

### Condition A: Direct Image-to-Report Baseline
- **Purpose**: Establishes a standard baseline mimicking typical direct VLM prompting without structured clinical context or step-by-step guidance.
- **Input**: X-ray image alone.
- **Prompt**: Instructs the model to generate observations, findings, and impressions directly.

### Condition B: Context-Aware Baseline (Image + Clinical History)
- **Purpose**: Evaluates whether unstructured clinical history improves report accuracy or induces confirmation bias / hallucination.
- **Input**: X-ray image + Patient age, sex, presenting symptoms, and indication.
- **Guideline**: Explicitly warns the model to ground findings strictly in visual evidence while considering clinical relevance.

### Condition C: Structured Observation Prompt
- **Purpose**: Enforces an explicit anatomical checklist (e.g., lungs, pleura, mediastinum, bones for chest; cortical continuity, joint alignment, soft tissues for fractures).
- **Input**: X-ray image + Domain-specific anatomical observation guidelines.
- **Guideline**: Requires the model to document negative findings ("no pneumothorax detected") as well as positive abnormalities.

### Condition D: Proposed Workflow (Structured Evidence & Verification)
- **Purpose**: Core framework prompt implementing the 5-stage reasoning workflow.
- **Input**: X-ray image + Clinical context + Stage 1/2 bounding box localizations.
- **Output Requirements**:
  1. Anatomical region and laterality identification.
  2. Granular visual description (size, density, contour, margins).
  3. Structured findings with calibrated confidence levels (`high`, `medium`, `low`).
  4. Explicit uncertainty and diagnostic limitations (e.g., patient rotation, underexposure, projection limits).

---

## 5. Structured Output & Validation Schema

Gemini responses are parsed and strictly validated using Pydantic schemas in `backend/ai/response_parser.py`:

```
StructuredXRayReport
├── case_id: Optional[str]
├── domain: str ("chest" | "fracture")
├── anatomical_region: str
├── laterality: LateralityEnum ("left" | "right" | "bilateral" | "midline" | "unspecified")
├── observations: List[str]
├── findings: List[FindingModel]
│   ├── finding_id: str
│   ├── label: str
│   ├── anatomical_location: str
│   ├── laterality: LateralityEnum
│   ├── visual_description: str
│   ├── confidence: ConfidenceLevel ("high" | "medium" | "low")
│   └── bounding_box_ref: Optional[str]
├── impressions: List[str]
├── uncertainty_notes: Optional[str]
└── limitations: List[str]
```

### Robust Parsing Engine
The parser handles:
- Clean raw JSON strings.
- Markdown fenced blocks (````json ... ````).
- LLM preamble / conversational chatter before or after the JSON payload.
- Trailing commas before closing braces/brackets via regex-based sanitation.
- Missing required fields with explicit `GeminiResponseError` exceptions.

---

## 6. Error Taxonomy & Handling

All exceptions during AI interaction inherit from `GeminiError`:

| Exception Class | Root Cause | System Behavior |
|---|---|---|
| `GeminiAuthError` | Missing, blank, or invalid API key | Fails fast, informs operator to set `GEMINI_API_KEY` |
| `GeminiRateLimitError` | HTTP 429 / Resource Exhausted | Suggests exponential backoff or quota increase |
| `GeminiNetworkError` | Connection error, timeout, DNS failure | Logs failure, returns clean error (no mock fallback) |
| `GeminiInputError` | Missing file, corrupt image, unsupported format | Rejects input prior to network call |
| `GeminiResponseError` | Empty response, malformed JSON, validation failure | Logs raw payload, raises parse error |

---

## 7. Telemetry & Audit Logging

Every inference call records an audit record containing:
- `model`: (e.g. `gemini-2.5-flash`)
- `prompt_version`: (e.g. `v1.0`)
- `condition`: (e.g. `Condition_D_ProposedWorkflow`)
- `domain`: (`chest` or `fracture`)
- `duration_ms`: Execution latency in milliseconds
- `timestamp`: UTC ISO 8601 timestamp
- `raw_response`: Stored in database analyses table for reproducibility and human audit.

---

## 8. Verification & Testing Strategy

The test suite in `tests/test_gemini.py` provides 100% mocked coverage of all components:
1. `TestResponseParser`: Validates clean JSON, markdown-wrapped JSON, trailing comma recovery, and syntax errors.
2. `TestPrompts`: Validates prompt factory, domain templates, and version identification.
3. `TestGeminiClientPayloads`: Validates key masking, PIL/NumPy image part serialization, and missing file errors.
4. `TestGeminiClientMockedGeneration`: Validates mock generation, rate limiting (429), authentication failures (403), and empty responses.
5. `test_live_gemini_api_call`: An opt-in live integration test that automatically runs when a valid `GEMINI_API_KEY` is present, and gracefully skips when unconfigured.
