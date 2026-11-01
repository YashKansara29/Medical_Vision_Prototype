# Phase 7: Five-Stage Medical X-Ray Analysis Workflow Architecture

## 1. Overview & Research Philosophy

Phase 7 implements the core academic workflow of our research project:
> *"Medical Vision & Diagnostics: A Structured Evidence-Based Framework for Reliable X-Ray Report Generation"*

Traditional vision-language model (VLM) radiological report generation typically relies on direct "black-box" prompt-to-report inference (Condition A). While standard VLMs often generate fluent reports, they frequently suffer from:
1. **Hallucination of unobserved pathologies**: Fabricating findings suggested by patient history or prior statistical associations.
2. **Anatomical discordance**: Attributing thoracic findings to extremities or misidentifying laterality.
3. **Lack of verification**: Producing definitive diagnoses without explicit evidence tracking or pertinent negative documentation.

To systematically mitigate these failure modes, Phase 7 establishes a **Five-Stage Structured Evidence-Based Framework**:

```
+─────────────────────────────────────────────────────────────────────────────+
|                          FIVE-STAGE CORE WORKFLOW                           |
+─────────────────────────────────────────────────────────────────────────────+
                                       │
                                       ▼
  [STAGE 1: OBSERVATION] ── What is visible?
  • Preprocessed 8-bit normalized grayscale / RGB canvas
  • Gemini Multimodal feature extraction
  • Categorization into: positive findings, pertinent negatives, uncertain features
                                       │
                                       ▼
  [STAGE 2: ANATOMICAL LOCALIZATION] ── Where is it?
  • Anatomical region mapping (e.g. Right Lower Lobe, Distal Radius)
  • Laterality determination (Left, Right, Bilateral, Midline, Unspecified)
  • Spatial ROI coordinates tagged as 'model_prediction' approximations
                                       │
                                       ▼
  [STAGE 3: CLINICAL CONTEXT] ── What does the history tell us?
  • Clinical history integration with explicit provenance (real, simulated, none)
  • Anti-hallucination audit: prevents history from inventing unobserved findings
                                       │
                                       ▼
  [STAGE 4: CONSISTENCY VERIFICATION] ── Is the finding supported?
  • Multi-criteria deterministic validation:
    1. Visual support check
    2. Domain anatomical concordance check
    3. Laterality consistency check
    4. Context grounding check
    5. Pertinent negative contradiction check
  • Transparent status: SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, UNCERTAIN, REQUIRES_REVIEW
                                       │
                                       ▼
  [STAGE 5: REPORT GENERATION] ── What is the final result?
  • Synthesis of verified findings only into a transparent 8-section report
  • Stated technical limitations, diagnostic uncertainty, and clinical disclaimers
```

---

## 2. Detailed Stage Specifications

### Stage 1: Observation — What is visible? (`backend/core/observation.py`)
- **Input**: Preprocessed medical X-ray image (PNG, DICOM, PIL Image, or NumPy array).
- **Processing**:
  - Uses `gemini-2.5-flash` with structured observation prompts.
  - Separates findings into:
    - `positive_findings`: Observable pathologies or structural deviations.
    - `negative_observations`: Pertinent negative statements (e.g., "no pneumothorax", "no cortical break").
    - `uncertain_observations`: Equivocal, subtle, or partially obscured visual features.
  - Captures technical image quality constraints (rotation, low volume, sub-optimal exposure).
- **Output**: `Stage1ObservationResult`.

### Stage 2: Anatomical Localization — Where is it? (`backend/core/localization.py`)
- **Input**: `Stage1ObservationResult` from Stage 1.
- **Processing**:
  - Determines anatomical structure and region based on domain taxonomy.
  - Inters laterality (`left`, `right`, `bilateral`, `midline`, `unknown`).
  - Generates spatial bounding box coordinates `[xmin, ymin, xmax, ymax]`.
  - **Academic Integrity Guard**: Tags coordinates with `source_type = LocalizationSourceType.MODEL_PREDICTION` and `is_approximate = True`.
  - Includes mandatory disclaimer: *"AI-generated bounding boxes are visual approximations and MUST NOT be treated as clinically verified ground truth."*
- **Output**: `Stage2LocalizationResult`.

### Stage 3: Clinical Context — What does the history tell us? (`backend/core/context.py`)
- **Input**: Visual findings from Stages 1 & 2 + Optional clinical history.
- **Processing**:
  - Distinguishes history provenance: `real`, `simulated`, or `none`.
  - Correlates findings with presenting symptoms (concordant, discordant, incidental, neutral).
  - **Anti-Hallucination Audit**: Detects suspected radiographic diagnoses mentioned in history (e.g., "suspected pneumothorax") that lack visual evidence on the scan, explicitly isolating them under `unsupported_history_claims`.
- **Output**: `Stage3ContextResult`.

### Stage 4: Verification — Is the finding supported? (`backend/core/verification.py`)
- **Input**: Observations, Localizations, Context, Domain.
- **Processing**:
  - Executes 5 deterministic cross-checking rules:
    1. *Visual Support Check*: Confirms non-empty, descriptive feature text.
    2. *Domain Concordance Check*: Rejects extrathoracic bones (e.g. femur) on chest X-rays or pulmonary findings on fracture X-rays.
    3. *Laterality Consistency Check*: Detects conflicts between anatomical side and visual text.
    4. *Context Grounding Check*: Rejects findings manufactured purely from clinical history.
    5. *Contradiction Check*: Rejects findings contradicting explicit pertinent negatives.
  - Computes `overall_consistency_score` (0.0 to 1.0).
- **Status Assignment**:
  - `SUPPORTED`: Passes all 5 consistency checks.
  - `PARTIALLY_SUPPORTED`: Visual evidence present, minor laterality or sub-region ambiguity.
  - `UNSUPPORTED`: Lacks visual evidence, domain discordant, or manufactured from history.
  - `UNCERTAIN`: Low confidence or equivocal visual features.
  - `REQUIRES_REVIEW`: Direct contradiction with pertinent negative or anatomical domain mismatch.
- **Output**: `Stage4VerificationResult`.

### Stage 5: Report Generation — What is the final result? (`backend/core/report_generator.py`)
- **Input**: Complete verified data from Stages 1 through 4.
- **Processing**:
  - Assembles the 8-section structured clinical report:
    1. Examination Information
    2. Image Observations
    3. Anatomical Localization
    4. Relevant Clinical Context
    5. Verification Results
    6. Final Findings (excludes unverified/unsupported claims)
    7. Impression
    8. Limitations and Uncertainty
- **Output**: `Stage5ReportResult`.

---

## 3. Dual Domain Support

The workflow provides shared architecture with domain-specific clinical branches:

| Domain | Key Anatomical Structures | Common Pathologies Checked |
|---|---|---|
| **Chest X-Ray** | Lungs (apical, upper, mid, lower), Pleura, Costophrenic Angles, Cardiac Silhouette, Mediastinum, Thoracic Wall | Cardiomegaly, Pneumothorax, Pleural Effusion, Pulmonary Infiltrate, Consolidation, Atelectasis |
| **Fracture X-Ray** | Appendicular Skeleton (Radius, Ulna, Humerus, Femur, Tibia, Fibula, Clavicle, Scaphoid), Cortices, Joint Spaces | Cortical Discontinuity, Fracture Displacement, Angulation, Cortical Step-off, Joint Dislocation |

---

## 4. Database Persistence & Provenance Tracking

All workflow entities are persisted in SQLite using SQLModel:

```
Case (status: COMPLETED)
 ├── Image (width, height, format, file_path)
 ├── ClinicalHistory (history_text, source_type: real/simulated/none)
 └── Analysis (model_version, prompt_version, experiment_condition, raw_response)
      ├── Localizations (anatomy, laterality, coordinates, source_type: model_prediction)
      ├── Verifications (claim, evidence_status, localization_status, method)
      └── Report (report_text, uncertainty_notes)
```

In addition, every generated report is written to disk in markdown format under `outputs/reports/report_{case_id}_{analysis_id[:8]}.md`.

---

## 5. API Endpoints

| HTTP Method | Path | Description |
|---|---|---|
| `POST` | `/workflow/run` | Executes all 5 stages for a case and returns complete structured response |
| `GET` | `/workflow/{case_id}` | Retrieves full 5-stage pipeline outputs, localizations, and verifications for a case |
| `POST` | `/analyze` | Supports `execute=True` to run the 5-stage pipeline, or `execute=False` for readiness check |
| `POST` | `/verify` | Evaluates clinical claims against stored analysis evidence |
| `POST` | `/report` | Retrieves or generates a structured report for an analysis ID |
| `GET` | `/reports/{analysis_id}` | Retrieves a persisted clinical report by analysis ID |

---

## 6. Verification & Test Suite

The 14-test suite in `tests/test_workflow.py` validates all Phase 7 requirements:

```
tests/test_workflow.py::TestPhase7WorkflowSuite::test_gemini_connectivity PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_missing_api_key PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_invalid_api_key_handling PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_image_upload_validation PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_chest_xray_workflow PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_fracture_xray_workflow PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_optional_clinical_history PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_no_clinical_history PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_unsupported_finding_verification PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_anatomical_localization_validation PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_report_generation PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_database_persistence PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_fastapi_endpoints PASSED
tests/test_workflow.py::TestPhase7WorkflowSuite::test_error_handling PASSED
```

**Overall Repository Regression Status**: `119 passed, 0 failed, 0 skipped` across all phases.
