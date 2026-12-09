#  Medical Vision & Diagnostics

> **Research Prototype-> NOT for Clinical Use**
> This system is an academic research tool and must NOT be used for real clinical diagnosis.

---

##  What Is This Project?

**Medical Vision & Diagnostics** is a structured, evidence-based AI framework for automatic X-ray report generation using Google's **Gemini 2.5 Flash** multimodal model.

### The Core Research Question
> *"Can a structured 5-stage workflow combining visual evidence, anatomical localization, clinical context, and verification reduce errors in AI-generated X-ray reports compared to a simple direct-prompt baseline?"*

The project investigates and compares **four experimental conditions (A/B/C/D)** to measure how much structure helps reduce:
-  **Hallucinations** — AI inventing findings with no visual evidence
-  **Localization errors** — wrong anatomical location or laterality (left vs. right)
-  **Missed findings** — overlooking real abnormalities
- **Context misuse** — fabricating diagnoses from clinical history alone

### The Core Research Question
> *"Can a structured 5-stage workflow combining visual evidence, anatomical localization, clinical context, and verification reduce errors in AI-generated X-ray reports compared to a simple direct-prompt baseline?"*

The project investigates and compares **four experimental conditions (A/B/C/D)** to measure how much structure helps reduce:
-  **Hallucinations** — AI inventing findings with no visual evidence
-  **Localization errors** — wrong anatomical location or laterality (left vs. right)
-  **Missed findings** — overlooking real abnormalities
-  **Context misuse** — fabricating diagnoses from clinical history alone

---

##  Project Architecture Overview

```
Medical Vision RM/
│
├── backend/                    ← FastAPI REST API server
│   ├── main.py                 ← App entry point, startup hooks, CORS
│   ├── config.py               ← All settings (API keys, paths, DB URL)
│   ├── ai/                     ← Gemini AI integration
│   │   ├── gemini_client.py    ← Gemini API wrapper, image encoding, retries
│   │   ├── prompts.py          ← 4 experimental prompt templates (A/B/C/D)
│   │   └── response_parser.py  ← Pydantic schema for structured JSON output
│   ├── core/                   ← The 5-stage workflow engine
│   │   ├── observation.py      ← Stage 1: What is visible?
│   │   ├── localization.py     ← Stage 2: Where is it?
│   │   ├── context.py          ← Stage 3: What does history say?
│   │   ├── verification.py     ← Stage 4: Is the finding supported?
│   │   ├── report_generator.py ← Stage 5: Final structured report
│   │   ├── image_processor.py  ← DICOM/PNG/JPEG loading, windowing, letterboxing
│   │   ├── annotation_processor.py ← Bounding box/polygon transforms
│   │   └── dataset_splitter.py ← Train/val/test split logic
│   ├── api/                    ← REST endpoints
│   │   ├── routes.py           ← Health, Cases management
│   │   ├── upload.py           ← POST /upload (image ingestion)
│   │   ├── analysis.py         ← POST /analyze, /workflow/run
│   │   ├── reports.py          ← GET/POST /reports
│   │   └── experiments.py      ← Experiment tracking endpoints
│   ├── database/               ← SQLite database layer
│   │   ├── models.py           ← All database table definitions (SQLModel ORM)
│   │   ├── connection.py       ← Engine, session factory, FK enforcement
│   │   └── crud.py             ← All database create/read/update operations
│   ├── schemas/                ← Pydantic request/response models for API
│   │   ├── case_schema.py
│   │   ├── analysis_schema.py
│   │   └── report_schema.py
│   └── services/
│       ├── workflow_service.py ← Orchestrates all 5 stages end-to-end
│       └── storage_service.py  ← Saves uploaded files securely to disk
│
├── scripts/                    ← CLI utilities and demos
│   ├── demo_five_stage_workflow.py  ← Full end-to-end demo (run this!)
│   ├── run_trial_1.py               ← Research trial runner
│   ├── prepare_vindr.py             ← VinDr-CXR dataset preprocessor
│   ├── prepare_fracatlas.py         ← FracAtlas dataset preprocessor
│   ├── verify_environment.py        ← Environment/config checker
│   ├── verify_gemini_connection.py  ← Gemini API connectivity test
│   ├── generate_manifest.py         ← Dataset manifest builder
│   ├── inspect_datasets.py          ← Dataset statistics inspector
│   └── validate_images.py           ← Image file integrity validator
│
├── data/                       ← Dataset storage (NOT committed to Git)
│   ├── raw/
│   │   ├── vindr_cxr/          ← VinDr-CXR raw DICOM files (download separately)
│   │   └── fracatlas/          ← FracAtlas raw JPEG/PNG files (download separately)
│   ├── processed/
│   │   ├── chest/              ← Preprocessed 1024×1024 PNG chest images
│   │   └── fracture/           ← Preprocessed 1024×1024 PNG fracture images
│   ├── manifests/              ← JSON manifests of processed datasets
│   └── splits/                 ← Train/val/test split definitions
│
├── outputs/                    ← Generated results (auto-created at runtime)
│   ├── images/uploads/         ← Uploaded X-ray images via API
│   ├── reports/                ← Generated clinical reports (.md files)
│   ├── evidence_maps/          ← Visual localization overlays
│   └── experiment_results/     ← Raw JSON experiment metrics
│
├── tests/                      ← Full test suite (119 tests, 0 failures)
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_gemini.py
│   ├── test_preprocessing.py
│   ├── test_workflow.py
│   └── test_dataset_inspection.py
│
├── docs/                       ← Architecture and methodology documentation
├── frontend/                   ← Streamlit dashboard (Phase 11)
├── experiments/                ← Experiment configuration runners
├── evaluation/                 ← Metrics computation modules
├── .env.example                ← Environment variable template
├── requirements.txt            ← Python dependencies
└── medical_vision.db           ← SQLite database file (auto-created)
```

---

##  Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.11+ (tested on 3.13.1) | Core language |
| **Backend Framework** | FastAPI 0.115+ | REST API, Swagger UI, async endpoints |
| **API Server** | Uvicorn | ASGI server |
| **AI Model** | Google Gemini 2.5 Flash | Multimodal X-ray understanding |
| **AI SDK** | `google-genai` ≥ 1.0 | Official Google Gen AI Python SDK |
| **Database ORM** | SQLModel + SQLAlchemy 2.0 | SQLite ORM combining Pydantic + SQLAlchemy |
| **Database** | SQLite | Local embedded relational database |
| **Data Validation** | Pydantic v2 + pydantic-settings | Request/response validation, config |
| **Image Processing** | OpenCV (cv2), Pillow | Resizing, CLAHE, format conversion |
| **DICOM Support** | pydicom | Medical DICOM file reading, windowing |
| **Numerical** | NumPy | Pixel array math |
| **Data Analysis** | Pandas, scikit-learn | Metrics (IoU, precision, recall, F1) |
| **Visualization** | Matplotlib | Charts and output plots |
| **Frontend** | Streamlit | Interactive research dashboard |
| **Configuration** | python-dotenv | .env file loading |
| **Testing** | pytest, pytest-asyncio, httpx | Unit + integration tests |
| **Async File I/O** | aiofiles | Async file upload handling |
| **Terminal UI** | rich | Pretty colored terminal output |

---

##  The Five-Stage Workflow (Core of the System)

This is the heart of the project — the proposed Condition D framework:

```
┌─────────────────────────────────────────────────────┐
│                 X-RAY IMAGE (input)                  │
└────────────────────────┬────────────────────────────┘
                         │
              ┌──────────▼──────────┐
              │  STAGE 1: OBSERVE   │  "What is visible?"
              │  gemini_client.py   │  → Positive findings
              │  observation.py     │  → Pertinent negatives
              └──────────┬──────────┘  → Uncertain features
                         │
              ┌──────────▼──────────┐
              │  STAGE 2: LOCALIZE  │  "Where is it?"
              │  localization.py    │  → Anatomy + laterality
              └──────────┬──────────┘  → Bounding box coords
                         │
              ┌──────────▼──────────┐
              │  STAGE 3: CONTEXT   │  "What does history say?"
              │  context.py         │  → Correlate with symptoms
              └──────────┬──────────┘  → Anti-hallucination audit
                         │
              ┌──────────▼──────────┐
              │  STAGE 4: VERIFY    │  "Is this supported?"
              │  verification.py    │  → 5 cross-checks
              └──────────┬──────────┘  → Consistency score 0-1
                         │
              ┌──────────▼──────────┐
              │ STAGE 5: REPORT     │  "What is the final report?"
              │ report_generator.py │  → 8-section clinical report
              └──────────┬──────────┘  → Saved to disk + database
                         │
              ┌──────────▼──────────┐
              │     SQLite DB       │  Full provenance stored
              └─────────────────────┘
```

### Stage Details

| Stage | Module | What It Does |
|---|---|---|
| **1 — Observe** | `backend/core/observation.py` | Sends X-ray + prompt to Gemini API. Gets back structured JSON with findings, negatives, and uncertainties |
| **2 — Localize** | `backend/core/localization.py` | Maps each finding to anatomy + laterality + bounding box `[xmin, ymin, xmax, ymax]` |
| **3 — Context** | `backend/core/context.py` | Integrates clinical history. Flags claims in history that have NO visual evidence (anti-hallucination) |
| **4 — Verify** | `backend/core/verification.py` | Runs 5 deterministic checks; computes overall consistency score. Marks each claim as SUPPORTED / UNSUPPORTED / UNCERTAIN |
| **5 — Report** | `backend/core/report_generator.py` | Assembles 8-section final report from verified data only. Writes `.md` file to `outputs/reports/` |

### Stage 4 Verification — 5 Rules
1. **Visual Support Check** — Is there actual descriptive visual evidence?
2. **Domain Concordance** — Rejects e.g. "femur fracture" on a chest X-ray
3. **Laterality Consistency** — Detects left/right conflicts
4. **Context Grounding** — Rejects findings manufactured only from clinical history
5. **Contradiction Check** — Rejects findings that contradict explicit pertinent negatives

---

## Experimental Conditions (A/B/C/D)

| Condition | Prompt File | Inputs | Purpose |
|---|---|---|---|
| **A — Baseline** | `build_condition_a_prompt()` | X-ray only | Direct zero-shot image-to-report |
| **B — Context-Aware** | `build_condition_b_prompt()` | X-ray + clinical history | Does history help? |
| **C — Structured** | `build_condition_c_prompt()` | X-ray + anatomy checklist | Does systematic anatomy review help? |
| **D — Full Framework** | `build_condition_d_prompt()` | X-ray + history + 5-stage reasoning | Full proposed method |

All 4 conditions use the same JSON output schema so results are directly comparable.

---

##  Database Design

**Type:** SQLite (file: `medical_vision.db`)  
**ORM:** SQLModel (SQLAlchemy + Pydantic hybrid)

### Tables and Relationships

```
cases (UUID, domain, status, created_at)
  │
  ├── images (file_path, width, height, format, DICOM metadata)
  │
  ├── clinical_histories (history_text, source_type: real/simulated/none)
  │
  └── analyses (model_version, prompt_version, condition, raw_response)
        │
        ├── localizations (anatomy, laterality, bbox_coords, source_type)
        │
        ├── verifications (claim, evidence_status, localization_status, method)
        │
        └── reports (report_text, uncertainty_notes)

experiments (condition, configuration, execution_time)
  └── experiment_results (case_id, metric_name, metric_value)
```

### Key Design Principles
- **UUID primary keys** on all tables — portable, no sequential ID leakage
- **SQLite FK enforcement** — `PRAGMA foreign_keys=ON` applied per-connection
- **Cascade deletes** — deleting a Case removes all related data cleanly
- **Provenance tracking** — every analysis records `model_version` + `prompt_version` for reproducibility
- **Source type flags** — `HistorySourceType` (real/simulated/none) prevents conflating synthetic context with real patient data
- **Database is auto-created** at startup via `SQLModel.metadata.create_all()` — no manual migration needed

---

##  API Endpoints (Full Reference)

Start the server: `python -m uvicorn backend.main:app --reload --port 8000`  
Swagger UI: **http://127.0.0.1:8000/docs**

| Method | Endpoint | Tag | Description |
|---|---|---|---|
| `GET` | `/health` | System | Health check — DB connectivity + Gemini config status |
| `POST` | `/cases` | Cases | Create new research case with optional clinical history |
| `GET` | `/cases` | Cases | List cases (filter by domain, status, paginate) |
| `GET` | `/cases/{case_id}` | Cases | Full case details with images and history |
| `POST` | `/upload` | Upload | Upload X-ray image (PNG/JPEG/DICOM) to a case |
| `POST` | `/analyze` | Analysis | Run analysis (`execute=true` triggers 5-stage workflow) |
| `POST` | `/workflow/run` | Analysis | Execute complete 5-stage pipeline |
| `GET` | `/workflow/{case_id}` | Analysis | Retrieve full 5-stage results for a case |
| `POST` | `/verify` | Analysis | Verify clinical claim against stored evidence |
| `POST` | `/report` | Reports | Generate or retrieve structured clinical report |
| `GET` | `/reports/{analysis_id}` | Reports | Get report by analysis ID |
| `POST` | `/experiments/run` | Experiments | Register experiment ablation run |
| `GET` | `/experiments/{id}` | Experiments | Fetch experiment config and metrics |

---

##  Image Processing Pipeline

File: `backend/core/image_processor.py`

**Input formats supported:** PNG, JPEG, TIFF, BMP, DICOM (`.dcm`, `.dicom`)

**Processing steps:**
1. **Validate** — checks file exists, non-empty, readable
2. **Detect format** — magic bytes check for DICOM vs standard image
3. **DICOM only:** apply `RescaleSlope/Intercept` → apply `WindowCenter/WindowWidth` (VOI LUT) → invert `MONOCHROME1` images so bones are white/air is dark
4. **Fallback:** if no window values, use 0.5th–99.5th percentile clipping
5. **Letterbox resize** — scale to 1024×1024 preserving aspect ratio with black padding
6. **Convert** to 8-bit uint8 grayscale → replicated RGB (required by Gemini API)
7. **Save** as PNG to `outputs/images/uploads/`
8. **Return** `TransformationMeta` — records scale factors and padding so bounding boxes can be transformed back to original coordinates

> **Critical:** Aspect ratio is NEVER distorted — stretching would change cardiothoracic ratio and bone geometry.

---

##  Datasets

### How to Obtain the Datasets

The project does **not** include datasets — they must be downloaded separately.

#### VinDr-CXR (Chest X-rays)
- **Size:** ~18,000 chest X-rays
- **Format:** DICOM files
- **Labels:** Radiologist bounding box annotations (22 findings + No finding)
- **Download:** https://physionet.org/content/vindr-cxr/1.0.0/
- **Requires:** PhysioNet account + data use agreement
- **Place in:** `data/raw/vindr_cxr/`
- **Preprocess with:** `python scripts/prepare_vindr.py`

#### FracAtlas (Fracture X-rays)
- **Size:** ~4,083 musculoskeletal X-rays
- **Format:** JPEG/PNG
- **Labels:** COCO JSON bounding boxes + segmentation polygons
- **Anatomy:** Hand, Leg, Hip, Shoulder
- **Download:** https://figshare.com/articles/dataset/The_dataset/22363012
- **Place in:** `data/raw/fracatlas/`
- **Preprocess with:** `python scripts/prepare_fracatlas.py`

#### No Dataset? Run Synthetic Mode
Both preparation scripts can generate realistic **synthetic phantom X-rays** for pipeline testing without downloading real data:
```powershell
python scripts/prepare_vindr.py --sample 5
python scripts/prepare_fracatlas.py --sample 6
```

---

##  Gemini AI Integration

**SDK:** `google-genai` ≥ 1.0 (official Google Gen AI SDK)  
**Model:** `gemini-2.5-flash` (configurable in `.env`)  
**File:** `backend/ai/gemini_client.py`

### How It Works
1. Image is encoded to PNG bytes (max 20 MB)
2. Wrapped as `types.Part.from_bytes(data=..., mime_type="image/png")`
3. Sent with structured prompt to `generate_content()`
4. Response forced to `response_mime_type="application/json"`
5. JSON parsed and validated against `StructuredXRayReport` Pydantic schema
6. Automatic retry (2×) on transient 503/429 errors with exponential backoff

### JSON Output Schema (what Gemini must return)
```json
{
  "observations": ["Objective observation 1", ...],
  "findings": [
    {
      "finding_name": "Cardiomegaly",
      "anatomical_region": "Cardiac silhouette",
      "laterality": "bilateral",
      "supporting_visual_description": "Enlarged cardiac shadow with CTR > 0.55",
      "confidence": "high",
      "bounding_box": [0.48, 0.43, 0.73, 0.82]
    }
  ],
  "impression": "Cardiomegaly present...",
  "recommendations": ["Clinical correlation recommended"],
  "uncertainty_notes": "...",
  "limitations": ["AP projection limits CTR accuracy"],
  "disclaimer": "RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS"
}
```

### Security
- API key stored only in `.env` (never hardcoded)
- Masked in all logs as `AIza...****`
- `.env` is in `.gitignore`
- Failed calls raise explicit exceptions — **never silently fabricate output**

---

##  Quick Start

### Prerequisites
- Python 3.11 or 3.13
- Google Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

### Setup

```powershell
# 1. Clone the project
cd "c:\Users\YASH\Desktop\MY PROGRMS\Medical Vision RM"

# 2. Activate virtual environment (already created)
.\.venv\Scripts\Activate.ps1

# 3. Configure environment
copy .env.example .env
# Open .env and set: GEMINI_API_KEY=your_actual_key_here

# 4. Verify everything works
python scripts/verify_environment.py
python scripts/verify_gemini_connection.py

# 5. Run the full demo (no dataset needed)
python scripts/demo_five_stage_workflow.py

# 6. Start the API server
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# 7. Start the Streamlit Research Dashboard (in a second terminal)
streamlit run frontend/app.py
```

Open:
- **FastAPI Swagger UI:** http://127.0.0.1:8000/docs
- **Streamlit Research Dashboard:** http://localhost:8501

---

##  Testing an Actual X-Ray via Swagger UI

> **Step-by-step guide for demonstration**

### Step 1 — Start the Backend Server
```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000/docs** in your browser.

---

### Step 2 — Create a Case
**POST `/cases`** → Click **Try it out** → Use this body:

For a **chest X-ray:**
```json
{
  "domain": "chest",
  "clinical_history": {
    "history_text": "68-year-old female with chronic shortness of breath and pedal edema.",
    "source_type": "simulated"
  }
}
```

For a **fracture X-ray:**
```json
{
  "domain": "fracture",
  "clinical_history": {
    "history_text": "45-year-old male fell on outstretched left arm, severe distal wrist pain.",
    "source_type": "simulated"
  }
}
```

**Copy the `case_id` from the response** — you'll need it for all next steps.

---

### Step 3 — Upload Your X-Ray Image
**POST `/upload`** → Click **Try it out**
- `case_id`: paste the UUID from Step 2
- `file`: click "Choose File" and select your X-ray PNG, JPEG, or DICOM file

 You get back an `image_id`. Note it.

---

### Step 4 — Run the Full 5-Stage Analysis
**POST `/workflow/run`** → Click **Try it out** → Use this body:

```json
{
  "case_id": "YOUR-CASE-ID-HERE",
  "condition": "Condition_D_ProposedWorkflow",
  "clinical_history": "68-year-old female with chronic shortness of breath",
  "history_source": "simulated"
}
```

**Available conditions:**
- `Condition_A_Baseline` — direct prompt only
- `Condition_B_ContextAware` — with clinical history
- `Condition_C_StructuredObservation` — with anatomy checklist
- `Condition_D_ProposedWorkflow` — full 5-stage (recommended)

⏳ Wait 10–30 seconds for Gemini to process.

---

### Step 5 — Retrieve Results
**GET `/workflow/{case_id}`** → Enter your case ID → Execute

You get back:
- All 5 stage outputs
- Localizations with anatomy + bounding boxes
- Verification results (SUPPORTED / UNSUPPORTED / etc.)
- Full clinical report text
- Consistency score (0.0 to 1.0)

---

### Step 6 — View the Report File
The report is also saved to disk:
```
outputs/reports/report_{case_id}_{analysis_id[:8]}.md
```

---

##  Key Files — Quick Reference

| File | Role |
|---|---|
| `backend/main.py` | FastAPI app, startup, CORS, error handlers |
| `backend/config.py` | All config (API key, DB URL, paths, model name) |
| `backend/ai/gemini_client.py` | Calls Gemini API, encodes images, parses responses |
| `backend/ai/prompts.py` | 4 experimental prompt templates |
| `backend/ai/response_parser.py` | Pydantic schema for Gemini JSON output |
| `backend/core/image_processor.py` | DICOM windowing, letterbox resize, format conversion |
| `backend/core/observation.py` | Stage 1 — visual feature extraction |
| `backend/core/localization.py` | Stage 2 — anatomy mapping + bounding boxes |
| `backend/core/context.py` | Stage 3 — clinical history integration |
| `backend/core/verification.py` | Stage 4 — 5-rule consistency verification |
| `backend/core/report_generator.py` | Stage 5 — 8-section structured report |
| `backend/services/workflow_service.py` | Orchestrates all 5 stages, saves to DB |
| `backend/database/models.py` | All database table schemas (SQLModel) |
| `backend/database/connection.py` | SQLite engine, FK enforcement, sessions |
| `backend/database/crud.py` | All DB read/write operations |
| `scripts/demo_five_stage_workflow.py` | Full demo — runs both domains end-to-end |
| `scripts/prepare_vindr.py` | Preprocess VinDr-CXR DICOM dataset |
| `scripts/prepare_fracatlas.py` | Preprocess FracAtlas fracture dataset |
| `requirements.txt` | Python package dependencies |
| `.env.example` | Template for environment configuration |

---

##  Streamlit Research Dashboard (Phase 11)

Launch the interactive dashboard:
```powershell
streamlit run frontend/app.py
```
Open **http://localhost:8501** in your browser.

### Key Pages:
- **📊 Dashboard:** Real-time database metrics (total cases, domain breakdown, total analyses, experiment statistics, recent research activity).
- **🔬 X-Ray Analysis:** Upload image (PNG, JPG, DICOM), select domain (`chest` or `fracture`), input optional clinical history with provenance (`real`, `simulated`, `none`), select ablation condition (A, B, C, D), and trigger the full 5-stage pipeline with live progress status.
- **🖼️ Evidence Viewer:** Multi-panel visualization (Original X-Ray, Processed 1024×1024, Localization Overlay, ROI Evidence Map). Visibly separates **[REF] Ground-Truth Reference (solid emerald green)** from **[AI PRED] Model Prediction (dashed amber orange)**. Shows finding table and collapsible YOLO detector readiness assessment.
- **📄 Report Viewer:** Formatted clinical report with markdown, visual observations breakdown (Stage 1), anatomical localization (Stage 2), clinical context with anti-hallucination audit (Stage 3), verification consistency score and 5-rule audit breakdown (Stage 4), and one-click report download (.txt).
- **📈 Experiment Comparison:** Comparative analytics across Conditions A (Direct), B (Context), C (Structured), and D (Proposed) with metrics tables, consistency score bar charts, and claims breakdown using actual saved database results.
- **🗂️ Case History:** Filterable historical case archive (by domain and status) with sanitized image streaming, analyses, reports, and experiment metrics without exposing host filesystem paths.

> **Mandatory Disclaimer:** *"Research prototype — not validated for clinical diagnosis. All outputs require professional review."*

---

## 🔍 Visual Evidence & Anatomical Localization (Phase 8)

The system enforces strict scientific provenance:
- **Ground-Truth Reference (`[REF]`):** Provided exclusively by radiologists or reference datasets; drawn in **solid emerald green**.
- **Model Predictions (`[AI PRED]`):** Produced by VLM or specialized detectors; drawn in **dashed amber orange** and explicitly marked as approximate.
- **Evidence Maps:** Spatial ROI heatmaps with Gaussian radial weighting highlighting image regions of interest.
- **Quantitative Evaluation:** Coordinate validation, normalized/pixel conversions, Intersection over Union (IoU), and greedy bipartite matching.
- **Optional YOLO Detectors:** Decoupled architecture assessment for VinDr-CXR chest and FracAtlas fracture detector branches. Auto-training is strictly disabled.
- **Evidence Statuses:** Structured technical states (`Supported by reference annotation`, `Model localization available`, `No localization available`, `Uncertain`, `Not verified`). Evidence statuses indicate spatial corroboration only and must not be confused with medical certainty.

---

##  Running Tests

```powershell
# Run the complete test suite (167 tests, 0 failures)
pytest tests/ -v

# Run Phase 8 Evidence & Localization tests (23 tests)
pytest tests/test_evidence_localization.py -v

# Run Phase 11 Streamlit Frontend Integration tests (25 tests)
pytest tests/test_frontend_integration.py -v

# Run core workflow & API test suites
pytest tests/test_workflow.py -v       # 5-stage workflow tests
pytest tests/test_api.py -v            # API endpoint tests
pytest tests/test_database.py -v       # Database tests
pytest tests/test_preprocessing.py -v  # Image processor tests
pytest tests/test_gemini.py -v         # Gemini client tests
```

**Current status:** `167 passed, 0 failed, 0 skipped`

---

##  Evaluation Metrics

The framework tracks these metrics across experiments:

| Metric | Measures |
|---|---|
| `iou_localization` | Bounding box overlap between AI prediction and ground truth (0–1) |
| `hallucination_score` | Rate of findings with no visual evidence |
| `precision` | True positives / (True + False positives) |
| `recall` | True positives / (True positives + False negatives) |
| `f1_score` | Harmonic mean of precision and recall |
| `consistency_score` | Stage 4 verification pass rate (0.0–1.0) |
| `supported_count` | Number of findings passing all 5 verification checks |

---

##  Disclaimer

This is an **academic research prototype** built to investigate AI-assisted radiology report generation.

- It is **NOT** a clinically validated diagnostic tool
- Outputs **MUST NOT** be used for clinical decision making
- All generated reports must be reviewed by a qualified radiologist
- Datasets (VinDr-CXR, FracAtlas) have their own data use agreements
- The system explicitly includes the disclaimer: *"RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS OR CLINICAL DECISION MAKING"* in every generated report

---

*Built with FastAPI · SQLModel · Google Gemini 2.5 Flash · Python 3.13*
