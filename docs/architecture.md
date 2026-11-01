# System Architecture

## Medical Vision & Diagnostics

> Last Updated: Phase 1 setup  
> Status: In development

---

## High-Level Architecture

```
USER
 │
 ▼
STREAMLIT FRONTEND  (frontend/app.py)
 │  ├── Dashboard
 │  ├── X-Ray Analysis
 │  ├── Evidence Viewer
 │  ├── Report Viewer
 │  ├── Experiment Comparison
 │  └── Case History
 │
 ▼
FASTAPI BACKEND  (backend/main.py)
 │
 ▼
WORKFLOW SERVICE  (backend/services/workflow_service.py)
 │
 ├── Stage 1: OBSERVATION      (backend/core/observation.py)
 ├── Stage 2: LOCALIZATION     (backend/core/localization.py)
 ├── Stage 3: CLINICAL CONTEXT (backend/core/context.py)
 ├── Stage 4: VERIFICATION     (backend/core/verification.py)
 └── Stage 5: REPORT GENERATOR (backend/core/report_generator.py)
      │
      ▼
DOMAIN ROUTER  (backend/core/domain_router.py)
 │
 ├── Chest Branch (VinDr-CXR)
 └── Fracture Branch (FracAtlas)
      │
      ▼
MULTIMODAL AI SERVICE  (backend/ai/gemini_client.py)
 │
 ▼
STRUCTURED AI RESPONSE  (backend/ai/response_parser.py)
 │
 ▼
DATABASE  (backend/database/)
 └── SQLite via SQLModel
```

---

## Module Responsibilities

### `backend/config.py`
Single source of truth for all configuration. Reads from `.env`.  
All modules import `settings` from here — never hardcode paths or keys.

### `backend/main.py`
FastAPI application entry point. Registers all routers, configures CORS,  
starts the database, and sets up logging.

### `backend/api/`
Route handlers grouped by concern:
- `routes.py` — health check and router registration
- `upload.py` — X-ray file upload and validation
- `analysis.py` — trigger workflow analysis
- `reports.py` — retrieve stored reports
- `experiments.py` — run and retrieve experiments

### `backend/core/`
The five-stage workflow. Each stage is independently testable.

| Module | Stage | Input | Output |
|--------|-------|-------|--------|
| `image_processor.py` | Pre-stage | Raw file | Normalized image |
| `domain_router.py` | Pre-stage | Domain + image | Branch config |
| `observation.py` | Stage 1 | Image | Visual observations |
| `localization.py` | Stage 2 | Observations + image | Anatomical locations |
| `context.py` | Stage 3 | History + observations | Context-enriched findings |
| `verification.py` | Stage 4 | Findings + context | Verified findings |
| `report_generator.py` | Stage 5 | All above | Structured report |

### `backend/ai/`
All interaction with the Gemini API.
- `gemini_client.py` — authenticated client, retry logic, error handling
- `prompts.py` — versioned prompt templates for each stage
- `response_parser.py` — parse and validate JSON from model responses

### `backend/schemas/`
Pydantic schemas for API request/response contracts.

### `backend/database/`
SQLModel models, database initialization, and CRUD operations.

### `backend/services/`
Orchestration layer connecting API routes to core workflow modules.

---

## Design Principles

1. **Separation of Concerns** — Each module has one clear responsibility.
2. **Testability** — Each stage can be tested in isolation with mock inputs.
3. **Provenance Tracking** — Every experiment logs model version, prompt version, and timestamp.
4. **No Fabrication** — The system never invents or infers ground-truth annotations.
5. **Clear Labelling** — Reference annotations and model predictions are always stored and displayed separately.
