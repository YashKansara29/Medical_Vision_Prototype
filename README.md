# Medical Vision & Diagnostics

> **Research Prototype** — For academic research purposes only.  
> This system is NOT a clinically validated diagnostic tool and MUST NOT be used for clinical decisions.

---

## Research Question

> *Can a structured workflow combining visual evidence, anatomical localization, clinical context, and verification reduce errors in AI-generated X-ray reports?*

---

## Project Overview

A structured evidence-based framework for reliable X-ray report generation using multimodal AI (Gemini 2.5 Flash). The framework investigates whether a five-stage structured workflow reduces:

- Hallucinations (unsupported findings)
- Incorrect anatomical localization
- Missing important findings
- Clinical-context misinterpretation

Supports two X-ray domains: **Chest X-rays** (VinDr-CXR) and **Fracture X-rays** (FracAtlas).

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- Git
- Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/app/apikey))

### 2. Clone and Setup
```powershell
git clone <repository-url>
cd medical-vision-diagnostics

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment
```powershell
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 4. Verify Environment
```powershell
python scripts/verify_environment.py
```

### 5. Start Backend API
```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
- **Interactive Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **OpenAPI Schema**: [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)

### 6. API Endpoints Overview
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health, database connectivity, and Gemini config status |
| `POST` | `/cases` | Initialize research case with optional clinical history |
| `GET` | `/cases` | List research cases with domain and status filtering |
| `GET` | `/cases/{id}` | Retrieve case details, images, and clinical context |
| `POST` | `/upload` | Secure image upload (PNG, JPEG, DICOM) with metadata extraction |
| `POST` | `/analyze` | Multimodal analysis trigger (Phase 5 structured status) |
| `POST` | `/verify` | Claim-level visual evidence verification |
| `POST` | `/report` | Structured findings and impression report generation |
| `POST` | `/experiments/run` | Register research experiment ablation run |
| `GET` | `/experiments/{id}` | Fetch experiment configuration and quantitative metrics |

### 7. Run Unit & Integration Tests
```powershell
pytest tests/ -v
```

### 8. Start Frontend (Phase 11)
```powershell
streamlit run frontend/app.py
```

---

## Project Structure

```
medical-vision-diagnostics/
├── backend/                   # FastAPI backend
│   ├── api/                   # Route handlers
│   ├── core/                  # Five-stage workflow modules
│   ├── ai/                    # Gemini client and prompts
│   ├── schemas/               # Pydantic request/response models
│   ├── database/              # SQLModel + SQLite
│   └── services/              # Workflow orchestration
├── frontend/                  # Streamlit dashboard
├── data/                      # Dataset storage (not committed)
├── experiments/               # A/B/C/D experiment runners
├── evaluation/                # Metrics modules
├── scripts/                   # Setup and inspection utilities
├── tests/                     # Unit and integration tests
├── outputs/                   # Generated reports and results
└── docs/                      # Architecture and methodology docs
```

---

## Five-Stage Workflow

| Stage | Question | Purpose |
|-------|----------|---------|
| 1. Observation | What is visible? | Extract visual findings |
| 2. Localization | Where is the finding? | Anatomical region mapping |
| 3. Clinical Context | What does history say? | Integrate patient history |
| 4. Verification | Is the finding supported? | Cross-validate evidence |
| 5. Report Generation | What should the report contain? | Structured final report |

---

## Experimental Conditions

| Experiment | Inputs | Description |
|-----------|--------|-------------|
| A — Direct Baseline | X-ray | Direct image-to-report |
| B — Context-Aware | X-ray + History | With clinical context |
| C — Structured Observation | X-ray + Anatomy | With structured workflow |
| D — Proposed Framework | X-ray + History + Full Workflow | Complete five-stage system |

---

## Datasets

| Dataset | Domain | Images | Source |
|---------|--------|--------|--------|
| VinDr-CXR | Chest X-rays | ~18,000 | [PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/) |
| FracAtlas | Fracture X-rays | ~4,083 | [Figshare](https://figshare.com/articles/dataset/The_dataset/22363012) |

> ⚠️ Datasets require separate access credentials. See `docs/dataset_description.md`.

---

## Documentation
- [Architecture & Design](docs/architecture.md)
- [FastAPI API Documentation](docs/api_documentation.md)
- [Database Design & ER Diagram](docs/database_design.md)
- [Image Preprocessing & DICOM Pipeline](docs/preprocessing_pipeline.md)
- [Dataset Description & Inspection](docs/dataset_description.md)
- [Experiment Protocol](docs/experiment_protocol.md)

---

## Disclaimer

This is a **research prototype** built for academic investigation.  
It does not constitute medical advice and has not been clinically validated.  
All outputs must be reviewed by qualified medical professionals before any clinical use.
