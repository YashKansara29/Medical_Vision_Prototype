# FastAPI Backend API Documentation

> **Medical Vision & Diagnostics**: A Structured Evidence-Based Framework for Reliable X-Ray Report Generation  
> **Phase**: 5 — FastAPI Backend Development  
> **Service Base URL**: `http://127.0.0.1:8000`  
> **Interactive Swagger Documentation**: `http://127.0.0.1:8000/docs`  
> **ReDoc Documentation**: `http://127.0.0.1:8000/redoc`  
> **OpenAPI Specification**: `http://127.0.0.1:8000/openapi.json`  

---

## 1. Architecture Overview

The FastAPI backend serves as the research operating engine, orchestrating:
- Relational case metadata and clinical history persistence via SQLModel (`medical_vision.db`).
- Secure, validated X-ray image ingestion (`outputs/images/uploads/`), strictly segregating clinical test cases from raw benchmark datasets.
- Multimodal analysis, claim verification, and report generation workflows.
- Scientific ablation experiment tracking and quantitative metric evaluations.

```
Client (Streamlit / cURL / Swagger)
              │
              ▼
      [FastAPI Engine] (backend/main.py)
      ├── Lifespan Hook (Directory validation & DB init)
      ├── CORS & Centralized Error Handlers
      │
      ├── /health                ──> Connectivity & status check
      ├── /cases                 ──> Create & retrieve research cases
      ├── /upload                ──> Path-safe, verified image ingestion
      ├── /analyze               ──> Multimodal vision analysis trigger
      ├── /verify                ──> Claim-level evidence verification
      ├── /report                ──> Structured findings & impression generation
      └── /experiments           ──> Ablation configuration & metric retrieval
              │
              ▼
   [Storage & SQLModel Layer]
```

---

## 2. Server Startup

### Development Server
Run using PowerShell inside the project virtual environment:

```powershell
.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 3. Detailed Endpoint Reference

### 3.1 `GET /health`
Validates that the service, underlying database, and configuration are operating normally.

- **Method**: `GET`
- **Path**: `/health`
- **Response `200 OK`**:
```json
{
  "status": "healthy",
  "database": "connected",
  "environment": "development",
  "gemini_configured": false,
  "prompt_version": "v1.0"
}
```

---

### 3.2 `POST /cases`
Creates a new diagnostic research case. Can optionally include clinical history notes.

- **Method**: `POST`
- **Path**: `/cases`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
```json
{
  "domain": "chest",
  "clinical_history": {
    "history_text": "72-year-old male presenting with acute dyspnea, fever, and productive cough.",
    "source_type": "simulated"
  }
}
```
- **Response `201 Created`**:
```json
{
  "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "domain": "chest",
  "created_at": "2026-11-01T17:00:00Z",
  "status": "pending"
}
```

---

### 3.3 `GET /cases` & `GET /cases/{id}`

#### List Cases
- **Method**: `GET`
- **Path**: `/cases?domain=chest&status=pending&limit=50&offset=0`
- **Response `200 OK`**: Array of `CaseResponse` objects.

#### Get Case Detail
- **Method**: `GET`
- **Path**: `/cases/{case_id}`
- **Response `200 OK`**:
```json
{
  "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "domain": "chest",
  "created_at": "2026-11-01T17:00:00Z",
  "status": "pending",
  "images": [
    {
      "image_id": "8bb319c5-8f6a-4d37-9750-cf87102e3b8a",
      "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "file_path": "outputs/images/uploads/3fa85f64_9b2e_chest_xray.png",
      "image_format": "PNG",
      "width": 1024,
      "height": 1024,
      "metadata": {
        "channels": 1,
        "bit_depth": 8
      }
    }
  ],
  "clinical_history": {
    "history_id": "d04a79ce-816b-4e19-8eb4-97223e7f4c51",
    "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "history_text": "72-year-old male presenting with acute dyspnea...",
    "source_type": "simulated"
  }
}
```

---

### 3.4 `POST /upload`
Uploads an X-ray image (PNG, JPEG, DICOM, TIFF, BMP) and associates it with an existing case.

- **Method**: `POST`
- **Path**: `/upload`
- **Headers**: `Content-Type: multipart/form-data`
- **Form Fields**:
  - `case_id` (string, required): Case UUID.
  - `file` (binary, required): Image file.
- **Security Protections**:
  - Max file size limit: 50MB.
  - Path traversal detection.
  - Format verification: Non-image or corrupted files are immediately rejected.
- **Response `201 Created`**:
```json
{
  "image_id": "8bb319c5-8f6a-4d37-9750-cf87102e3b8a",
  "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "file_path": "outputs/images/uploads/3fa85f64_9b2e_chest_xray.png",
  "image_format": "PNG",
  "width": 1024,
  "height": 1024,
  "metadata": {
    "channels": 1,
    "bit_depth": 8
  }
}
```

---

### 3.5 `POST /analyze`
Triggers multimodal vision analysis on a case.

- **Method**: `POST`
- **Path**: `/analyze`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
```json
{
  "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "model_version": "gemini-2.5-flash",
  "prompt_version": "v1.0-structured",
  "experiment_condition": "Condition_C_Verified"
}
```
- **Response `200 OK` (Phase 5 Stub)**:
```json
{
  "analysis_id": null,
  "case_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "status": "not_implemented",
  "model_version": "gemini-2.5-flash",
  "prompt_version": "v1.0-structured",
  "experiment_condition": "Condition_C_Verified",
  "message": "Multimodal AI analysis workflow is scheduled for Phase 6 (Gemini Integration) and Phase 7 (Core Workflow). No synthetic or fabricated AI diagnoses are generated in Phase 5.",
  "localizations": []
}
```

---

### 3.6 `POST /verify`
Verifies an individual clinical assertion against visual evidence.

- **Method**: `POST`
- **Path**: `/verify`
- **Request Body**:
```json
{
  "analysis_id": "mock-analysis-123",
  "claim": "Right lower lobe airspace consolidation with air bronchograms.",
  "verification_method": "vlm_roi_reinspection"
}
```
- **Response `200 OK` (Phase 5 Stub)**:
```json
{
  "verification_id": null,
  "analysis_id": "mock-analysis-123",
  "claim": "Right lower lobe airspace consolidation with air bronchograms.",
  "status": "not_implemented",
  "evidence_status": "inconclusive",
  "localization_status": "not_applicable",
  "message": "Claim-level visual verification workflow is scheduled for Phase 8 (Evidence and Localization Verification)."
}
```

---

### 3.7 `POST /report`
Synthesizes a structured findings and impression report from verified evidence.

- **Method**: `POST`
- **Path**: `/report`
- **Request Body**:
```json
{
  "analysis_id": "mock-analysis-123",
  "include_uncertainty_notes": true
}
```
- **Response `200 OK` (Phase 5 Stub)**:
```json
{
  "report_id": null,
  "analysis_id": "mock-analysis-123",
  "status": "not_implemented",
  "report_text": "",
  "uncertainty_notes": "",
  "message": "Diagnostic report generation is scheduled for Phase 7 (Core Workflow). No fabricated reports are produced in Phase 5."
}
```

---

### 3.8 `POST /experiments/run` & `GET /experiments/{id}`

#### Run Experiment
- **Method**: `POST`
- **Path**: `/experiments/run`
- **Request Body**:
```json
{
  "condition": "Condition_C_Verified",
  "configuration": {
    "model": "gemini-2.5-flash",
    "temperature": 0.1,
    "prompt_version": "v1.0"
  }
}
```
- **Response `201 Created`**:
```json
{
  "experiment_id": "90e27189-e14b-4654-8cbb-607d722bfcf8",
  "condition": "Condition_C_Verified",
  "configuration": {
    "model": "gemini-2.5-flash",
    "temperature": 0.1,
    "prompt_version": "v1.0"
  },
  "execution_time": "2026-11-01T17:05:00Z",
  "results_count": 0,
  "results": []
}
```

#### Get Experiment Details & Metrics
- **Method**: `GET`
- **Path**: `/experiments/{experiment_id}`
- **Response `200 OK`**: Returns experiment configuration, execution time, and array of quantitative metrics (`metric_name`, `metric_value`).

---

## 4. Error Handling & HTTP Status Codes

The API enforces standardized JSON error envelopes:

```json
{
  "error": "Error Category",
  "detail": "Descriptive explanation of the failure",
  "status_code": 400
}
```

| HTTP Code | Description | Typical Cause |
|---|---|---|
| `200 OK` | Request succeeded | Successful GET, query, or Phase 5 stub response |
| `201 Created` | Resource created | Successful case, image upload, or experiment registration |
| `400 Bad Request` | Client error | Unsupported image format, corrupt image bytes, file size > 50MB |
| `404 Not Found` | Resource not found | Invalid `case_id` or `experiment_id` |
| `422 Unprocessable` | Schema validation error | Invalid domain, missing required fields |
| `500 Server Error` | Unexpected failure | Unhandled exceptions (logged with stack traces) |
