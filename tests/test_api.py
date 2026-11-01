"""
tests/test_api.py
=================
Phase 5 — FastAPI Backend Integration & Endpoint Tests.

Covers:
- GET /health (database and app status)
- POST /cases (case creation, validation, clinical context attachment)
- GET /cases/{id} (case retrieval and detail response)
- GET /cases (listing with filters)
- POST /upload (X-ray image upload, security checks, metadata extraction, database persistence)
- POST /analyze (analysis trigger, case validation, image check, non-fabrication stub)
- POST /verify (claim verification stub)
- POST /report (report generation stub)
- POST /experiments/run & GET /experiments/{id} (experiment registration and retrieval)
- GET /docs & GET /openapi.json (Swagger schema verification)
"""

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage
from starlette.testclient import TestClient

from backend.database.connection import get_engine, init_db
from backend.main import app
from backend.services.storage_service import storage_service


# ── Test Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Provides a TestClient with a clean temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    test_engine = get_engine(f"sqlite:///{db_path}")
    init_db(test_engine)

    # Use a temporary upload directory for testing
    with tempfile.TemporaryDirectory() as upload_tmp:
        storage_service.upload_dir = Path(upload_tmp)

        with TestClient(app) as test_client:
            yield test_client

    test_engine.dispose()
    if db_path.exists():
        try:
            db_path.unlink()
        except PermissionError:
            pass


@pytest.fixture
def sample_png_bytes() -> io.BytesIO:
    """Generates valid in-memory PNG image bytes."""
    buf = io.BytesIO()
    arr = np.random.randint(20, 240, (256, 256), dtype=np.uint8)
    PILImage.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return buf


# ── 1. Health Endpoint Tests ──────────────────────────────────────────────────

def test_health_check(client):
    """GET /health must return 200 with healthy status and connected database."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"] == "connected"
    assert "environment" in data
    assert "gemini_configured" in data


# ── 2. Case Management Tests ──────────────────────────────────────────────────

def test_create_case_success(client):
    """POST /cases creates a new case with clinical history."""
    payload = {
        "domain": "chest",
        "clinical_history": {
            "history_text": "70yo male with progressive cough and fever.",
            "source_type": "simulated",
        },
    }
    response = client.post("/cases", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["domain"] == "chest"
    assert data["status"] == "pending"
    assert "case_id" in data


def test_create_case_invalid_domain_fails(client):
    """POST /cases with an unsupported domain returns 422."""
    payload = {"domain": "neurology"}
    response = client.post("/cases", json=payload)
    assert response.status_code == 422


def test_get_case_detail_success(client):
    """GET /cases/{id} returns full case details including history."""
    # Create case
    case_res = client.post("/cases", json={"domain": "fracture"})
    case_id = case_res.json()["case_id"]

    # Retrieve
    response = client.get(f"/cases/{case_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["case_id"] == case_id
    assert data["domain"] == "fracture"
    assert isinstance(data["images"], list)


def test_get_case_not_found(client):
    """GET /cases/{id} with invalid ID returns 404."""
    response = client.get("/cases/non-existent-uuid-12345")
    assert response.status_code == 404


def test_list_cases_filtering(client):
    """GET /cases lists cases and filters by domain."""
    response = client.get("/cases?domain=chest")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    for c in data:
        assert c["domain"] == "chest"


# ── 3. Upload Endpoint Tests ──────────────────────────────────────────────────

def test_upload_image_success(client, sample_png_bytes):
    """POST /upload uploads valid image, saves file, and registers in DB."""
    # Create case first
    case_res = client.post("/cases", json={"domain": "chest"})
    case_id = case_res.json()["case_id"]

    files = {"file": ("chest_xray.png", sample_png_bytes, "image/png")}
    data = {"case_id": case_id}

    response = client.post("/upload", data=data, files=files)
    assert response.status_code == 201
    img_data = response.json()
    assert img_data["case_id"] == case_id
    assert img_data["width"] == 256
    assert img_data["height"] == 256
    assert img_data["image_format"] == "PNG"

    # Verify image appears in case detail
    case_detail = client.get(f"/cases/{case_id}").json()
    assert len(case_detail["images"]) == 1
    assert case_detail["images"][0]["image_id"] == img_data["image_id"]


def test_upload_image_non_existent_case_fails(client, sample_png_bytes):
    """POST /upload with non-existent case_id returns 404."""
    files = {"file": ("chest_xray.png", sample_png_bytes, "image/png")}
    data = {"case_id": "invalid-case-id-999"}
    response = client.post("/upload", data=data, files=files)
    assert response.status_code == 404


def test_upload_invalid_file_extension_fails(client):
    """POST /upload with unsupported file extension (.exe) returns 400."""
    case_res = client.post("/cases", json={"domain": "fracture"})
    case_id = case_res.json()["case_id"]

    fake_file = io.BytesIO(b"malicious executable payload")
    files = {"file": ("exploit.exe", fake_file, "application/octet-stream")}
    data = {"case_id": case_id}

    response = client.post("/upload", data=data, files=files)
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_upload_corrupted_image_fails(client):
    """POST /upload with corrupted image bytes returns 400."""
    case_res = client.post("/cases", json={"domain": "chest"})
    case_id = case_res.json()["case_id"]

    corrupt_file = io.BytesIO(b"CORRUPTED_PNG_HEADER_GARBAGE")
    files = {"file": ("corrupt.png", corrupt_file, "image/png")}
    data = {"case_id": case_id}

    response = client.post("/upload", data=data, files=files)
    assert response.status_code == 400
    assert "failed image verification" in response.json()["detail"]


# ── 4. Analysis & Verification Endpoint Tests ─────────────────────────────────

def test_analyze_endpoint_with_image(client, sample_png_bytes):
    """POST /analyze with valid case and image returns Phase 5 structured status."""
    case_res = client.post("/cases", json={"domain": "chest"})
    case_id = case_res.json()["case_id"]

    # Upload image
    files = {"file": ("sample.png", sample_png_bytes, "image/png")}
    client.post("/upload", data={"case_id": case_id}, files=files)

    # Trigger analysis
    req = {
        "case_id": case_id,
        "model_version": "gemini-2.5-flash",
        "prompt_version": "v1.0-structured",
        "experiment_condition": "Condition_C_Verified",
    }
    response = client.post("/analyze", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["case_id"] == case_id
    assert data["status"] == "not_implemented"
    assert "Phase 6" in data["message"]


def test_analyze_endpoint_without_image_fails(client):
    """POST /analyze on a case with NO images returns 400."""
    case_res = client.post("/cases", json={"domain": "chest"})
    case_id = case_res.json()["case_id"]

    response = client.post("/analyze", json={"case_id": case_id})
    assert response.status_code == 400
    assert "no associated images" in response.json()["detail"]


def test_analyze_endpoint_invalid_case_fails(client):
    """POST /analyze with non-existent case returns 404."""
    response = client.post("/analyze", json={"case_id": "non-existent-case"})
    assert response.status_code == 404


def test_verify_endpoint(client):
    """POST /verify returns Phase 5 structured verification status."""
    payload = {
        "analysis_id": "mock-analysis-123",
        "claim": "Consolidation observed in right lower lobe.",
        "verification_method": "vlm_roi_reinspection",
    }
    response = client.post("/verify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "not_implemented"
    assert "Phase 8" in data["message"]


# ── 5. Report Endpoint Tests ──────────────────────────────────────────────────

def test_report_endpoint(client):
    """POST /report returns Phase 5 structured report generation status."""
    payload = {
        "analysis_id": "mock-analysis-456",
        "include_uncertainty_notes": True,
    }
    response = client.post("/report", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "not_implemented"
    assert "Phase 7" in data["message"]


# ── 6. Experiment Endpoint Tests ──────────────────────────────────────────────

def test_experiment_endpoints_lifecycle(client):
    """POST /experiments/run registers run, GET /experiments/{id} retrieves it."""
    # 1. Register experiment
    run_req = {
        "condition": "Condition_C_Verified",
        "configuration": {"temperature": 0.1, "model": "gemini-2.5-flash"},
    }
    create_res = client.post("/experiments/run", json=run_req)
    assert create_res.status_code == 201
    exp_data = create_res.json()
    exp_id = exp_data["experiment_id"]
    assert exp_data["condition"] == "Condition_C_Verified"

    # 2. Retrieve experiment
    get_res = client.get(f"/experiments/{exp_id}")
    assert get_res.status_code == 200
    fetched_data = get_res.json()
    assert fetched_data["experiment_id"] == exp_id
    assert fetched_data["configuration"]["temperature"] == 0.1


def test_get_experiment_not_found(client):
    """GET /experiments/{id} with invalid ID returns 404."""
    response = client.get("/experiments/non-existent-exp-999")
    assert response.status_code == 404


# ── 7. Swagger & OpenAPI Documentation Tests ──────────────────────────────────

def test_swagger_and_openapi_docs_accessible(client):
    """Verifies OpenAPI schema and Swagger documentation are reachable."""
    docs_res = client.get("/docs")
    assert docs_res.status_code == 200

    openapi_res = client.get("/openapi.json")
    assert openapi_res.status_code == 200
    schema = openapi_res.json()
    assert "paths" in schema
    assert "/health" in schema["paths"]
    assert "/cases" in schema["paths"]
    assert "/upload" in schema["paths"]
    assert "/analyze" in schema["paths"]
    assert "/verify" in schema["paths"]
    assert "/report" in schema["paths"]
    assert "/experiments/run" in schema["paths"]
    assert "/experiments/{experiment_id}" in schema["paths"]
