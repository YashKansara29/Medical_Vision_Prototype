"""
frontend/api_client.py
======================
Phase 11 — Backend API HTTP Client.

Wraps all FastAPI backend endpoints for use from Streamlit pages.
Base URL defaults to http://127.0.0.1:8000.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Send HTTP requests to backend or external APIs
import httpx

logger = logging.getLogger(__name__)

BACKEND_BASE_URL = "http://127.0.0.1:8000"
TIMEOUT_SECONDS = 60


class BackendAPIError(Exception):
    """Raised when backend returns an error or is unreachable."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        """Initialize the instance."""
        super().__init__(message)
        self.status_code = status_code


class BackendAPIClient:
    """
    Thin HTTP client wrapping the Medical Vision FastAPI backend.
    All methods return parsed dicts or raise BackendAPIError on failure.
    """

    def __init__(self, base_url: str = BACKEND_BASE_URL):
        """Initialize the instance."""
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=TIMEOUT_SECONDS)

    def _get(self, path: str, params: Optional[Dict] = None) -> Any:
        """Get."""
        try:
            resp = self._client.get(path, params=params)
            if resp.status_code >= 400:
                raise BackendAPIError(resp.json().get("detail", resp.text), resp.status_code)
            return resp.json()
        except httpx.ConnectError:
            raise BackendAPIError("Backend is offline. Start the FastAPI server with: python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000")
        except BackendAPIError:
            raise
        except Exception as e:
            raise BackendAPIError(f"Request failed: {e}")

    def _post(self, path: str, json: Optional[Dict] = None, files=None, data=None) -> Any:
        """Post."""
        try:
            if files or data:
                resp = self._client.post(path, files=files, data=data)
            else:
                resp = self._client.post(path, json=json or {})
            if resp.status_code >= 400:
                detail = ""
                try:
                    detail = resp.json().get("detail", resp.text)
                except Exception:
                    detail = resp.text
                raise BackendAPIError(detail, resp.status_code)
            return resp.json()
        except httpx.ConnectError:
            raise BackendAPIError("Backend is offline. Start the FastAPI server with: python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000")
        except BackendAPIError:
            raise
        except Exception as e:
            raise BackendAPIError(f"Request failed: {e}")

    # ── Health ──────────────────────────────────────────────────────────────

    def check_health(self) -> Dict[str, Any]:
        """Check health."""
        return self._get("/health")

    # ── Dashboard ───────────────────────────────────────────────────────────

    def get_dashboard_summary(self) -> Dict[str, Any]:
        """Get dashboard summary."""
        return self._get("/dashboard/summary")

    # ── Cases ───────────────────────────────────────────────────────────────

    def list_cases(self, domain: Optional[str] = None, limit: int = 50, offset: int = 0) -> List[Dict]:
        """List cases."""
        params = {"limit": limit, "offset": offset}
        if domain:
            params["domain"] = domain
        return self._get("/cases", params=params)

    def get_case_detail(self, case_id: str) -> Dict[str, Any]:
        """Get case detail."""
        return self._get(f"/cases/{case_id}")

    def get_case_full(self, case_id: str) -> Dict[str, Any]:
        """Get case full."""
        return self._get(f"/cases/{case_id}/full")

    def create_case(self, domain: str, clinical_history: Optional[str] = None, history_source: str = "none") -> Dict[str, Any]:
        """Create case."""
        payload: Dict[str, Any] = {"domain": domain}
        if clinical_history and clinical_history.strip():
            payload["clinical_history"] = {
                "history_text": clinical_history.strip(),
                "source_type": history_source,
            }
        return self._post("/cases", json=payload)

    # ── Upload ──────────────────────────────────────────────────────────────

    def upload_image(self, case_id: str, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        # Determine MIME type
        """Upload image."""
        fname_lower = filename.lower()
        if fname_lower.endswith(".jpg") or fname_lower.endswith(".jpeg"):
            mime = "image/jpeg"
        elif fname_lower.endswith(".png"):
            mime = "image/png"
        elif fname_lower.endswith((".dcm", ".dicom")):
            mime = "application/dicom"
        elif fname_lower.endswith((".tif", ".tiff")):
            mime = "image/tiff"
        else:
            mime = "application/octet-stream"

        files = {"file": (filename, file_bytes, mime)}
        data = {"case_id": case_id}
        return self._post("/upload", files=files, data=data)

    # ── Analysis & Workflow ─────────────────────────────────────────────────

    def run_workflow(
        self,
        case_id: str,
        condition: str = "Condition_D_ProposedWorkflow",
        clinical_history: Optional[str] = None,
        history_source: str = "none",
        image_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run workflow."""
        payload: Dict[str, Any] = {
            "case_id": case_id,
            "condition": condition,
            "history_source": history_source,
        }
        if clinical_history:
            payload["clinical_history"] = clinical_history
        if image_id:
            payload["image_id"] = image_id
        return self._post("/workflow/run", json=payload)

    def get_workflow_results(self, case_id: str) -> Dict[str, Any]:
        """Get workflow results."""
        return self._get(f"/workflow/{case_id}")

    # ── Reports ─────────────────────────────────────────────────────────────

    def get_report(self, analysis_id: str) -> Dict[str, Any]:
        """Get report."""
        return self._post("/report", json={"analysis_id": analysis_id})

    # ── Experiments ─────────────────────────────────────────────────────────

    def list_experiments(self, condition: Optional[str] = None) -> List[Dict]:
        """List experiments."""
        params = {}
        if condition:
            params["condition"] = condition
        return self._get("/experiments", params=params)

    def get_experiment_detail(self, experiment_id: str) -> Dict[str, Any]:
        """Get experiment detail."""
        return self._get(f"/experiments/{experiment_id}")

    def get_comparison_metrics(self) -> Dict[str, Any]:
        """Get comparison metrics."""
        return self._get("/experiments/comparison/metrics")

    def run_experiment(self, condition: str, configuration: Optional[Dict] = None) -> Dict[str, Any]:
        """Run experiment."""
        return self._post("/experiments/run", json={"condition": condition, "configuration": configuration or {}})

    # ── Evidence ────────────────────────────────────────────────────────────

    def get_detector_assessment(self) -> Dict[str, Any]:
        """Get detector assessment."""
        return self._get("/evidence/detector-assessment")

    def evaluate_evidence(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate evidence."""
        return self._post("/evidence/evaluate", json=payload)

    def visualize_evidence(self, case_id: str, analysis_id: Optional[str] = None) -> Dict[str, Any]:
        """Visualize evidence."""
        payload: Dict[str, Any] = {"case_id": case_id}
        if analysis_id:
            payload["analysis_id"] = analysis_id
        return self._post("/evidence/visualize", json=payload)

    def get_image_bytes(self, image_id: str) -> bytes:
        """Get image bytes."""
        try:
            resp = self._client.get(f"/images/{image_id}/file")
            if resp.status_code >= 400:
                raise BackendAPIError(f"Image '{image_id}' not found", resp.status_code)
            return resp.content
        except httpx.ConnectError:
            raise BackendAPIError("Backend is offline.")
        except BackendAPIError:
            raise
        except Exception as e:
            raise BackendAPIError(f"Image fetch failed: {e}")

    def __del__(self):
        """Clean up resources on deletion."""
        try:
            self._client.close()
        except Exception:
            pass


# Singleton for Streamlit session reuse
_client_instance: Optional[BackendAPIClient] = None


def get_api_client() -> BackendAPIClient:
    """Get api client."""
    global _client_instance
    if _client_instance is None:
        _client_instance = BackendAPIClient()
    return _client_instance
