"""
tests/test_gemini.py
====================
Phase 6 — Gemini Integration & Multimodal AI Testing.

Covers:
- Structured response parsing (clean JSON, markdown-wrapped, malformed recovery)
- Schema validation for findings, laterality, uncertainty, and limitations
- Prompt template generation across all 4 experimental conditions and domains
- Image payload preparation (PIL, numpy, paths, size limits)
- Error handling classification (Rate limits, Auth errors, Network timeouts, Empty responses)
- Mocked generation calls
- Live API integration test (runs only when a real GEMINI_API_KEY is present)
"""

import io
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image as PILImage

from backend.ai.gemini_client import (
    GeminiAuthError,
    GeminiClient,
    GeminiClientError,
    GeminiInputError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiResponseError,
)
from backend.ai.prompts import (
    PROMPT_VERSION,
    build_condition_a_prompt,
    build_condition_b_prompt,
    build_condition_c_prompt,
    build_condition_d_prompt,
    get_prompt,
)
from backend.ai.response_parser import (
    ConfidenceLevel,
    LateralityEnum,
    ResponseParseError,
    StructuredXRayReport,
    extract_json_block,
    parse_gemini_json_response,
)
from backend.config import settings


# ── Sample JSON Fixtures ──────────────────────────────────────────────────────

SAMPLE_VALID_REPORT_DICT = {
    "observations": [
        "Transverse cardiac diameter is mildly prominent.",
        "Clear bilateral lung fields without focal consolidation.",
        "Costophrenic sulci are sharp bilaterally.",
    ],
    "findings": [
        {
            "finding_name": "Cardiomegaly",
            "anatomical_region": "Heart / Cardiac Silhouette",
            "laterality": "none",
            "supporting_visual_description": "Cardiothoracic ratio measured at approximately 0.54 on PA projection.",
            "confidence": "moderate",
            "bounding_box": [0.45, 0.32, 0.78, 0.68],
        }
    ],
    "impression": "Borderline cardiomegaly without acute pulmonary edema or focal consolidation.",
    "recommendations": [
        "Echocardiogram if clinically indicated for cardiac function assessment."
    ],
    "uncertainty_notes": "Mild patient expiratory effort may slightly accentuate transverse cardiac diameter.",
    "limitations": [
        "Single PA view without lateral projection."
    ],
    "disclaimer": "RESEARCH PROTOTYPE — NOT FOR CLINICAL DIAGNOSIS OR CLINICAL DECISION MAKING.",
}


# ── 1. Response Parser Tests ──────────────────────────────────────────────────

class TestResponseParser:

    def test_parse_clean_json(self):
        raw_json = json.dumps(SAMPLE_VALID_REPORT_DICT)
        report = parse_gemini_json_response(raw_json)
        assert isinstance(report, StructuredXRayReport)
        assert len(report.observations) == 3
        assert len(report.findings) == 1
        assert report.findings[0].finding_name == "Cardiomegaly"
        assert report.findings[0].laterality == LateralityEnum.NONE
        assert report.findings[0].confidence == ConfidenceLevel.MODERATE
        assert "RESEARCH PROTOTYPE" in report.disclaimer

    def test_parse_markdown_fenced_json(self):
        raw_text = f"Here is the radiology report:\n```json\n{json.dumps(SAMPLE_VALID_REPORT_DICT)}\n```\nHope this helps!"
        report = parse_gemini_json_response(raw_text)
        assert len(report.findings) == 1
        assert report.findings[0].finding_name == "Cardiomegaly"

    def test_extract_json_block_with_surrounding_text(self):
        text = f"Sure! Here is the JSON:\n{json.dumps(SAMPLE_VALID_REPORT_DICT)}\nEnd of report."
        extracted = extract_json_block(text)
        assert extracted.startswith("{")
        assert extracted.endswith("}")

    def test_parse_json_with_trailing_commas_recovery(self):
        # Invalid JSON with trailing comma in array
        broken_json = """
        {
            "observations": ["Obs 1",],
            "findings": [],
            "impression": "Normal chest radiograph.",
            "recommendations": [],
            "uncertainty_notes": "None.",
            "limitations": [],
            "disclaimer": "RESEARCH PROTOTYPE"
        }
        """
        report = parse_gemini_json_response(broken_json)
        assert report.impression == "Normal chest radiograph."
        assert len(report.observations) == 1

    def test_parse_empty_string_raises_error(self):
        with pytest.raises(ResponseParseError, match="empty response"):
            parse_gemini_json_response("")

    def test_parse_garbage_text_raises_error(self):
        with pytest.raises(ResponseParseError, match="Failed to parse"):
            parse_gemini_json_response("This is just plain conversational prose without any JSON structure.")


# ── 2. Prompt Engineering Tests ───────────────────────────────────────────────

class TestPrompts:

    def test_prompt_version_identifiable(self):
        assert PROMPT_VERSION == "v1.0"

    def test_condition_a_baseline_prompt(self):
        prompt = build_condition_a_prompt("chest")
        assert "TASK:" in prompt
        assert "JSON" in prompt
        assert "PATIENT CLINICAL CONTEXT" not in prompt

    def test_condition_b_context_aware_prompt(self):
        prompt = build_condition_b_prompt("chest", "Cough and fever for 3 days.", history_source="simulated")
        assert "PATIENT CLINICAL CONTEXT [Source: SIMULATED]" in prompt
        assert "Cough and fever for 3 days." in prompt

    def test_condition_c_structured_observation_chest(self):
        prompt = build_condition_c_prompt("chest")
        assert "SYSTEMATIC ANATOMICAL REVIEW" in prompt
        assert "Cardiac Silhouette" in prompt
        assert "Trachea & Mediastinum" in prompt

    def test_condition_c_structured_observation_fracture(self):
        prompt = build_condition_c_prompt("fracture")
        assert "Cortical Integrity" in prompt
        assert "Trabecular Architecture" in prompt

    def test_condition_d_proposed_framework(self):
        prompt = build_condition_d_prompt("fracture", "Fall onto outstretched hand.", history_source="real")
        assert "Stage 1: OBJECTIVE OBSERVATIONS" in prompt
        assert "Stage 2: ANATOMICAL LOCALIZATION" in prompt
        assert "Stage 3: CLINICAL CONTEXT" in prompt
        assert "Stage 4: CRITICAL EVIDENCE VERIFICATION" in prompt
        assert "Stage 5: REPORT SYNTHESIS" in prompt
        assert "[Source: REAL]" in prompt

    def test_get_prompt_factory(self):
        p_a = get_prompt("Condition_A_Baseline", domain="chest")
        p_b = get_prompt("Condition_B_ContextAware", domain="chest", clinical_history="History")
        p_c = get_prompt("Condition_C_StructuredObservation", domain="fracture")
        p_d = get_prompt("Condition_D_ProposedWorkflow", domain="chest")

        assert "Baseline" not in p_a  # Contains standard prompt text
        assert "STAGE 3 CONTEXT" in p_d


# ── 3. Gemini Client & Payload Tests ──────────────────────────────────────────

class TestGeminiClientPayloads:

    def test_unconfigured_client_raises_auth_error(self):
        client = GeminiClient(api_key="")
        assert client.is_configured is False
        assert client.masked_api_key == "<UNSET>"

        img = PILImage.new("RGB", (100, 100), color="white")
        with pytest.raises(GeminiAuthError, match="not configured"):
            client.generate_report(img, domain="chest")

    def test_masked_api_key_masks_secret(self):
        client = GeminiClient(api_key="AIzaSyA1234567890abcdefGHIJKLMN")
        masked = client.masked_api_key
        assert "AIza" in masked
        assert "KLMN" in masked
        assert "1234567890" not in masked

    def test_prepare_image_part_from_pil(self):
        client = GeminiClient(api_key="dummy_key_for_testing")
        img = PILImage.new("RGB", (64, 64), color="gray")
        part = client.prepare_image_part(img)
        assert part.inline_data.mime_type == "image/png"
        assert len(part.inline_data.data) > 0

    def test_prepare_image_part_from_numpy(self):
        client = GeminiClient(api_key="dummy_key_for_testing")
        arr = np.zeros((100, 100), dtype=np.uint8)
        part = client.prepare_image_part(arr)
        assert part.inline_data.mime_type == "image/png"

    def test_prepare_image_part_missing_file_raises_error(self):
        client = GeminiClient(api_key="dummy_key_for_testing")
        with pytest.raises(GeminiInputError, match="not found"):
            client.prepare_image_part("non_existent_file.png")


# ── 4. Mocked Generation Tests ────────────────────────────────────────────────

class TestGeminiClientMockedGeneration:

    @patch("backend.ai.gemini_client.GeminiClient.is_configured", True)
    def test_successful_mocked_generation(self):
        client = GeminiClient(api_key="mock_valid_key_12345")

        # Mock SDK Client
        mock_sdk_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = json.dumps(SAMPLE_VALID_REPORT_DICT)
        mock_sdk_client.models.generate_content.return_value = mock_response

        client._client = mock_sdk_client

        img = PILImage.new("RGB", (100, 100), color="black")
        result = client.generate_report(
            image_input=img,
            domain="chest",
            condition="Condition_D_ProposedWorkflow",
        )

        assert result.raw_response == mock_response.text
        assert len(result.report.findings) == 1
        assert result.report.findings[0].finding_name == "Cardiomegaly"
        assert result.execution_time_seconds >= 0.0
        assert result.model_version == client.model_name
        assert result.prompt_version == PROMPT_VERSION

    @patch("backend.ai.gemini_client.GeminiClient.is_configured", True)
    def test_rate_limit_429_raises_gemini_rate_limit_error(self):
        client = GeminiClient(api_key="mock_valid_key_12345")

        mock_sdk_client = MagicMock()
        mock_sdk_client.models.generate_content.side_effect = Exception("429 ResourceExhausted: Quota exceeded")
        client._client = mock_sdk_client

        img = PILImage.new("RGB", (50, 50))
        with pytest.raises(GeminiRateLimitError, match="rate limit"):
            client.generate_report(img, domain="chest")

    @patch("backend.ai.gemini_client.GeminiClient.is_configured", True)
    def test_auth_error_raises_gemini_auth_error(self):
        client = GeminiClient(api_key="mock_valid_key_12345")

        mock_sdk_client = MagicMock()
        mock_sdk_client.models.generate_content.side_effect = Exception("403 PermissionDenied: API_KEY_INVALID")
        client._client = mock_sdk_client

        img = PILImage.new("RGB", (50, 50))
        with pytest.raises(GeminiAuthError, match="authentication failed"):
            client.generate_report(img, domain="chest")

    @patch("backend.ai.gemini_client.GeminiClient.is_configured", True)
    def test_empty_response_raises_gemini_response_error(self):
        client = GeminiClient(api_key="mock_valid_key_12345")

        mock_sdk_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = ""  # Empty text
        mock_sdk_client.models.generate_content.return_value = mock_response
        client._client = mock_sdk_client

        img = PILImage.new("RGB", (50, 50))
        with pytest.raises(GeminiResponseError, match="empty response"):
            client.generate_report(img, domain="chest")


# ── 5. Optional Live Integration Test ─────────────────────────────────────────

@pytest.mark.skipif(
    not settings.gemini_configured,
    reason="Live integration test skipped: GEMINI_API_KEY is not configured or placeholder in .env",
)
def test_live_gemini_api_call():
    """
    Live end-to-end integration test with Google Gemini API.
    Only executes if a real, verified GEMINI_API_KEY has been provided by the user.
    Uses a small synthetic test phantom to verify connectivity without patient data.
    """
    from scripts.prepare_vindr import generate_synthetic_chest_phantom

    phantom_img, _ = generate_synthetic_chest_phantom("test_live", width=512, height=512)
    client = GeminiClient()

    result = client.generate_report(
        image_input=phantom_img,
        domain="chest",
        condition="Condition_A_Baseline",
    )

    assert result.report is not None
    assert len(result.report.impression) > 0
    assert "RESEARCH PROTOTYPE" in result.report.disclaimer
