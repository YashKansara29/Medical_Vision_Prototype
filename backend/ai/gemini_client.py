"""
backend/ai/gemini_client.py
===========================
Phase 6 — Google Gemini Multimodal API Client.

Purpose:
    Wraps the official Google Gen AI Python SDK (google-genai v2.x) to perform
    multimodal X-ray understanding and structured diagnostic report generation.

Key Architecture & Compliance:
    1. Official SDK:
       Uses `from google import genai` and `from google.genai import types`.
       Avoids deprecated `google.generativeai` interfaces.
    2. API Key Security:
       API key is retrieved exclusively from `settings.gemini_api_key`.
       Keys are masked in all logs (e.g. 'AIza...****'). Secrets are never leaked.
    3. Payload Validation:
       Validates image byte bounds (< 20MB) and formats before transmission.
    4. Research Integrity (No Fabrication):
       If an API call fails (rate limit, network timeout, invalid key, or malformed
       output), an explicit exception is raised. Failed inferences are NEVER
       silently replaced with fabricated diagnostic text.
    5. Execution Profiling:
       Logs model_version, prompt_version, execution duration, and timestamp.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Handle in-memory byte and text streams
import io
# Configure application logging
import logging
# Measure execution duration and timing
import time
# Import symbols from dataclasses
from dataclasses import dataclass
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any, Optional, Union

# Perform numerical array and matrix operations
import numpy as np
# Load, inspect, and convert standard image formats
from PIL import Image as PILImage

# Import Gemini AI client, prompts, and response parsers
from backend.ai.prompts import PROMPT_VERSION, get_prompt
# Import Gemini AI client, prompts, and response parsers
from backend.ai.response_parser import (
    ResponseParseError,
    StructuredXRayReport,
    parse_gemini_json_response,
)
# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor

logger = logging.getLogger(__name__)

# Maximum payload size for Gemini multimodal inline image bytes
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB


# ── Custom Exceptions ─────────────────────────────────────────────────────────

class GeminiClientError(Exception):
    """Base exception for Gemini client failures."""
    pass


class GeminiAuthError(GeminiClientError):
    """Raised when API key is missing, unauthorized, or invalid."""
    pass


class GeminiRateLimitError(GeminiClientError):
    """Raised when API quota or rate limit (HTTP 429) is exceeded."""
    pass


class GeminiNetworkError(GeminiClientError):
    """Raised on connection timeouts, DNS, or network transport failures."""
    pass


class GeminiInputError(GeminiClientError):
    """Raised when the provided image payload is invalid, corrupt, or exceeds limits."""
    pass


class GeminiResponseError(GeminiClientError):
    """Raised when the model returns an empty, blocked, or completely unparsable response."""
    pass


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass
class GeminiGenerationResult:
    """
    Complete output package from a Gemini multimodal generation pass.
    """
    raw_response: str
    report: StructuredXRayReport
    model_version: str
    prompt_version: str
    experiment_condition: str
    execution_time_seconds: float
    timestamp: datetime


# ── Client Implementation ─────────────────────────────────────────────────────

class GeminiClient:
    """
    Manages interaction with the Google Gemini Multimodal API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
    ):
        """Initialize the instance."""
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_name = model_name or settings.gemini_model
        self.temperature = temperature if temperature is not None else settings.gemini_temperature
        self.processor = ImageProcessor()

        # Initialize official GenAI client if key is configured
        self._client: Any = None
        if self.is_configured:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
                logger.info(f"Gemini client initialized with model '{self.model_name}' (Key: {self.masked_api_key})")
            except Exception as e:
                logger.error(f"Failed to initialize google.genai Client: {e}")
                self._client = None
        else:
            logger.info("GeminiClient created in UNCONFIGURED state (no real API key provided).")

    @property
    def is_configured(self) -> bool:
        """True if a valid, non-placeholder API key is set."""
        return bool(self.api_key) and self.api_key != "your_gemini_api_key_here"

    @property
    def masked_api_key(self) -> str:
        """Returns masked API key for safe logging (e.g. 'AIza...****')."""
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            return "<UNSET>"
        if len(self.api_key) <= 8:
            return "****"
        return f"{self.api_key[:4]}...{self.api_key[-4:]}"

    def prepare_image_part(
        self,
        image_input: Union[str, Path, PILImage.Image, np.ndarray],
    ) -> Any:
        """
        Validates and converts image inputs into an SDK-compatible Part or PIL image.
        Supports:
        - File paths (PNG, JPEG, DICOM)
        - In-memory PIL Images
        - In-memory numpy arrays
        """
        from google.genai import types

        image_bytes: bytes

        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise GeminiInputError(f"Image file not found: {path}")

            if self.processor.is_dicom(path):
                # Process DICOM windowing and convert to 8-bit normalized PNG
                processed = self.processor.process(path)
                pil_img = processed.pil_image
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                image_bytes = buf.getvalue()
            else:
                image_bytes = path.read_bytes()

        elif isinstance(image_input, PILImage.Image):
            buf = io.BytesIO()
            # Ensure RGB mode
            img = image_input.convert("RGB") if image_input.mode != "RGB" else image_input
            img.save(buf, format="PNG")
            image_bytes = buf.getvalue()

        elif isinstance(image_input, np.ndarray):
            # Convert numpy array to PIL
            if len(image_input.shape) == 2:
                pil_img = PILImage.fromarray(image_input).convert("RGB")
            elif len(image_input.shape) == 3 and image_input.shape[2] == 3:
                pil_img = PILImage.fromarray(image_input)
            else:
                raise GeminiInputError(f"Unsupported numpy image shape: {image_input.shape}")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            image_bytes = buf.getvalue()

        else:
            raise GeminiInputError(f"Unsupported image input type: {type(image_input).__name__}")

        # Check payload size
        size_bytes = len(image_bytes)
        if size_bytes == 0:
            raise GeminiInputError("Image payload is empty (0 bytes).")
        if size_bytes > MAX_IMAGE_BYTES:
            raise GeminiInputError(
                f"Image payload size ({size_bytes / (1024 * 1024):.1f}MB) exceeds Gemini limit of {MAX_IMAGE_BYTES // (1024 * 1024)}MB."
            )

        return types.Part.from_bytes(data=image_bytes, mime_type="image/png")

    def generate_report(
        self,
        image_input: Union[str, Path, PILImage.Image, np.ndarray],
        domain: str,
        condition: str = "Condition_D_ProposedWorkflow",
        clinical_history: Optional[str] = None,
        history_source: str = "simulated",
    ) -> GeminiGenerationResult:
        """
        Executes a multimodal analysis pass.

        1. Validates API configuration.
        2. Encodes image into types.Part.
        3. Retrieves prompt template for the condition.
        4. Calls Gemini generate_content with JSON response MIME.
        5. Parses and validates response against StructuredXRayReport.
        6. Logs execution metrics.
        """
        if not self.is_configured or self._client is None:
            raise GeminiAuthError(
                "Gemini API key is not configured. Please add a valid GEMINI_API_KEY in your .env file."
            )

        from google.genai import types

        # Prepare image part
        image_part = self.prepare_image_part(image_input)

        # Build prompt
        prompt_text = get_prompt(
            condition=condition,
            domain=domain,
            clinical_history=clinical_history,
            history_source=history_source,
        )

        start_time = time.perf_counter()
        timestamp = datetime.now(timezone.utc)

        logger.info(
            f"Calling Gemini ({self.model_name}) | Domain: {domain} | Condition: {condition} | Prompt Version: {PROMPT_VERSION}"
        )

        # Call Gemini API with structured JSON output configuration
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=settings.gemini_max_output_tokens,
            response_mime_type="application/json",
        )

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=[image_part, prompt_text],
                    config=config,
                )
                break
            except Exception as e:
                err_str = str(e).lower()
                is_transient = "503" in err_str or "unavailable" in err_str or "high demand" in err_str or "429" in err_str
                if is_transient and attempt < max_retries:
                    wait_s = 2.5 * (attempt + 1)
                    logger.warning(f"Gemini API transient error ({e}). Retrying in {wait_s:.1f}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait_s)
                    continue

                duration = time.perf_counter() - start_time
                logger.error(f"Gemini API call failed after {duration:.2f}s: {e}")

                if "429" in err_str or "quota" in err_str or "rate limit" in err_str:
                    raise GeminiRateLimitError(f"Gemini API rate limit or quota exceeded: {e}") from e
                elif "401" in err_str or "403" in err_str or "api_key" in err_str or "permission" in err_str:
                    raise GeminiAuthError(f"Gemini authentication failed. Verify your GEMINI_API_KEY: {e}") from e
                elif "timeout" in err_str or "connection" in err_str or "unavailable" in err_str or "503" in err_str:
                    raise GeminiNetworkError(f"Network transport error calling Gemini API: {e}") from e
                else:
                    raise GeminiClientError(f"Gemini API request failed: {e}") from e

        duration = time.perf_counter() - start_time
        raw_text = getattr(response, "text", "") or ""

        if not raw_text.strip():
            # Check safety ratings or finish reason if text is empty
            raise GeminiResponseError("Gemini returned an empty response. Image content may have triggered safety filters.")

        # Parse and validate structured output
        try:
            parsed_report = parse_gemini_json_response(raw_text)
        except ResponseParseError as parse_err:
            logger.error(f"Failed to parse Gemini output as StructuredXRayReport: {parse_err}")
            raise GeminiResponseError(f"Malformed JSON response from Gemini: {parse_err}") from parse_err

        logger.info(f"Gemini call completed successfully in {duration:.2f}s. Extracted {len(parsed_report.findings)} findings.")

        return GeminiGenerationResult(
            raw_response=raw_text,
            report=parsed_report,
            model_version=self.model_name,
            prompt_version=PROMPT_VERSION,
            experiment_condition=condition,
            execution_time_seconds=duration,
            timestamp=timestamp,
        )


# Global Gemini client singleton
gemini_client = GeminiClient()
