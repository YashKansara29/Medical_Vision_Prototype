"""
backend/ai package
==================
Multimodal Google Gemini integration, structured prompt templates, and Pydantic response parsers.
"""

# Import Gemini AI client, prompts, and response parsers
from backend.ai.gemini_client import (
    GeminiAuthError,
    GeminiClient,
    GeminiClientError,
    GeminiGenerationResult,
    GeminiInputError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiResponseError,
    gemini_client,
)
# Import Gemini AI client, prompts, and response parsers
from backend.ai.prompts import PROMPT_VERSION, get_prompt
# Import Gemini AI client, prompts, and response parsers
from backend.ai.response_parser import (
    ConfidenceLevel,
    FindingModel,
    LateralityEnum,
    ResponseParseError,
    StructuredXRayReport,
    parse_gemini_json_response,
)

__all__ = [
    "GeminiClient",
    "gemini_client",
    "GeminiGenerationResult",
    "GeminiClientError",
    "GeminiAuthError",
    "GeminiRateLimitError",
    "GeminiNetworkError",
    "GeminiInputError",
    "GeminiResponseError",
    "get_prompt",
    "PROMPT_VERSION",
    "StructuredXRayReport",
    "FindingModel",
    "LateralityEnum",
    "ConfidenceLevel",
    "ResponseParseError",
    "parse_gemini_json_response",
]
