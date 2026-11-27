"""
backend/config.py
=================
Central application configuration using Pydantic Settings.

How it works:
- Reads values from the .env file at startup.
- Provides typed, validated settings to all other modules.
- A single instance `settings` is imported wherever configuration is needed.

Research Note:
- GEMINI_MODEL and PROMPT_VERSION are logged with every experiment result
  to ensure reproducibility of AI-generated outputs.
"""

# Manipulate filesystem paths cleanly
from pathlib import Path
# Load typed configuration from environment variables
from pydantic_settings import BaseSettings, SettingsConfigDict
# Validate structured data models and schemas
from pydantic import Field


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.

    Fields are typed so Pydantic will validate them at startup.
    If a required field is missing, the app will fail fast with a clear error.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",          # Ignore any extra env vars not declared here
    )

    # ── Gemini AI Configuration ─────────────────────────────────────────────
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key. Get one at https://aistudio.google.com/app/apikey",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        description="Gemini model identifier. Logged with each experiment.",
    )
    gemini_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Lower = more deterministic. "
                    "NOTE: Low temperature does NOT guarantee identical outputs.",
    )
    gemini_max_output_tokens: int = Field(
        default=8192,
        description="Maximum tokens in Gemini response.",
    )

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="sqlite:///./medical_vision.db",
        description="SQLite database URL.",
    )

    # ── Storage Paths ────────────────────────────────────────────────────────
    image_storage_path: Path = Field(
        default=Path("./outputs/images"),
        description="Directory for uploaded X-ray images.",
    )
    report_storage_path: Path = Field(
        default=Path("./outputs/reports"),
        description="Directory for generated PDF/text reports.",
    )
    evidence_map_path: Path = Field(
        default=Path("./outputs/evidence_maps"),
        description="Directory for localization evidence visualizations.",
    )
    experiment_results_path: Path = Field(
        default=Path("./outputs/experiment_results"),
        description="Directory for raw experiment result JSON files.",
    )

    # ── Dataset Paths ─────────────────────────────────────────────────────────
    vindr_cxr_path: Path = Field(
        default=Path("./data/raw/vindr_cxr"),
        description="Root path of the VinDr-CXR dataset.",
    )
    fracatlas_path: Path = Field(
        default=Path("./data/raw/fracatlas"),
        description="Root path of the FracAtlas dataset.",
    )

    # ── Application ───────────────────────────────────────────────────────────
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)

    # ── Research Versioning ───────────────────────────────────────────────────
    prompt_version: str = Field(
        default="v1.0",
        description="Version label for prompt templates. Logged with experiments.",
    )

    def ensure_output_dirs(self) -> None:
        """
        Create all output directories if they do not exist.
        Called once at application startup.
        """
        dirs = [
            self.image_storage_path,
            self.report_storage_path,
            self.evidence_map_path,
            self.experiment_results_path,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    @property
    def is_development(self) -> bool:
        """Is development."""
        return self.app_env.lower() == "development"

    @property
    def gemini_configured(self) -> bool:
        """True if a real API key has been provided."""
        return bool(self.gemini_api_key) and self.gemini_api_key != "your_gemini_api_key_here"


# ── Module-level singleton ────────────────────────────────────────────────────
# Import this in other modules:
#   from backend.config import settings
settings = Settings()
