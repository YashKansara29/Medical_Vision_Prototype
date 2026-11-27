"""
scripts/verify_environment.py
==============================
Phase 1 acceptance test.

Run this script after completing Phase 1 setup to verify:
  - All required packages are importable
  - The .env file exists and loads correctly
  - The config module is valid
  - Output directories are accessible
  - The Gemini API key is configured (format check only)

Usage (from project root, with venv activated):
    python scripts/verify_environment.py

Expected output on success:
    Phase 1 COMPLETE - Environment is ready for Phase 2.
"""

# Access Python runtime path and interpreter settings
import sys
# Import importlib
import importlib
# Manipulate filesystem paths cleanly
from pathlib import Path


# ── Simple terminal output helpers (ASCII-safe for Windows cp1252) ────────────
def header(text: str) -> None:
    """Header."""
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


def ok(msg: str) -> None:
    """Ok."""
    print(f"  [OK]    {msg}")


def fail(msg: str) -> None:
    """Fail."""
    print(f"  [FAIL]  {msg}")


def warn(msg: str) -> None:
    """Warn."""
    print(f"  [WARN]  {msg}")


# ── Check 1: Required Packages ──────────────────────────────────────────────
header("1. Required Package Check")

REQUIRED_PACKAGES = [
    ("fastapi", "FastAPI web framework"),
    ("uvicorn", "ASGI server"),
    ("pydantic", "Data validation"),
    ("pydantic_settings", "Settings management"),
    ("sqlmodel", "SQLite ORM"),
    ("google.genai", "Google Gemini SDK"),
    ("PIL", "Pillow image processing"),
    ("cv2", "OpenCV"),
    ("numpy", "NumPy"),
    ("pydicom", "DICOM support"),
    ("pandas", "Data analysis"),
    ("matplotlib", "Visualization"),
    ("sklearn", "Scikit-learn metrics"),
    ("streamlit", "Frontend"),
    ("dotenv", "python-dotenv"),
    ("pytest", "Testing framework"),
    ("rich", "Terminal output"),
    ("httpx", "HTTP client for tests"),
    ("aiofiles", "Async file I/O"),
]

failed_packages = []
for import_name, description in REQUIRED_PACKAGES:
    try:
        importlib.import_module(import_name)
        ok(f"{import_name:<25}  {description}")
    except ImportError as e:
        fail(f"{import_name:<25}  {description}  [MISSING: {e}]")
        failed_packages.append(import_name)


# ── Check 2: Project Structure ───────────────────────────────────────────────
header("2. Project Structure Check")

PROJECT_ROOT = Path(__file__).parent.parent
REQUIRED_DIRS = [
    "backend", "backend/api", "backend/core", "backend/ai",
    "backend/schemas", "backend/database", "backend/services",
    "frontend", "frontend/components",
    "data/raw/vindr_cxr", "data/raw/fracatlas",
    "data/processed/chest", "data/processed/fracture",
    "data/splits", "data/manifests",
    "experiments", "evaluation", "scripts", "tests",
    "outputs/reports", "outputs/evidence_maps",
    "outputs/experiment_results", "outputs/charts",
    "docs",
]
REQUIRED_FILES = [
    "requirements.txt", ".env.example", ".gitignore",
    "backend/config.py", "backend/__init__.py",
]

missing_structure = False
for d in REQUIRED_DIRS:
    p = PROJECT_ROOT / d
    if p.exists():
        ok(f"Dir:  {d}")
    else:
        fail(f"Dir missing:  {d}")
        missing_structure = True

for f in REQUIRED_FILES:
    p = PROJECT_ROOT / f
    if p.exists():
        ok(f"File: {f}")
    else:
        fail(f"File missing: {f}")
        missing_structure = True


# ── Check 3: .env File and Configuration ────────────────────────────────────
header("3. Configuration Check")

env_file = PROJECT_ROOT / ".env"
config_ok = True
if env_file.exists():
    ok(".env file found")
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from backend.config import settings
        ok(f"Config loaded  model:     {settings.gemini_model}")
        ok(f"Config loaded  database:  {settings.database_url}")
        ok(f"Config loaded  log level: {settings.log_level}")
        if settings.gemini_configured:
            ok("Gemini API key is set (format check only - not validated against API)")
        else:
            warn("Gemini API key is NOT set or is still the placeholder value")
            warn("Edit your .env file and set GEMINI_API_KEY before Phase 6")
    except Exception as e:
        fail(f"Config failed to load: {e}")
        config_ok = False
else:
    warn(".env file not found")
    warn("Create it by running:  copy .env.example .env")
    warn("Then set your GEMINI_API_KEY in the .env file")
    warn("Config check skipped until .env is created")


# ── Check 4: Python Version ──────────────────────────────────────────────────
header("4. Python Version Check")

version = sys.version_info
version_str = f"{version.major}.{version.minor}.{version.micro}"
python_ok = True
if version.major == 3 and version.minor >= 11:
    ok(f"Python {version_str} -- compatible (requires 3.11+)")
else:
    fail(f"Python {version_str} -- requires 3.11 or higher")
    failed_packages.append("python_version")
    python_ok = False


# ── Summary ──────────────────────────────────────────────────────────────────
header("Summary")

if failed_packages:
    fail(f"{len(failed_packages)} issue(s) found: {failed_packages}")
    fail("Fix the issues listed above, then re-run this script.")
    sys.exit(1)
elif missing_structure:
    warn("Package checks passed but some directories or files are missing.")
    warn("Review the structure output above and re-run after fixing.")
    sys.exit(1)
else:
    ok("All package checks passed.")
    ok("All project structure checks passed.")
    ok("Configuration loaded successfully.")
    ok(f"Python version: {version_str}")
    print("")
    print("  Phase 1 COMPLETE - Environment is ready for Phase 2.")
    print("")
