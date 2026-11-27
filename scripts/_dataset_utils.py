"""
scripts/_dataset_utils.py
==========================
Shared utilities used by inspect_datasets.py and validate_images.py.

These helpers are intentionally low-level and side-effect free:
  - They never print anything directly.
  - They return structured results that callers can format and save.
  - They fail gracefully: missing files return clear error messages,
    not exceptions that crash the whole inspection run.

Research integrity note:
  - All counts and statistics come from actual files on disk.
  - No numbers are fabricated or estimated.
  - If a file is unreadable, it is counted as "corrupted", not skipped silently.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Import csv
import csv
# Compute cryptographic hashes for file integrity
import hashlib
# Serialize and parse JSON payloads
import json
# Interact with operating system paths and environment
import os
# Import struct
import struct
# Import zlib
import zlib
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any

# ── Optional heavy imports — gracefully degrade if missing ───────────────────
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from PIL import Image, UnidentifiedImageError
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False

try:
    import pydicom
    from pydicom.errors import InvalidDicomError
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False


# ── Constants ────────────────────────────────────────────────────────────────
# Image extensions the system understands
IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
DICOM_EXTENSIONS: set[str] = {".dcm", ".dicom"}
ALL_IMAGE_EXTENSIONS: set[str] = IMAGE_EXTENSIONS | DICOM_EXTENSIONS


# ── Path Helpers ─────────────────────────────────────────────────────────────

def dataset_present(root: Path, min_image_count: int = 1) -> bool:
    """
    Returns True only if the dataset directory exists and contains
    at least `min_image_count` image files (not just .gitkeep).

    Args:
        root: Dataset root directory.
        min_image_count: Minimum number of image files expected.

    Returns:
        True if dataset appears to be downloaded.
    """
    if not root.exists():
        return False
    images = collect_image_paths(root)
    return len(images) >= min_image_count


def collect_image_paths(root: Path) -> list[Path]:
    """
    Recursively collect all image file paths under `root`.
    Excludes hidden files and .gitkeep placeholders.

    Args:
        root: Directory to search.

    Returns:
        Sorted list of Path objects for each image found.
    """
    paths: list[Path] = []
    if not root.exists():
        return paths
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in ALL_IMAGE_EXTENSIONS:
            if not p.name.startswith("."):
                paths.append(p)
    return paths


def collect_csv_paths(root: Path) -> list[Path]:
    """Collect all CSV files under root."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.csv") if p.is_file())


def collect_json_paths(root: Path) -> list[Path]:
    """Collect all JSON files under root."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.json") if p.is_file())


# ── Image Inspection ─────────────────────────────────────────────────────────

def inspect_image(path: Path) -> dict[str, Any]:
    """
    Inspect a single image file and return a metadata dictionary.

    Returns a dict with these guaranteed keys:
      path, filename, extension, size_bytes, status,
      width, height, mode, is_dicom, error

    status is one of: "ok", "corrupted", "unreadable", "missing"

    Args:
        path: Path to the image file.

    Returns:
        Dictionary of image metadata.
    """
    result: dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": 0,
        "status": "ok",
        "width": None,
        "height": None,
        "mode": None,
        "is_dicom": path.suffix.lower() in DICOM_EXTENSIONS,
        "error": None,
    }

    if not path.exists():
        result["status"] = "missing"
        result["error"] = "File does not exist"
        return result

    try:
        result["size_bytes"] = path.stat().st_size
    except OSError as e:
        result["status"] = "unreadable"
        result["error"] = str(e)
        return result

    # DICOM files
    if result["is_dicom"]:
        if not HAS_PYDICOM:
            result["status"] = "unreadable"
            result["error"] = "pydicom not installed"
            return result
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            if hasattr(ds, "Rows") and hasattr(ds, "Columns"):
                result["height"] = int(ds.Rows)
                result["width"] = int(ds.Columns)
            result["mode"] = f"DICOM BitsStored={getattr(ds, 'BitsStored', '?')}"
        except (InvalidDicomError, Exception) as e:
            result["status"] = "corrupted"
            result["error"] = f"DICOM read error: {e}"
        return result

    # Standard images via Pillow
    if not HAS_PILLOW:
        result["status"] = "unreadable"
        result["error"] = "Pillow not installed"
        return result

    try:
        with Image.open(path) as img:
            img.verify()  # Checks integrity without loading pixel data
        # Re-open after verify (verify closes the file)
        with Image.open(path) as img:
            result["width"] = img.width
            result["height"] = img.height
            result["mode"] = img.mode
    except UnidentifiedImageError as e:
        result["status"] = "corrupted"
        result["error"] = f"Not a valid image: {e}"
    except Exception as e:
        result["status"] = "corrupted"
        result["error"] = f"Image read error: {e}"

    return result


def file_hash(path: Path, algorithm: str = "md5", chunk_size: int = 65536) -> str | None:
    """
    Compute a hash of file contents for duplicate detection.

    Uses chunked reading so large files (DICOM, large PNG) don't
    exhaust memory.

    Args:
        path: File to hash.
        algorithm: Hash algorithm ("md5" or "sha256").
        chunk_size: Read chunk size in bytes.

    Returns:
        Hex digest string, or None if the file cannot be read.
    """
    h = hashlib.new(algorithm)
    try:
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


# ── CSV / Annotation Helpers ─────────────────────────────────────────────────

def read_csv_summary(csv_path: Path, max_rows: int = 5) -> dict[str, Any]:
    """
    Read a CSV file and return a summary without loading everything into memory.

    Args:
        csv_path: Path to CSV file.
        max_rows: How many sample rows to include in the summary.

    Returns:
        Dict with keys: columns, row_count, sample_rows, error.
    """
    result: dict[str, Any] = {
        "path": str(csv_path),
        "filename": csv_path.name,
        "columns": [],
        "row_count": 0,
        "sample_rows": [],
        "error": None,
    }
    try:
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            result["columns"] = list(reader.fieldnames or [])
            rows = []
            for i, row in enumerate(reader):
                result["row_count"] += 1
                if i < max_rows:
                    rows.append(dict(row))
            result["sample_rows"] = rows
    except Exception as e:
        result["error"] = str(e)
    return result


def read_json_summary(json_path: Path) -> dict[str, Any]:
    """
    Read a JSON file and return a structural summary.

    Args:
        json_path: Path to JSON file.

    Returns:
        Dict with keys: top_level_keys, type, size_bytes, error.
    """
    result: dict[str, Any] = {
        "path": str(json_path),
        "filename": json_path.name,
        "top_level_keys": [],
        "type": None,
        "size_bytes": 0,
        "error": None,
    }
    try:
        result["size_bytes"] = json_path.stat().st_size
        with open(json_path, encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        result["type"] = type(data).__name__
        if isinstance(data, dict):
            result["top_level_keys"] = list(data.keys())[:20]
        elif isinstance(data, list):
            result["top_level_keys"] = [f"list of {len(data)} items"]
            if data and isinstance(data[0], dict):
                result["top_level_keys"].append(
                    f"item keys: {list(data[0].keys())[:10]}"
                )
    except Exception as e:
        result["error"] = str(e)
    return result


# ── Filesystem Helpers ────────────────────────────────────────────────────────

def directory_tree(root: Path, max_depth: int = 4, _depth: int = 0) -> list[str]:
    """
    Return a visual directory tree as a list of strings, up to max_depth.

    Args:
        root: Root directory.
        max_depth: How many levels deep to recurse.

    Returns:
        List of lines (one per file/directory).
    """
    lines: list[str] = []
    if _depth > max_depth or not root.exists():
        return lines

    indent = "    " * _depth
    try:
        entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name))
    except PermissionError:
        return [f"{indent}  [PERMISSION DENIED]"]

    for entry in entries:
        if entry.name.startswith(".") and entry.name != ".gitkeep":
            continue
        if entry.is_dir():
            lines.append(f"{indent}[DIR]  {entry.name}/")
            lines.extend(directory_tree(entry, max_depth, _depth + 1))
        else:
            size = entry.stat().st_size if entry.exists() else 0
            lines.append(f"{indent}[FILE] {entry.name}  ({size} bytes)")

    return lines


def format_bytes(n: int) -> str:
    """Human-readable byte size."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def extension_counts(paths: list[Path]) -> dict[str, int]:
    """Count files grouped by extension."""
    counts: dict[str, int] = {}
    for p in paths:
        ext = p.suffix.lower()
        counts[ext] = counts.get(ext, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))
