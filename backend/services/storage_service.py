"""
backend/services/storage_service.py
===================================
Phase 5 — Safe File Storage Service.

Purpose:
    Handles secure saving, path sanitization, size limits, format validation,
    and technical metadata extraction for uploaded X-ray imagery.

Security Protections:
    1. Path Traversal Prevention:
       Resolves real paths and strictly enforces that every target file lies
       within the designated upload directory.
    2. Format & Header Verification:
       Validates image headers with Pillow or pydicom. Renaming a malicious
       executable to '.png' will fail validation immediately.
    3. Safe Unique Filenames:
       Prepends UUID4 to all saved files, stripping directory separators and
       dangerous characters.
    4. Size Bounds:
       Rejects files exceeding the configured maximum size limit (default: 50MB).
    5. Dataset Segregation:
       Research case uploads are stored under `outputs/images/uploads/`,
       completely separate from raw datasets (`data/raw/`) and preprocessed
       benchmark caches (`data/processed/`).
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Perform regular expression pattern matching
import re
# Generate unique case and record identifiers
import uuid
# Import symbols from dataclasses
from dataclasses import dataclass
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any

# Build REST API routes, responses, and dependencies
from fastapi import UploadFile

# Import centralized application settings
from backend.config import settings
# Import core analysis, localization, and verification logic
from backend.core.image_processor import ImageProcessor

logger = logging.getLogger(__name__)

# Maximum file size (50 MB)
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

# Allowed file extensions
ALLOWED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".dcm",
    ".dicom",
    ".tif",
    ".tiff",
    ".bmp",
}


class StorageError(Exception):
    """Raised when file storage, sanitization, or validation fails."""
    pass


@dataclass
class UploadedFileInfo:
    """Metadata describing a safely stored uploaded image."""
    file_path: str           # Relative path from project root
    absolute_path: Path
    filename: str
    original_filename: str
    file_size_bytes: int
    width: int
    height: int
    image_format: str
    metadata: dict[str, Any]


class StorageService:
    """
    Manages safe file storage for uploaded clinical research images.
    """

    def __init__(self, upload_dir: Path | None = None):
        # Default upload directory: outputs/images/uploads
        """Initialize the instance."""
        self.upload_dir = Path(upload_dir or (settings.image_storage_path / "uploads")).resolve()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processor = ImageProcessor()

    def sanitize_filename(self, filename: str) -> str:
        """
        Strips path traversal elements, spaces, and non-alphanumeric characters.
        """
        # Take basename only
        basename = Path(filename).name
        # Keep alphanumeric, dots, underscores, dashes
        sanitized = re.sub(r"[^a-zA-Z0-9._-]", "_", basename)
        return sanitized or "unnamed_xray"

    def validate_extension(self, filename: str) -> str:
        """
        Verifies the filename has an allowed extension.
        Returns the lowercase suffix.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise StorageError(
                f"Unsupported file format '{suffix}'. "
                f"Allowed formats: {sorted(ALLOWED_EXTENSIONS)}"
            )
        return suffix

    async def save_upload(
        self,
        upload_file: UploadFile,
        case_id: str,
    ) -> UploadedFileInfo:
        """
        Streams, validates, and stores an uploaded file.
        1. Checks filename and extension.
        2. Enforces size bounds.
        3. Generates safe unique filename: {case_id}_{uuid}_{safe_name}.
        4. Writes to disk.
        5. Validates image integrity and extracts dimensions + metadata.
        """
        orig_name = upload_file.filename or "upload.png"
        suffix = self.validate_extension(orig_name)
        safe_name = self.sanitize_filename(orig_name)

        # Generate unique storage name
        unique_prefix = f"{case_id[:8]}_{uuid.uuid4().hex[:8]}"
        destination_filename = f"{unique_prefix}_{safe_name}"
        destination_path = (self.upload_dir / destination_filename).resolve()

        # Path traversal prevention check
        if not str(destination_path).startswith(str(self.upload_dir)):
            raise StorageError(f"Path traversal detected: {destination_filename}")

        # Stream file to disk and monitor size
        total_bytes = 0
        try:
            with open(destination_path, "wb") as buffer:
                while chunk := await upload_file.read(1024 * 1024):  # 1MB chunks
                    total_bytes += len(chunk)
                    if total_bytes > MAX_FILE_SIZE_BYTES:
                        raise StorageError(
                            f"File size exceeds maximum limit of {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB"
                        )
                    buffer.write(chunk)
        except Exception as e:
            if destination_path.exists():
                destination_path.unlink()
            raise StorageError(f"Failed to write uploaded file: {e}") from e

        if total_bytes == 0:
            if destination_path.exists():
                destination_path.unlink()
            raise StorageError("Uploaded file is empty (0 bytes).")

        # Inspect and validate image structure
        try:
            if self.processor.is_dicom(destination_path):
                pixels, dcm_meta = self.processor.load_dicom(destination_path)
                width = int(dcm_meta.get("columns", pixels.shape[1]))
                height = int(dcm_meta.get("rows", pixels.shape[0]))
                image_format = "DICOM"
                metadata = dcm_meta
            else:
                raw_gray = self.processor.load_standard_image(destination_path)
                height, width = raw_gray.shape[:2]
                image_format = suffix.lstrip(".").upper()
                metadata = {"channels": 1, "bit_depth": 8}
        except Exception as e:
            # Delete invalid/corrupted file
            if destination_path.exists():
                destination_path.unlink()
            raise StorageError(f"Uploaded file failed image verification: {e}") from e

        # Compute project-relative path
        try:
            rel_path = str(destination_path.relative_to(Path.cwd()))
        except ValueError:
            rel_path = str(destination_path)

        return UploadedFileInfo(
            file_path=rel_path,
            absolute_path=destination_path,
            filename=destination_filename,
            original_filename=orig_name,
            file_size_bytes=total_bytes,
            width=width,
            height=height,
            image_format=image_format,
            metadata=metadata,
        )


# Global storage service singleton
storage_service = StorageService()
