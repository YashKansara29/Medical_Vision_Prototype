"""
backend/api/upload.py
=====================
Phase 5 — X-Ray Image Upload Endpoint.

Purpose:
    Provides `POST /upload` for secure ingestion of clinical X-ray imagery.
    Validates file format, enforces size bounds, prevents path traversal,
    extracts technical metadata, and registers the image in the database.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Provide static type hint annotations
from typing import Annotated

# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
# Define SQLite ORM models and database queries
from sqlmodel import Session

# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import Pydantic request and response schemas
from backend.schemas.case_schema import ImageResponse
# Import backend storage and workflow orchestration services
from backend.services.storage_service import StorageError, storage_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Upload"])


@router.post(
    "/upload",
    response_model=ImageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload an X-Ray image",
    description="Securely uploads and validates an X-ray image (PNG, JPEG, DICOM), registers it in the database, and extracts technical metadata.",
)
async def upload_image(
    case_id: Annotated[str, Form(description="UUID of the existing case to attach this image to")],
    file: Annotated[UploadFile, File(description="X-ray image binary file (PNG, JPEG, DICOM, TIFF, BMP)")],
    session: Session = Depends(get_session),
) -> ImageResponse:
    """
    1. Verifies the target case exists in the database.
    2. Saves and validates the image via StorageService.
    3. Persists the image record in the database.
    """
    case = crud.get_case(session, case_id)
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID '{case_id}' does not exist. Create the case first using POST /cases.",
        )

    try:
        file_info = await storage_service.save_upload(file, case_id=case_id)
    except StorageError as e:
        logger.warning(f"Upload rejected for case '{case_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error(f"Unexpected error during upload for case '{case_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process image upload: {e}",
        ) from e

    # Persist image in database
    db_image = crud.create_image(
        session=session,
        case_id=case_id,
        file_path=file_info.file_path,
        width=file_info.width,
        height=file_info.height,
        image_format=file_info.image_format,
        metadata=file_info.metadata,
    )

    return ImageResponse(
        image_id=db_image.image_id,
        case_id=db_image.case_id,
        file_path=db_image.file_path,
        image_format=db_image.image_format,
        width=db_image.width,
        height=db_image.height,
        metadata=db_image.metadata_dict,
    )
