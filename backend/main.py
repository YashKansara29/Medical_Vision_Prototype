"""
backend/main.py
===============
Phase 5 — Primary FastAPI Application Entrypoint.

Purpose:
    Initializes the FastAPI application, registers lifecycle hooks
    (directory verification and database initialization), attaches CORS
    middleware, configures error handlers, and mounts all research API routes.

Execution:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Provide context manager utilities
from contextlib import asynccontextmanager
# Provide static type hint annotations
from typing import AsyncGenerator

# Run the ASGI web server for FastAPI
import uvicorn
# Build REST API routes, responses, and dependencies
from fastapi import FastAPI, HTTPException, Request, status
# Build REST API routes, responses, and dependencies
from fastapi.exceptions import RequestValidationError
# Build REST API routes, responses, and dependencies
from fastapi.middleware.cors import CORSMiddleware
# Build REST API routes, responses, and dependencies
from fastapi.responses import JSONResponse

# Import FastAPI endpoint routers
from backend.api.routes import api_router
# Import centralized application settings
from backend.config import settings
# Import database models, CRUD helpers, and session setup
from backend.database.connection import init_db

# Configure root logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.main")


# ── Application Lifecycle ─────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application startup and shutdown orchestration.
    1. Ensures required output storage directories exist.
    2. Initializes database schema (creating missing tables non-destructively).
    """
    logger.info("Initializing Medical Vision & Diagnostics Backend...")
    # Ensure all output directories exist
    settings.ensure_output_dirs()
    # Also ensure upload storage directory exists
    (settings.image_storage_path / "uploads").mkdir(parents=True, exist_ok=True)

    # Initialize database
    init_db()
    logger.info("Database initialized successfully.")
    logger.info(f"App Environment: {settings.app_env}")
    logger.info(f"Gemini API configured: {settings.gemini_configured}")
    logger.info(f"Swagger docs available at: http://{settings.api_host}:{settings.api_port}/docs")

    yield

    logger.info("Shutting down Medical Vision & Diagnostics Backend...")


# ── FastAPI App Instance ──────────────────────────────────────────────────────

app = FastAPI(
    title="Medical Vision & Diagnostics API",
    description=(
        "A Structured Evidence-Based Framework for Reliable X-Ray Report Generation.\n\n"
        "Investigating whether a structured workflow combining visual evidence, "
        "anatomical localization, clinical context, and verification reduces errors "
        "in AI-generated X-ray reports across Chest and Fracture domains."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


# ── Middleware ────────────────────────────────────────────────────────────────

# Enable CORS for Streamlit frontend and local dev tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Error Handlers ────────────────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Standardizes Pydantic input validation error responses."""
    logger.warning(f"Validation error on {request.method} {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": exc.errors(),
            "status_code": 422,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Standardizes HTTP exceptions."""
    logger.info(f"HTTPException on {request.method} {request.url.path} [{exc.status_code}]: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "HTTP Error",
            "detail": exc.detail,
            "status_code": exc.status_code,
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catches unhandled exceptions and returns clean 500 error."""
    logger.error(f"Unhandled exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "status_code": 500,
        },
    )


# ── Mount Primary API Router ──────────────────────────────────────────────────

app.include_router(api_router)


# ── CLI Runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development,
    )
