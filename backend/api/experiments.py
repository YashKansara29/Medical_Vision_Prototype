"""
backend/api/experiments.py
==========================
Phase 5 — Research Experiment Endpoints.

Purpose:
    Exposes `POST /experiments/run` and `GET /experiments/{id}`.
    Registers experimental ablation configurations and retrieves quantitative
    evaluation results.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session

from backend.database import crud
from backend.database.connection import get_session
from backend.schemas.report_schema import (
    ExperimentResponse,
    ExperimentResultResponse,
    ExperimentRunRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.post(
    "/run",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register and initiate an experiment run",
    description="Registers an ablation condition and its experimental hyperparameter configuration.",
)
async def run_experiment(
    request: ExperimentRunRequest,
    session: Session = Depends(get_session),
) -> ExperimentResponse:
    """
    Registers a new research experiment record in the database.
    """
    exp = crud.create_experiment(
        session=session,
        condition=request.condition,
        configuration=request.configuration,
    )
    logger.info(f"Registered experiment {exp.experiment_id} for condition {exp.condition}")

    try:
        cfg_dict = json.loads(exp.configuration)
    except Exception:
        cfg_dict = {}

    return ExperimentResponse(
        experiment_id=exp.experiment_id,
        condition=exp.condition,
        configuration=cfg_dict,
        execution_time=exp.execution_time,
        results_count=0,
        results=[],
    )


@router.get(
    "/{experiment_id}",
    response_model=ExperimentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve experiment configuration and metric results",
    description="Fetches an experiment record and all associated quantitative evaluation metrics.",
)
async def get_experiment_details(
    experiment_id: str,
    session: Session = Depends(get_session),
) -> ExperimentResponse:
    """
    Retrieves experiment details and its child metric results.
    """
    exp = crud.get_experiment(session, experiment_id)
    if not exp:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment with ID '{experiment_id}' not found.",
        )

    results = crud.list_results_by_experiment(session, experiment_id)
    result_responses = [
        ExperimentResultResponse(
            result_id=r.result_id,
            experiment_id=r.experiment_id,
            case_id=r.case_id,
            metric_name=r.metric_name,
            metric_value=r.metric_value,
        )
        for r in results
    ]

    try:
        cfg_dict = json.loads(exp.configuration)
    except Exception:
        cfg_dict = {}

    return ExperimentResponse(
        experiment_id=exp.experiment_id,
        condition=exp.condition,
        configuration=cfg_dict,
        execution_time=exp.execution_time,
        results_count=len(result_responses),
        results=result_responses,
    )
