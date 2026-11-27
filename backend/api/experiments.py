"""
backend/api/experiments.py
==========================
Phase 5 & Phase 11 — Research Experiment & Ablation Comparison Endpoints.

Purpose:
    Exposes:
      - POST /experiments/run                 : Register ablation configuration
      - GET  /experiments                     : List registered experiments
      - GET  /experiments/comparison/metrics  : Aggregate metrics across Conditions A, B, C, D
      - GET  /experiments/{id}                : Retrieve specific experiment and quantitative metrics
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Serialize and parse JSON payloads
import json
# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, Dict, List, Optional

# Build REST API routes, responses, and dependencies
from fastapi import APIRouter, Depends, HTTPException, Query, status
# Define SQLite ORM models and database queries
from sqlmodel import Session, select

# Import database models, CRUD helpers, and session setup
from backend.database import crud
# Import database models, CRUD helpers, and session setup
from backend.database.connection import get_session
# Import database models, CRUD helpers, and session setup
from backend.database.models import Analysis, Experiment
# Import Pydantic request and response schemas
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
    "",
    response_model=List[ExperimentResponse],
    status_code=status.HTTP_200_OK,
    summary="List all registered experiment runs",
    description="Lists registered ablation experiments with optional filtering by condition.",
)
async def list_all_experiments(
    condition: Optional[str] = Query(default=None, description="Filter by condition"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> List[ExperimentResponse]:
    """
    Lists experiments registered in the database.
    """
    experiments = crud.list_experiments(session, condition=condition, limit=limit, offset=offset)
    out: List[ExperimentResponse] = []
    for exp in experiments:
        results = crud.list_results_by_experiment(session, exp.experiment_id)
        try:
            cfg_dict = json.loads(exp.configuration)
        except Exception:
            cfg_dict = {}

        out.append(
            ExperimentResponse(
                experiment_id=exp.experiment_id,
                condition=exp.condition,
                configuration=cfg_dict,
                execution_time=exp.execution_time,
                results_count=len(results),
                results=[
                    ExperimentResultResponse(
                        result_id=r.result_id,
                        experiment_id=r.experiment_id,
                        case_id=r.case_id,
                        metric_name=r.metric_name,
                        metric_value=r.metric_value,
                    )
                    for r in results
                ],
            )
        )
    return out


@router.get(
    "/comparison/metrics",
    status_code=status.HTTP_200_OK,
    summary="Ablation comparison metrics across Conditions A, B, C, D",
    description=(
        "Aggregates quantitative consistency scores, supported findings, unsupported claims, "
        "and runtime metrics across experimental conditions: "
        "A (Direct Baseline), B (Context), C (Structured Observation), D (Proposed 5-Stage)."
    ),
)
async def get_comparison_metrics(
    session: Session = Depends(get_session),
) -> Dict[str, Any]:
    """
    Aggregates saved research results across the 4 ablation conditions.
    Reads actual analysis, verification, and experiment data from the database.
    """
    conditions_meta = {
        "Condition_A_Baseline": {"name": "Condition A: Direct", "desc": "Baseline multimodal inference without clinical context or structured stages."},
        "Condition_B_ContextAware": {"name": "Condition B: Context", "desc": "Multimodal inference conditioned on patient clinical history."},
        "Condition_C_StructuredObservation": {"name": "Condition C: Structured", "desc": "Explicit stage 1 observation extraction prior to report generation."},
        "Condition_D_ProposedWorkflow": {"name": "Condition D: Proposed", "desc": "Complete 5-stage pipeline with localization and spatial verification."},
    }

    analyses = session.exec(select(Analysis)).all()

    condition_data: Dict[str, Dict[str, Any]] = {
        cond: {
            "condition_key": cond,
            "display_name": meta["name"],
            "description": meta["desc"],
            "run_count": 0,
            "scores": [],
            "mean_consistency_score": 0.0,
            "total_verifications": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "inconclusive_claims": 0,
            "avg_execution_seconds": 0.0,
            "cases_evaluated": [],
        }
        for cond, meta in conditions_meta.items()
    }

    condition_mapping = {
        "Condition_C_Verified": "Condition_C_StructuredObservation",
        "baseline": "Condition_A_Baseline",
        "context": "Condition_B_ContextAware",
    }

    for analysis in analyses:
        cond_key = analysis.experiment_condition
        cond_key = condition_mapping.get(cond_key, cond_key)

        if cond_key not in condition_data:
            condition_data[cond_key] = {
                "condition_key": cond_key,
                "display_name": cond_key,
                "description": "Custom ablation run",
                "run_count": 0,
                "scores": [],
                "mean_consistency_score": 0.0,
                "total_verifications": 0,
                "supported_claims": 0,
                "unsupported_claims": 0,
                "inconclusive_claims": 0,
                "avg_execution_seconds": 0.0,
                "cases_evaluated": [],
            }

        target = condition_data[cond_key]
        target["run_count"] += 1
        if analysis.case_id not in target["cases_evaluated"]:
            target["cases_evaluated"].append(analysis.case_id)

        verifs = crud.list_verifications_by_analysis(session, analysis.analysis_id)
        target["total_verifications"] += len(verifs)
        for v in verifs:
            ev_val = v.evidence_status.value.lower()
            if "supported" in ev_val and "unsupported" not in ev_val and "partially" not in ev_val:
                target["supported_claims"] += 1
            elif "unsupported" in ev_val:
                target["unsupported_claims"] += 1
            else:
                target["inconclusive_claims"] += 1

        try:
            if analysis.raw_response:
                raw_json = json.loads(analysis.raw_response)
                s4 = raw_json.get("stage4_verifications", {})
                score = s4.get("overall_consistency_score")
                if score is not None:
                    target["scores"].append(float(score))
                exec_time = raw_json.get("execution_time_seconds")
                if exec_time is not None:
                    target["avg_execution_seconds"] = (
                        (target["avg_execution_seconds"] * (target["run_count"] - 1) + float(exec_time))
                        / target["run_count"]
                    )
        except Exception:
            pass

    for cond_key, stats in condition_data.items():
        if stats["scores"]:
            stats["mean_consistency_score"] = round(sum(stats["scores"]) / len(stats["scores"]), 3)

    return {
        "conditions": list(condition_data.values()),
        "total_analyzed_runs": len(analyses),
        "disclaimer": "Research prototype — metrics computed from experimental pipeline evaluation results.",
    }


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
