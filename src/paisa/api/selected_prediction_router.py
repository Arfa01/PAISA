"""Read-only v1 route serving the validation-selected model's prediction + explanation.

Task 8 replaces the Prediction tab's reliance on the legacy v0 Random Forest
with the validation-selected model from the verified unified comparison pack,
together with that date's verified local SHAP / Expected Gradients explanation.

No model ID or run ID is hard-coded.  Failures return explicit HTTP 404/409
errors and never silently fall back to the legacy v0 model.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from paisa.api import explanations_router
from paisa.api.artifact_repository import (
    ArtifactIntegrityError,
    ArtifactRepository,
    InvalidDateRangeError,
    InvalidIdentifierError,
    RunNotCompletedError,
    RunNotFoundError,
    StockNotFoundError,
    get_artifact_repository,
)

router = APIRouter(prefix="/api/v1", tags=["selected-prediction-v1"])

_PROBABILITY_MATCH_TOLERANCE = 1e-4


def _attach_local_explanation(
    *,
    comparison_id: str,
    variant_id: str,
    target_date: str,
    expected_probability_up: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Find and verify the local SHAP / Expected Gradients explanation for this prediction."""

    # Discover all explanation runs dynamically (never hard-code run IDs)
    candidate_ids = list(reversed(explanations_router._run_ids(kind="tree")))
    for run_id in candidate_ids:
        try:
            detail = explanations_router.get_explanations(run_id)
        except HTTPException:
            continue
        sources = detail.get("sources") or {}
        if sources.get("unified_comparison") != comparison_id:
            continue
        model_ids = {m.get("model_id") for m in detail.get("models", [])}
        if variant_id not in model_ids:
            continue
        if target_date not in (detail.get("target_dates") or []):
            return None, f"No verified local explanation exists for {variant_id} on {target_date}."
        try:
            local = explanations_router.get_local_explanation(run_id, variant_id, target_date)
        except HTTPException as exc:
            return None, f"Local explanation unavailable: {exc.detail}"

        expl_prob = float(local["probability_up"])
        if abs(expl_prob - expected_probability_up) > _PROBABILITY_MATCH_TOLERANCE:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Local explanation probability ({expl_prob:.6f}) disagrees with "
                    f"selected model prediction ({expected_probability_up:.6f}) for "
                    f"{variant_id} on {target_date}."
                ),
            )
        contributions = list(local.get("contributions", []))
        contributions_sorted = sorted(
            contributions,
            key=lambda item: abs(float(item.get("shap_value", 0.0))),
            reverse=True,
        )
        return {
            "explanation_run_id": run_id,
            "source_pack_run_id": local.get("source_pack_run_id") or run_id,
            "explainer_method": local.get("explainer_method") or detail.get("explainer_method") or "SHAP",
            "expected_value": float(local["expected_value"]),
            "probability_up": expl_prob,
            "additivity_error": float(local.get("additivity_error", 0.0)),
            "top_contributions": contributions_sorted[:8],
            "contributions": contributions_sorted,
            "interpretation_policy": detail.get("interpretation_policy"),
        }, None

    # Also check standalone LSTM packs if no merged tree pack matched
    for run_id in reversed(explanations_router._run_ids(kind="lstm")):
        try:
            detail = explanations_router.get_explanations(run_id)
        except HTTPException:
            continue
        sources = detail.get("sources") or {}
        if sources.get("unified_comparison") != comparison_id:
            continue
        model_ids = {m.get("model_id") for m in detail.get("models", [])}
        if variant_id not in model_ids:
            continue
        if target_date not in (detail.get("target_dates") or []):
            return None, f"No verified local explanation exists for {variant_id} on {target_date}."
        try:
            local = explanations_router.get_local_explanation(run_id, variant_id, target_date)
        except HTTPException as exc:
            return None, f"Local explanation unavailable: {exc.detail}"

        expl_prob = float(local["probability_up"])
        if abs(expl_prob - expected_probability_up) > _PROBABILITY_MATCH_TOLERANCE:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Local explanation probability ({expl_prob:.6f}) disagrees with "
                    f"selected model prediction ({expected_probability_up:.6f})."
                ),
            )
        contributions_sorted = sorted(
            list(local.get("contributions", [])),
            key=lambda item: abs(float(item.get("shap_value", 0.0))),
            reverse=True,
        )
        return {
            "explanation_run_id": run_id,
            "source_pack_run_id": local.get("source_pack_run_id") or run_id,
            "explainer_method": local.get("explainer_method") or "Expected Gradients (LSTM)",
            "expected_value": float(local["expected_value"]),
            "probability_up": expl_prob,
            "additivity_error": float(local.get("additivity_error", 0.0)),
            "top_contributions": contributions_sorted[:8],
            "contributions": contributions_sorted,
            "interpretation_policy": detail.get("interpretation_policy"),
        }, None

    return (
        None,
        f"No verified SHAP / Expected Gradients pack matches comparison '{comparison_id}'.",
    )


@router.get("/predictions/selected/{ticker}")
def get_selected_model_prediction(
    ticker: str,
    target_date: str | None = Query(default=None, description="Optional YYYY-MM-DD target date"),
    repository: ArtifactRepository = Depends(get_artifact_repository),
) -> dict[str, Any]:
    """Return the validation-selected model's verified prediction and local explanation."""

    try:
        payload = repository.load_selected_model_prediction(
            ticker, target_date=target_date
        )
    except (InvalidIdentifierError, InvalidDateRangeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RunNotFoundError, StockNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ArtifactIntegrityError, RunNotCompletedError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    local_explanation, unavailable_reason = _attach_local_explanation(
        comparison_id=payload["comparison_id"],
        variant_id=payload["selected_model"]["variant_id"],
        target_date=payload["target_date"],
        expected_probability_up=payload["prediction"]["class_probabilities"]["up"],
    )
    payload["local_explanation"] = local_explanation
    payload["explanation_unavailable_reason"] = unavailable_reason
    return payload
