"""Read-only v1 route serving the validation-selected model's forecast + past evaluations.

Default request (no ``target_date``):
    Serves a SHA-256-verified next-session forecast pack generated offline from
    the validation-selected model's saved weights, train-only scaler, and exact
    feature/sequence window, together with that forecast's local explanation
    (Expected Gradients for LSTM winners; Tree SHAP / interventional for Trees).

Past-session request (``?target_date=YYYY-MM-DD``):
    Serves the verified evaluated past session from the unified comparison pack,
    including the actual outcome and that date's verified local explanation.

No model ID or run ID is hard-coded.  Failures return explicit HTTP 404/409
errors and never silently fall back to the legacy v0 model or substitute a
past evaluation row as a next-session forecast.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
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
from paisa.experiments.selected_forecast import (
    FORECAST_ID_PATTERN,
    compute_staleness,
    verify_forecast_pack,
)

router = APIRouter(prefix="/api/v1", tags=["selected-prediction-v1"])


@router.get("/prediction-history")
def get_prediction_history(ticker: str = "OGDC") -> dict[str, Any]:
    from paisa.control import get_control_db_path
    from paisa.control.store import ControlStore
    from paisa.experiments.sentiment_experiment import ACADEMIC_DISCLAIMER

    symbol = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,15}", symbol):
        raise HTTPException(status_code=422, detail="Invalid ticker.")
    path = get_control_db_path()
    rows = ControlStore(path).prediction_history(symbol) if path.is_file() else []
    paired = [row for row in rows if row["actual_direction"] and row["prev_day_direction"]]
    count = len(paired)
    return {
        "ticker": symbol,
        "rows": rows,
        "scored_sessions": count,
        "hit_rate": sum(row["predicted_direction"] == row["actual_direction"] for row in paired) / count
        if count else None,
        "previous_day_hit_rate": sum(row["prev_day_direction"] == row["actual_direction"] for row in paired) / count
        if count else None,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }

_PROBABILITY_MATCH_TOLERANCE = 1e-4


def _forecast_root() -> Path:
    configured = os.getenv("PAISA_FORECAST_ROOT")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[3] / "artifacts" / "forecasts"


def _load_verified_forecast(
    *,
    ticker: str,
    comparison_id: str,
    comparison_manifest_sha256: str,
    selected_model: dict[str, Any],
    provider: str,
) -> dict[str, Any]:
    """Find and SHA-256-verify the latest forecast pack for this comparison & winner."""

    variant_id = selected_model["variant_id"]
    if not comparison_manifest_sha256 or not selected_model.get("training_run_id"):
        raise HTTPException(status_code=409, detail="Missing verified comparison lineage.")
    root = _forecast_root()
    if not root.is_dir():
        raise HTTPException(
            status_code=409,
            detail=(
                f"No verified next-session forecast pack exists for {ticker} "
                f"(comparison '{comparison_id}', selected model '{variant_id}'). "
                "Run scripts/build_selected_model_forecast.py to generate one."
            ),
        )

    candidates = sorted(
        (
            child
            for child in root.iterdir()
            if child.is_dir()
            and not child.is_symlink()
            and FORECAST_ID_PATTERN.fullmatch(child.name)
        ),
        key=lambda p: p.name,
        reverse=True,
    )

    matching_errors: list[str] = []
    for pack_dir in candidates:
        manifest_path = pack_dir / "artifact_manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            matching_errors.append(f"{pack_dir.name}: missing artifact_manifest.json")
            continue
        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            matching_errors.append(f"{pack_dir.name}: unreadable manifest ({exc})")
            continue
        if str(raw_manifest.get("ticker") or "").upper() != ticker.upper():
            continue
        if raw_manifest.get("comparison_id") != comparison_id:
            continue
        try:
            return verify_forecast_pack(
                pack_dir,
                expected_comparison_id=comparison_id,
                expected_comparison_manifest_sha256=comparison_manifest_sha256,
                expected_variant_id=variant_id,
                expected_registered_model_id=selected_model["registered_model_id"],
                expected_training_run_id=selected_model["training_run_id"],
                expected_algorithm=selected_model["algorithm"],
                expected_provider=provider,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Forecast pack '{pack_dir.name}' failed integrity verification: {exc}",
            ) from exc

    if matching_errors:
        raise HTTPException(
            status_code=409,
            detail=f"Forecast pack integrity failure for {ticker}: {matching_errors[0]}",
        )
    raise HTTPException(
        status_code=409,
        detail=(
            f"No verified next-session forecast pack matches {ticker} "
            f"(comparison '{comparison_id}', selected model '{variant_id}'). "
            "Run scripts/build_selected_model_forecast.py to generate one."
        ),
    )


def _attach_local_explanation(
    *,
    comparison_id: str,
    variant_id: str,
    target_date: str,
    expected_probability_up: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Find and verify the local SHAP / Expected Gradients explanation for a past date."""

    for kind in ("tree", "lstm"):
        for run_id in reversed(explanations_router._run_ids(kind=kind)):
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
            contributions_sorted = sorted(
                list(local.get("contributions", [])),
                key=lambda item: abs(float(item.get("shap_value", 0.0))),
                reverse=True,
            )
            return {
                "explanation_run_id": run_id,
                "source_pack_run_id": local.get("source_pack_run_id") or run_id,
                "explainer_method": local.get("explainer_method") or "SHAP",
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
    target_date: str | None = Query(
        default=None,
        description="Optional YYYY-MM-DD evaluated past session date; omit for next-session forecast.",
    ),
    repository: ArtifactRepository = Depends(get_artifact_repository),
) -> dict[str, Any]:
    """Return either the next-session forecast (default) or an evaluated past session."""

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

    comparison_manifest_sha = str(payload.pop("comparison_manifest_sha256", "") or "")
    variant_id = str(payload["selected_model"]["variant_id"])

    if target_date is None:
        # Real next-session forecast from SHA-256-verified offline forecast pack
        forecast = _load_verified_forecast(
            ticker=payload["ticker"],
            comparison_id=payload["comparison_id"],
            comparison_manifest_sha256=comparison_manifest_sha,
            selected_model=payload["selected_model"],
            provider=payload["data_provider"],
        )
        latest_data_date = str(forecast["latest_data_date"])
        est_next = str(forecast["estimated_next_session_date"])
        local_expl = forecast.get("local_explanation")
        if isinstance(local_expl, dict):
            try:
                json.dumps(local_expl, allow_nan=False)
            except ValueError:
                local_expl = None
        else:
            local_expl = None
        if local_expl is not None:
            local_expl["explanation_run_id"] = forecast["forecast_id"]
            local_expl["source_pack_run_id"] = forecast["forecast_id"]

        payload.update(
            {
                "mode": "forecast",
                "forecast_id": forecast["forecast_id"],
                "generated_at": forecast.get("generated_at"),
                "data_provider": forecast["data_provider"],
                "latest_data_date": latest_data_date,
                "feature_date": latest_data_date,
                "target_date": est_next,
                "estimated_next_session_date": est_next,
                "forecast_session_label": forecast.get("forecast_session_label")
                or f"Next trading session after {latest_data_date}",
                "staleness": compute_staleness(latest_data_date),
                "prediction": forecast["prediction"],
                "actual_outcome": None,
                "parity_check": forecast.get("parity_check"),
                "local_explanation": local_expl,
                "explanation_unavailable_reason": (
                    None if local_expl is not None
                    else "A verified local explanation is unavailable for this forecast."
                ),
            }
        )
        return payload

    # Evaluated past session from verified comparison pack + local SHAP/EG pack
    local_expl, reason = _attach_local_explanation(
        comparison_id=payload["comparison_id"],
        variant_id=variant_id,
        target_date=payload["target_date"],
        expected_probability_up=float(payload["prediction"]["class_probabilities"]["up"]),
    )
    payload.update(
        {
            "mode": "evaluated_past_session",
            "forecast_id": None,
            "generated_at": None,
            "estimated_next_session_date": None,
            "forecast_session_label": None,
            "staleness": None,
            "parity_check": None,
            "local_explanation": local_expl,
            "explanation_unavailable_reason": reason,
        }
    )
    return payload
