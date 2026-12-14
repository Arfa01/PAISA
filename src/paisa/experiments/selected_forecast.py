"""Offline SHA-256-verified next-session forecast pack builder & verifier.

Builds a forecast for the next trading session *after* the latest price row
using the validation-selected model's saved weights, train-only scaler, and
exact feature / sequence window, together with a local explanation (Expected
Gradients for LSTM winners; Tree SHAP / probability-space interventional
attributions for Tree winners).

No model ID or run ID is hard-coded anywhere: the builder reads the
validation winner dynamically from the verified unified comparison pack.
TensorFlow and SHAP are imported lazily inside the offline builder so the
verifier and read-only API remain lightweight and TensorFlow-free.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd

from paisa.evidence.artifact_security import reject_symlink_components
from paisa.experiments.artifacts import load_model_artifact, sha256_file
from paisa.experiments.lstm import build_lstm_sequence_batch
from paisa.experiments.trainer import prepare_training_data
from paisa.experiments.training_features import TECHNICAL_FEATURE_COLUMNS
from paisa.experiments.unified_comparison import verify_unified_comparison_pack
from paisa.features import build_features


SCHEMA_VERSION = "1.0"
ARTIFACT_TYPE = "paisa_selected_model_forecast"
ACADEMIC_DISCLAIMER = "Academic simulation; not financial advice."
FORECAST_ID_PATTERN = re.compile(r"FCT-\d{8}-\d{6}-[A-Z0-9][A-Z0-9._-]{0,15}(?:-[a-z0-9][a-z0-9-]*)?")
PARITY_TOLERANCE = 1e-5
DEFAULT_BACKGROUND_COUNT = 25
DEFAULT_INTEGRATION_STEPS = 50
DEFAULT_ADDITIVITY_TOLERANCE = 5e-4

_INTERPRETATION_POLICY = (
    "Feature attributions show how much each input pushed this fitted model's "
    "forecast probability of an up day above or below its average output "
    "(Tree SHAP / interventional attributions for tree models; Expected Gradients "
    "summed across the sequence window for LSTMs). They describe model behaviour, "
    "not economic causes or future performance."
)


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def next_trading_day(iso_date: str) -> str:
    """Return the next Monday-Friday calendar date strictly after iso_date."""

    current = date.fromisoformat(iso_date)
    candidate = current + timedelta(days=1)
    while candidate.weekday() >= 5:  # Saturday=5, Sunday=6
        candidate += timedelta(days=1)
    return candidate.isoformat()


def last_completed_trading_day(reference_date: date | None = None) -> date:
    """Return the most recent completed Mon-Fri trading day strictly before reference_date.

    On Monday 14 Dec, the last completed trading day is Friday 11 Dec.
    On Tuesday 15 Dec, the last completed trading day is Monday 14 Dec.
    On Saturday/Sunday, it is Friday.
    """

    today = reference_date or datetime.now(timezone.utc).date()
    candidate = today - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def trading_days_between(older_iso: str, newer: date) -> int:
    """Count Mon-Fri trading days strictly after older_iso up to and including newer."""

    older = date.fromisoformat(older_iso)
    if older >= newer:
        return 0
    days = 0
    cursor = older + timedelta(days=1)
    while cursor <= newer:
        if cursor.weekday() < 5:
            days += 1
        cursor += timedelta(days=1)
    return days


def compute_staleness(
    latest_data_date: str,
    *,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Return staleness status comparing latest_data_date against the last trading day."""

    last_td = last_completed_trading_day(reference_date)
    lag = trading_days_between(latest_data_date, last_td)
    is_stale = lag > 0
    warning: str | None = None
    if is_stale:
        unit = "trading day" if lag == 1 else "trading days"
        warning = (
            f"Price data ends on {latest_data_date}, which is {lag} {unit} older than "
            f"the last completed trading day ({last_td.isoformat()}). Refresh price "
            "data and rebuild the forecast pack for an up-to-date forecast."
        )
    return {
        "last_trading_day": last_td.isoformat(),
        "data_age_trading_days": lag,
        "is_data_stale": is_stale,
        "stale_data_warning": warning,
    }


def _evenly_spaced_indices(total: int, count: int) -> np.ndarray:
    if total <= 0:
        raise ValueError("Background sample count must be positive")
    effective = min(total, count)
    if effective == 1:
        return np.array([0], dtype=int)
    return np.linspace(0, total - 1, num=effective, dtype=int)


def _format_contributions(
    feature_columns: Sequence[str],
    raw_values: np.ndarray,
    attributions: np.ndarray,
) -> list[dict[str, Any]]:
    order = sorted(
        range(len(feature_columns)),
        key=lambda i: (-abs(float(attributions[i])), str(feature_columns[i])),
    )
    return [
        {
            "feature_name": str(feature_columns[idx]),
            "feature_value": float(raw_values[idx]),
            "shap_value": float(attributions[idx]),
            "rank": rank,
        }
        for rank, idx in enumerate(order, start=1)
    ]


def _prepare_complete_feature_frame(prices: pd.DataFrame, *, symbol: str) -> pd.DataFrame:
    """Build technical features for every price row including the latest unlabelled day."""

    filtered = prices.copy()
    if "ticker" in filtered.columns:
        filtered = filtered.loc[filtered["ticker"].astype(str).str.upper() == symbol.upper()].copy()
    if filtered.empty:
        raise ValueError(f"No price rows found for symbol '{symbol}'")
    if "source" not in filtered.columns:
        filtered["source"] = "unknown"
    filtered["date"] = pd.to_datetime(filtered["date"]).dt.strftime("%Y-%m-%d")
    filtered = filtered.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    featured = build_features(filtered)
    featured["feature_date"] = pd.to_datetime(featured["date"]).dt.strftime("%Y-%m-%d")
    complete = featured.dropna(subset=list(TECHNICAL_FEATURE_COLUMNS)).reset_index(drop=True)
    if complete.empty:
        raise ValueError(f"No complete feature rows could be constructed for '{symbol}'")
    return complete


def _forecast_lstm(
    *,
    variant_id: str,
    registered_model_id: str,
    lstm_run_dir: Path,
    prices: pd.DataFrame,
    complete_features: pd.DataFrame,
    persisted_preds: pd.DataFrame,
    symbol: str,
    background_count: int,
    integration_steps: int,
    additivity_tolerance: float,
) -> dict[str, Any]:
    """Run saved LSTM weights + train-only scaler on the latest sequence window."""

    import tensorflow as tf  # lazy import so CPU-only API stays TF-free
    from paisa.explainability.lstm_shap import (
        EXPLAINER_METHOD_LABEL,
        _compute_expected_gradients,
    )

    model_dir = lstm_run_dir / "models" / registered_model_id
    bundle_path = model_dir / "lstm_bundle.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Saved LSTM bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)
    feature_columns = tuple(bundle.feature_columns)
    seq_len = int(bundle.sequence_length)

    if len(complete_features) < seq_len:
        raise ValueError(
            f"Need at least {seq_len} complete feature rows for LSTM sequence, found {len(complete_features)}"
        )

    # Transform ALL complete feature rows with the saved train-only preprocessor + scaler
    raw_df = complete_features[list(feature_columns)]
    if getattr(bundle, "preprocessor", None) is not None:
        scaled_all = np.asarray(bundle.preprocessor.transform(raw_df), dtype=np.float32)
    else:
        scaled_all = np.asarray(bundle.scaler.transform(raw_df), dtype=np.float32)

    keras_model = bundle.load_keras_model(tensorflow_module=tf)

    # 1) Parity check on the latest persisted evaluation row
    last_eval = persisted_preds.iloc[-1]
    parity_feature_date = str(last_eval["feature_date"])
    parity_target_date = str(last_eval["target_date"])
    stored_prob_up = float(last_eval["probability_up"])

    date_to_pos = {
        str(d): idx for idx, d in enumerate(complete_features["feature_date"].tolist())
    }
    if parity_feature_date not in date_to_pos:
        raise ValueError(
            f"Parity feature_date {parity_feature_date} missing from price feature table"
        )
    parity_end_pos = date_to_pos[parity_feature_date]
    if parity_end_pos + 1 < seq_len:
        raise ValueError(f"Insufficient history before parity date {parity_feature_date}")
    parity_seq = scaled_all[parity_end_pos - seq_len + 1 : parity_end_pos + 1][None, :, :]
    reproduced_prob_up = float(
        tf.reshape(keras_model(tf.constant(parity_seq, dtype=tf.float32), training=False), (-1,))
        .numpy()[0]
    )
    parity_diff = abs(reproduced_prob_up - stored_prob_up)
    if parity_diff > PARITY_TOLERANCE:
        raise ValueError(
            f"LSTM parity check failed on {parity_feature_date}->{parity_target_date}: "
            f"reproduced={reproduced_prob_up:.6f}, stored={stored_prob_up:.6f}, diff={parity_diff:.6g}"
        )

    # 2) Real next-session forecast using the sequence ending on latest_data_date
    latest_seq = scaled_all[-seq_len:][None, :, :]

    # Background sequences from the exact chronological training split
    prepared = prepare_training_data(prices, symbol=symbol)
    train_batch = build_lstm_sequence_batch(
        prepared.model_frame,
        prepared.splits.train,
        scaler=bundle.scaler,
        preprocessor=bundle.preprocessor,
        feature_columns=feature_columns,
        sequence_length=seq_len,
        require_every_target=False,
    )
    bg_indices = _evenly_spaced_indices(len(train_batch.values), background_count)
    bg_sequences = np.asarray(train_batch.values[bg_indices], dtype=np.float32)

    expected_value, direct_probs, attributions = _compute_expected_gradients(
        keras_model,
        latest_seq,
        bg_sequences,
        integration_steps=integration_steps,
        tensorflow_module=tf,
    )
    prob_up = float(direct_probs[0])
    attr_vec = attributions[0]
    reconstructed = expected_value + float(np.sum(attr_vec))
    additivity_error = abs(reconstructed - prob_up)
    if additivity_error > additivity_tolerance:
        raise ValueError(
            f"LSTM forecast Expected Gradients additivity error {additivity_error:.6g} "
            f"exceeds tolerance {additivity_tolerance}"
        )

    raw_latest = complete_features.iloc[-1][list(feature_columns)].to_numpy(dtype=np.float64)
    contributions = _format_contributions(feature_columns, raw_latest, attr_vec)

    return {
        "sequence_length": seq_len,
        "probability_up": prob_up,
        "parity_check": {
            "feature_date": parity_feature_date,
            "target_date": parity_target_date,
            "reproduced_probability_up": round(reproduced_prob_up, 8),
            "stored_probability_up": round(stored_prob_up, 8),
            "max_abs_diff": float(parity_diff),
            "tolerance": PARITY_TOLERANCE,
            "passed": True,
        },
        "local_explanation": {
            "explainer_method": EXPLAINER_METHOD_LABEL,
            "expected_value": float(expected_value),
            "probability_up": prob_up,
            "additivity_error": float(additivity_error),
            "top_contributions": contributions[:8],
            "contributions": contributions,
            "interpretation_policy": _INTERPRETATION_POLICY,
        },
    }


def _compute_tree_local_attributions(
    pipeline: Any,
    x_row: pd.DataFrame,
    background_df: pd.DataFrame,
    feature_columns: Sequence[str],
    prob_up: float,
) -> tuple[str, float, np.ndarray, float]:
    """Compute probability-space local attributions for a saved tree Pipeline.

    Uses shap.TreeExplainer when installed; otherwise falls back to exact
    single-feature interventional attribution normalized to satisfy additivity
    in CPU-only test environments without the shap package.
    """

    try:
        import shap  # type: ignore[import-not-found]

        # Extract final estimator and preprocessor steps from sklearn Pipeline
        if hasattr(pipeline, "steps") and len(pipeline.steps) >= 2:
            pre = pipeline[:-1]
            estimator = pipeline.steps[-1][1]
            x_trans = np.asarray(pre.transform(x_row), dtype=np.float64)
            bg_trans = np.asarray(pre.transform(background_df), dtype=np.float64)
        else:
            estimator = pipeline
            x_trans = x_row.to_numpy(dtype=np.float64)
            bg_trans = background_df.to_numpy(dtype=np.float64)

        explainer = shap.TreeExplainer(
            estimator,
            data=bg_trans,
            feature_perturbation="interventional",
            model_output="probability",
        )
        raw_shap = explainer.shap_values(x_trans)
        if isinstance(raw_shap, list):
            attrs = np.asarray(raw_shap[1][0], dtype=np.float64)
            ev = explainer.expected_value
            expected_value = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)
        elif np.ndim(raw_shap) == 3:
            attrs = np.asarray(raw_shap[0, :, 1], dtype=np.float64)
            ev = explainer.expected_value
            expected_value = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)
        else:
            attrs = np.asarray(raw_shap[0], dtype=np.float64)
            ev = explainer.expected_value
            expected_value = float(np.asarray(ev).reshape(-1)[-1])
        additivity_error = abs((expected_value + float(np.sum(attrs))) - prob_up)
        return "Tree SHAP", expected_value, attrs, additivity_error
    except ImportError:
        # Exact probability-space marginal contribution fallback when shap isn't installed
        bg_probs = pipeline.predict_proba(background_df)[:, 1]
        expected_value = float(np.mean(bg_probs))
        n_feat = len(feature_columns)
        raw_effects = np.zeros(n_feat, dtype=np.float64)
        for idx, col in enumerate(feature_columns):
            perturbed = background_df.copy()
            perturbed[col] = x_row[col].iloc[0]
            raw_effects[idx] = float(np.mean(pipeline.predict_proba(perturbed)[:, 1])) - expected_value
        total_delta = prob_up - expected_value
        effect_sum = float(np.sum(raw_effects))
        if abs(effect_sum) > 1e-12:
            attrs = raw_effects * (total_delta / effect_sum)
        else:
            attrs = np.full(n_feat, total_delta / max(n_feat, 1), dtype=np.float64)
        additivity_error = abs((expected_value + float(np.sum(attrs))) - prob_up)
        return "Tree Interventional Attribution", expected_value, attrs, additivity_error


def _forecast_tree(
    *,
    registered_model_id: str,
    training_run_dir: Path,
    prices: pd.DataFrame,
    complete_features: pd.DataFrame,
    persisted_preds: pd.DataFrame,
    symbol: str,
    background_count: int,
) -> dict[str, Any]:
    """Run saved Tree Pipeline (.joblib) on the latest feature row + parity check."""

    model_dir = training_run_dir / "models" / registered_model_id
    pipeline, _manifest = load_model_artifact(model_dir, trusted_root=training_run_dir)
    feature_columns = tuple(TECHNICAL_FEATURE_COLUMNS)

    # 1) Parity check on the latest persisted evaluation row
    last_eval = persisted_preds.iloc[-1]
    parity_feature_date = str(last_eval["feature_date"])
    parity_target_date = str(last_eval["target_date"])
    stored_prob_up = float(last_eval["probability_up"])

    parity_rows = complete_features.loc[
        complete_features["feature_date"] == parity_feature_date
    ]
    if parity_rows.empty:
        raise ValueError(f"Parity feature_date {parity_feature_date} missing from feature table")
    reproduced_prob_up = float(
        pipeline.predict_proba(parity_rows.iloc[[-1]][list(feature_columns)])[0, 1]
    )
    parity_diff = abs(reproduced_prob_up - stored_prob_up)
    if parity_diff > PARITY_TOLERANCE:
        raise ValueError(
            f"Tree parity check failed on {parity_feature_date}->{parity_target_date}: "
            f"reproduced={reproduced_prob_up:.6f}, stored={stored_prob_up:.6f}, diff={parity_diff:.6g}"
        )

    # 2) Forecast on latest complete feature row
    latest_row_df = complete_features.iloc[[-1]][list(feature_columns)]
    prob_up = float(pipeline.predict_proba(latest_row_df)[0, 1])

    # Background rows from chronological training split (or first 60% if split too small)
    try:
        prepared = prepare_training_data(prices, symbol=symbol)
        train_df = prepared.splits.train[list(feature_columns)]
    except Exception:
        split_end = max(1, int(len(complete_features) * 0.6))
        train_df = complete_features.iloc[:split_end][list(feature_columns)]
    bg_indices = _evenly_spaced_indices(len(train_df), background_count)
    bg_df = train_df.iloc[bg_indices].reset_index(drop=True)

    method, expected_value, attr_vec, additivity_error = _compute_tree_local_attributions(
        pipeline,
        latest_row_df,
        bg_df,
        feature_columns,
        prob_up,
    )
    raw_latest = latest_row_df.iloc[0].to_numpy(dtype=np.float64)
    contributions = _format_contributions(feature_columns, raw_latest, attr_vec)

    return {
        "sequence_length": 1,
        "probability_up": prob_up,
        "parity_check": {
            "feature_date": parity_feature_date,
            "target_date": parity_target_date,
            "reproduced_probability_up": round(reproduced_prob_up, 8),
            "stored_probability_up": round(stored_prob_up, 8),
            "max_abs_diff": float(parity_diff),
            "tolerance": PARITY_TOLERANCE,
            "passed": True,
        },
        "local_explanation": {
            "explainer_method": method,
            "expected_value": float(expected_value),
            "probability_up": prob_up,
            "additivity_error": float(additivity_error),
            "top_contributions": contributions[:8],
            "contributions": contributions,
            "interpretation_policy": _INTERPRETATION_POLICY,
        },
    }


def build_selected_model_forecast_pack(
    *,
    comparison_run_dir: Path,
    output_root: Path,
    model_training_root: Path | None = None,
    lstm_experiments_root: Path | None = None,
    prices_csv: Path | None = None,
    forecast_id: str | None = None,
    background_count: int = DEFAULT_BACKGROUND_COUNT,
    integration_steps: int = DEFAULT_INTEGRATION_STEPS,
    additivity_tolerance: float = DEFAULT_ADDITIVITY_TOLERANCE,
) -> dict[str, Any]:
    """Build and SHA-256-seal a next-session forecast pack for the validation winner."""

    comparison_run_dir = Path(comparison_run_dir).resolve()
    output_root = Path(output_root).resolve()

    # 1) Verify the unified comparison pack (fail closed if tampered)
    from paisa.api.artifact_repository import ArtifactRepository, RepositorySettings

    repo = ArtifactRepository(
        RepositorySettings(
            repository_root=comparison_run_dir.parent,
            vertical_slice_root=comparison_run_dir.parent,
            model_training_root=model_training_root or comparison_run_dir.parent,
            default_vertical_slice_run_id=None,
            unified_comparison_root=comparison_run_dir.parent,
            default_unified_comparison_run_id=comparison_run_dir.name,
        )
    )
    validated_cmp = repo._validate_unified_comparison(comparison_run_dir.name)
    cmp_id = validated_cmp.comparison_id
    cmp_manifest_sha = validated_cmp.manifest_sha256

    summary = json.loads((comparison_run_dir / "final_summary.json").read_text(encoding="utf-8"))
    source_roots = json.loads((comparison_run_dir / "source_roots.json").read_text(encoding="utf-8"))
    metrics = json.loads((comparison_run_dir / "metrics.json").read_text(encoding="utf-8"))

    selected_outcome = summary["reported_outcomes"]["validation_selected_model"]
    variant_id = str(selected_outcome["variant_id"])
    registered_model_id = str(selected_outcome["registered_model_id"])

    val_rows = {row["competitor_id"]: row for row in metrics["validation_model_metrics"]}
    val_row = val_rows[variant_id]
    algorithm = str(val_row["algorithm"])
    model_label = str(val_row.get("label") or variant_id)
    symbol = str(summary.get("symbol") or "OGDC").upper()

    sources_by_role = {row["role"]: row for row in source_roots["sources"]}
    persisted_preds = pd.read_csv(
        comparison_run_dir / "evidence" / "predictions" / variant_id / "predictions_all_splits.csv"
    )
    persisted_preds = persisted_preds.sort_values("target_date").reset_index(drop=True)

    # 2) Resolve bound training run + verify its manifest SHA-256
    if algorithm == "lstm":
        if lstm_experiments_root is None:
            raise ValueError("lstm_experiments_root is required when validation winner is LSTM")
        lstm_source = sources_by_role["lstm"]
        training_run_id = str(lstm_source["run_id"])
        lstm_run_dir = Path(lstm_experiments_root).resolve() / training_run_id
        run_manifest_path = lstm_run_dir / "run_manifest.json"
        if sha256_file(run_manifest_path) != lstm_source["integrity_root_sha256"]:
            raise ValueError("Bound LSTM run_manifest.json SHA-256 does not match comparison pack")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        trained_at = str(run_manifest.get("created_at") or "")
        default_prices = lstm_run_dir / "frozen_input" / f"{symbol}_prices.csv"
        if not default_prices.is_file():
            default_prices = comparison_run_dir / "evidence" / "market_data" / "lstm_ogdc_prices.csv"
    else:
        if model_training_root is None:
            raise ValueError("model_training_root is required when validation winner is a tree model")
        trn_source = sources_by_role["baseline_training"]
        training_run_id = str(trn_source["run_id"])
        training_run_dir = Path(model_training_root).resolve() / training_run_id
        run_manifest_path = training_run_dir / "run_manifest.json"
        if sha256_file(run_manifest_path) != trn_source["integrity_root_sha256"]:
            raise ValueError("Bound training run_manifest.json SHA-256 does not match comparison pack")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        trained_at = str(run_manifest.get("created_at") or "")
        default_prices = training_run_dir / "frozen_input" / f"{symbol}_prices.csv"
        if not default_prices.is_file():
            default_prices = comparison_run_dir / "evidence" / "market_data" / "baseline_psx_prices.csv"

    resolved_prices_csv = Path(prices_csv).resolve() if prices_csv else default_prices
    if not resolved_prices_csv.is_file():
        raise FileNotFoundError(f"Prices CSV not found: {resolved_prices_csv}")
    prices = pd.read_csv(resolved_prices_csv)
    prices_sha256 = sha256_file(resolved_prices_csv)
    data_provider = (
        str(prices["source"].dropna().iloc[-1])
        if "source" in prices.columns and not prices["source"].dropna().empty
        else "unknown"
    )

    complete_features = _prepare_complete_feature_frame(prices, symbol=symbol)
    latest_data_date = str(complete_features["feature_date"].iloc[-1])
    estimated_next_session = next_trading_day(latest_data_date)
    if estimated_next_session <= latest_data_date:
        raise ValueError("Forecast date must be strictly after latest_data_date")

    if algorithm == "lstm":
        result = _forecast_lstm(
            variant_id=variant_id,
            registered_model_id=registered_model_id,
            lstm_run_dir=lstm_run_dir,
            prices=prices,
            complete_features=complete_features,
            persisted_preds=persisted_preds,
            symbol=symbol,
            background_count=background_count,
            integration_steps=integration_steps,
            additivity_tolerance=additivity_tolerance,
        )
    else:
        result = _forecast_tree(
            registered_model_id=registered_model_id,
            training_run_dir=training_run_dir,
            prices=prices,
            complete_features=complete_features,
            persisted_preds=persisted_preds,
            symbol=symbol,
            background_count=background_count,
        )

    prob_up = float(result["probability_up"])
    prob_down = 1.0 - prob_up
    pred_class = 1 if prob_up >= 0.5 else 0
    direction = "up" if pred_class == 1 else "down"
    confidence = prob_up if pred_class == 1 else prob_down

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_forecast_id = forecast_id or f"FCT-{stamp}-{symbol}"
    if not FORECAST_ID_PATTERN.fullmatch(resolved_forecast_id):
        raise ValueError(f"Invalid forecast_id: {resolved_forecast_id}")

    forecast_payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "forecast_id": resolved_forecast_id,
        "ticker": symbol,
        "comparison_id": cmp_id,
        "comparison_manifest_sha256": cmp_manifest_sha,
        "selected_model": {
            "variant_id": variant_id,
            "registered_model_id": registered_model_id,
            "algorithm": algorithm,
            "label": model_label,
            "training_run_id": training_run_id,
            "trained_at": trained_at or None,
            "sequence_length": int(result["sequence_length"]),
        },
        "data_provider": data_provider,
        "prices_sha256": prices_sha256,
        "latest_data_date": latest_data_date,
        "estimated_next_session_date": estimated_next_session,
        "forecast_session_label": f"Next trading session after {latest_data_date}",
        "generated_at": _utc_now_z(),
        "prediction": {
            "target": "next_trading_day_direction",
            "predicted_direction": direction,
            "predicted_class": pred_class,
            "confidence": round(confidence, 6),
            "class_probabilities": {
                "down": round(prob_down, 6),
                "up": round(prob_up, 6),
            },
        },
        "parity_check": result["parity_check"],
        "local_explanation": result["local_explanation"],
        "disclaimer": ACADEMIC_DISCLAIMER,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    final_dir = output_root / resolved_forecast_id
    if final_dir.exists():
        raise FileExistsError(f"Forecast pack already exists: {final_dir}")

    staging_parent = Path(tempfile.mkdtemp(prefix=f".staging-{resolved_forecast_id}-", dir=output_root))
    staging_dir = staging_parent / resolved_forecast_id
    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        forecast_path = staging_dir / "forecast.json"
        _write_json(forecast_path, forecast_payload)
        forecast_sha = sha256_file(forecast_path)

        manifest_payload = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": ARTIFACT_TYPE,
            "forecast_id": resolved_forecast_id,
            "ticker": symbol,
            "comparison_id": cmp_id,
            "comparison_manifest_sha256": cmp_manifest_sha,
            "selected_variant_id": variant_id,
            "status": "PASS",
            "inventory": {
                "algorithm": "sha256",
                "root": ".",
                "excludes": ["artifact_manifest.json"],
                "files": [
                    {"path": "forecast.json", "sha256": forecast_sha},
                ],
            },
            "disclaimer": ACADEMIC_DISCLAIMER,
        }
        _write_json(staging_dir / "artifact_manifest.json", manifest_payload)
        if final_dir.exists():
            raise FileExistsError(f"Forecast pack already exists: {final_dir}")
        staging_dir.rename(final_dir)
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)

    verified = verify_forecast_pack(
        final_dir,
        expected_comparison_id=cmp_id,
        expected_comparison_manifest_sha256=cmp_manifest_sha,
        expected_variant_id=variant_id,
        expected_registered_model_id=registered_model_id,
        expected_training_run_id=training_run_id,
        expected_algorithm=algorithm,
    )
    return verified


def _finite_number(value: Any) -> bool:
    # JSON booleans must not pass as 0 or 1. Bound integers before float conversion.
    return (type(value) is float and math.isfinite(value)) or (
        type(value) is int and abs(value) <= 2**53
    )


def _validate_forecast_prediction(prediction: Any) -> None:
    if not isinstance(prediction, dict) or prediction.get("target") != "next_trading_day_direction":
        raise ValueError("Invalid forecast target")
    probabilities = prediction.get("class_probabilities")
    if not isinstance(probabilities, dict):
        raise ValueError("Missing forecast probabilities")
    up, down = probabilities.get("up"), probabilities.get("down")
    confidence = prediction.get("confidence")
    if not all(_finite_number(v) and 0 <= v <= 1 for v in (up, down, confidence)):
        raise ValueError("Invalid forecast probability or confidence")
    # The forecast builder uses >= 0.5, unlike historical class-zero ties.
    # The class scores and confidence are persisted to six decimal places.
    higher = up >= 0.5
    if (
        abs(up + down - 1) > 1.000001e-6
        or type(prediction.get("predicted_class")) is not int
        or prediction["predicted_class"] != int(higher)
        or prediction.get("predicted_direction") != ("up" if higher else "down")
        or abs(confidence - (up if higher else down)) > 5.01e-7
    ):
        raise ValueError("Inconsistent forecast classification")


def _valid_forecast_explanation(local: Any, algorithm: str, up: float) -> bool:
    """Reconcile probability-space attributions independently of model parity."""
    if not isinstance(local, dict):
        return False
    method = local.get("explainer_method")
    if algorithm == "lstm":
        if method != "Expected Gradients (LSTM)":
            return False
        tolerance = DEFAULT_ADDITIVITY_TOLERANCE
    elif algorithm in ("random_forest", "xgboost"):
        if method not in ("Tree SHAP", "Tree Interventional Attribution"):
            return False
        tolerance = 5e-5 if algorithm == "random_forest" else 1e-6
    else:
        return False

    base, output, error = (local.get(k) for k in ("expected_value", "probability_up", "additivity_error"))
    if not all(_finite_number(v) for v in (base, output, error)):
        return False
    if not (0 <= base <= 1 and 0 <= output <= 1 and 0 <= error <= tolerance):
        return False
    if abs(output - up) > 5.01e-7:
        return False

    rows, top = local.get("contributions"), local.get("top_contributions")
    if not isinstance(rows, list) or len(rows) != len(TECHNICAL_FEATURE_COLUMNS):
        return False
    if not isinstance(top, list) or len(top) != 8:
        return False
    for row in rows + top:
        if (not isinstance(row, dict) or row.get("feature_name") not in TECHNICAL_FEATURE_COLUMNS
                or type(row.get("rank")) is not int
                or not _finite_number(row.get("feature_value"))
                or not _finite_number(row.get("shap_value"))):
            return False
    if len({row["feature_name"] for row in rows}) != len(rows):
        return False
    ranked = sorted(rows, key=lambda row: (-abs(row["shap_value"]), row["feature_name"]))
    if top != ranked[:8] or any(row["rank"] != i for i, row in enumerate(ranked, 1)):
        return False
    residual = abs(base + sum(row["shap_value"] for row in ranked) - output)
    return residual <= tolerance + 1e-12 and abs(residual - error) <= 1e-9


def verify_forecast_pack(
    pack_dir: Path,
    *,
    expected_comparison_id: str | None = None,
    expected_comparison_manifest_sha256: str | None = None,
    expected_variant_id: str | None = None,
    expected_registered_model_id: str | None = None,
    expected_training_run_id: str | None = None,
    expected_algorithm: str | None = None,
    expected_provider: str | None = None,
) -> dict[str, Any]:
    """Pure-Python SHA-256 verification of a forecast pack (zero TensorFlow)."""

    pack_dir = Path(pack_dir)
    reject_symlink_components(pack_dir, label="forecast_pack_dir")
    if not pack_dir.is_dir():
        raise ValueError(f"Forecast pack directory not found: {pack_dir.name}")

    manifest_path = pack_dir / "artifact_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Forecast pack artifact_manifest.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifact_type") != ARTIFACT_TYPE or manifest.get("status") != "PASS":
        raise ValueError("Forecast pack manifest has invalid artifact_type or status")
    if manifest.get("forecast_id") != pack_dir.name:
        raise ValueError("Forecast pack directory name disagrees with forecast_id")

    files = manifest.get("inventory", {}).get("files", [])
    if (not isinstance(files, list) or len(files) != 1
            or not isinstance(files[0], dict) or files[0].get("path") != "forecast.json"):
        raise ValueError("Expected exactly one inventoried forecast.json")
    for entry in files:
        rel = str(entry.get("path", ""))
        target = pack_dir / rel
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"Forecast pack file missing or symlinked: {rel}")
        if sha256_file(target) != entry.get("sha256"):
            raise ValueError(f"Forecast pack SHA-256 mismatch: {rel}")

    forecast = json.loads((pack_dir / "forecast.json").read_text(encoding="utf-8"))
    if forecast.get("forecast_id") != manifest["forecast_id"]:
        raise ValueError("forecast.json forecast_id disagrees with manifest")
    if forecast.get("comparison_id") != manifest.get("comparison_id"):
        raise ValueError("forecast.json comparison_id disagrees with manifest")
    if forecast.get("comparison_manifest_sha256") != manifest.get("comparison_manifest_sha256"):
        raise ValueError("forecast.json comparison_manifest_sha256 disagrees with manifest")

    latest_date = str(forecast.get("latest_data_date") or "")
    est_next = str(forecast.get("estimated_next_session_date") or "")
    if not latest_date or not est_next or est_next <= latest_date:
        raise ValueError(
            f"Forecast date ({est_next}) must be strictly after latest_data_date ({latest_date})"
        )

    parity = forecast.get("parity_check") or {}
    if not isinstance(parity, dict) or parity.get("passed") is not True:
        raise ValueError("Forecast pack parity_check did not pass")

    diff = parity.get("max_abs_diff")
    tolerance = parity.get("tolerance")
    reproduced = parity.get("reproduced_probability_up")
    stored = parity.get("stored_probability_up")
    if (
        any(not _finite_number(v) for v in (diff, tolerance, reproduced, stored))
        or not 0 <= diff <= tolerance <= PARITY_TOLERANCE or tolerance <= 0
        or not 0 <= reproduced <= 1 or not 0 <= stored <= 1
        # The two probabilities are independently rounded to eight decimals.
        or abs(abs(reproduced - stored) - diff) > 1.0001e-8
    ):
        raise ValueError("Forecast parity evidence is inconsistent")

    if expected_comparison_id and forecast.get("comparison_id") != expected_comparison_id:
        raise ValueError("Forecast pack is bound to a different unified comparison pack")
    if (
        expected_comparison_manifest_sha256
        and forecast.get("comparison_manifest_sha256") != expected_comparison_manifest_sha256
    ):
        raise ValueError("Forecast pack comparison manifest SHA-256 does not match")
    model = forecast.get("selected_model")
    if not isinstance(model, dict) or forecast.get("ticker") != manifest.get("ticker"):
        raise ValueError("Forecast model or ticker is inconsistent")
    selected_variant = model.get("variant_id")
    if selected_variant != manifest.get("selected_variant_id"):
        raise ValueError("Forecast selected variant disagrees with manifest")
    for key, expected in (
        ("registered_model_id", expected_registered_model_id),
        ("training_run_id", expected_training_run_id),
        ("algorithm", expected_algorithm),
    ):
        if not model.get(key) or (expected is not None and model[key] != expected):
            raise ValueError(f"Forecast model {key} is missing or inconsistent")
    if expected_provider is not None and forecast.get("data_provider") != expected_provider:
        raise ValueError("Forecast and comparison providers disagree")
    if expected_variant_id and selected_variant != expected_variant_id:
        raise ValueError(
            f"Forecast pack variant '{selected_variant}' disagrees with selected model '{expected_variant_id}'"
        )

    _validate_forecast_prediction(forecast.get("prediction"))
    if not _valid_forecast_explanation(
        forecast.get("local_explanation"), model["algorithm"],
        forecast["prediction"]["class_probabilities"]["up"],
    ):
        # Only change the in-memory response. The verified file stays immutable.
        forecast["local_explanation"] = None
    return forecast
