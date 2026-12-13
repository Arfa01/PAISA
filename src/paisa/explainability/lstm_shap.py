"""Immutable Expected Gradients (SHAP-style) evidence for the PAISA LSTM models.

Tree SHAP cannot explain TensorFlow recurrent neural networks.  This module
computes probability-space feature attributions for LSTM models (M-005, M-006)
using Expected Gradients (Integrated Gradients averaged over evenly spaced
chronological training-split background sequences) summed across the 20-session
sequence window into the same 19-feature schema used by Tree SHAP.

TensorFlow is imported lazily inside the builder so the offline verifier and
read-only API remain safe in the core CPU-only environment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd

from paisa.evidence.artifact_security import (
    atomic_rename_noreplace,
    prepare_output_root,
    reject_symlink_components,
    remove_staging_tree,
)
from paisa.evidence.diagnostics import contains_sensitive_text
from paisa.experiments.artifacts import sha256_file
from paisa.experiments.lstm import build_lstm_sequence_batch
from paisa.experiments.trainer import prepare_training_data
from paisa.experiments.training_features import TECHNICAL_FEATURE_COLUMNS
from paisa.experiments.unified_comparison import verify_unified_comparison_pack


SCHEMA_VERSION = "1.0"
ARTIFACT_TYPE = "paisa_lstm_gradient_explainability"
ACADEMIC_DISCLAIMER = "Academic simulation; not financial advice."
HOLDOUT_TERM = "shared project holdout"
TICKER = "OGDC"
LSTM_MODEL_ORDER = ("M-005", "M-006")
DEFAULT_BACKGROUND_COUNT = 25
DEFAULT_INTEGRATION_STEPS = 50
DEFAULT_ADDITIVITY_TOLERANCE = 5e-4
PREDICTION_REPRODUCTION_TOLERANCE = 1e-5
LSTM_RUN_ID_PATTERN = re.compile(
    r"XAI-\d{8}-\d{6}-OGDC-lstm-v1(?:-[a-z0-9][a-z0-9-]*)?"
)
EXPLAINER_TYPE = "tensorflow.expected_gradients"
EXPLAINER_METHOD_LABEL = "Expected Gradients (LSTM)"

LOCAL_EXPLANATION_COLUMNS = (
    "schema_version",
    "model_id",
    "registered_model_id",
    "algorithm",
    "ticker",
    "feature_date",
    "target_date",
    "predicted_class",
    "probability_up",
    "probability_down",
    "actual_class",
    "output_space",
    "expected_value",
    "direct_model_output",
    "reconstructed_model_output",
    "additivity_error",
    "feature_name",
    "feature_value",
    "shap_value",
    "absolute_contribution_rank",
    "contribution_direction",
)

GLOBAL_IMPORTANCE_COLUMNS = (
    "schema_version",
    "model_id",
    "registered_model_id",
    "algorithm",
    "feature_name",
    "feature_rank",
    "mean_absolute_shap_value",
    "signed_mean_shap_value",
    "share_of_total_absolute_attribution",
    "positive_contribution_count",
    "negative_contribution_count",
)

_FORBIDDEN_SUFFIXES = (
    ".joblib",
    ".pkl",
    ".pickle",
    ".keras",
    ".h5",
    ".hdf5",
    ".onnx",
    ".pt",
    ".pth",
    ".pb",
    ".ckpt",
    ".safetensors",
)

LSTM_LIMITATIONS = [
    "Expected Gradients attributes each LSTM prediction by integrating gradients from 25 chronological training-split background sequences and summing attributions across the 20-session input window for each feature.",
    "Attributions describe how this fitted recurrent model responded to historical inputs in probability space; they do not establish economic causation or guarantee future performance.",
    "Temporal interactions across the 20-session sequence are aggregated per input feature to align with the 19-feature schema used for the tree models.",
    "One stock (OGDC) and one historical holdout window do not generalize to other equities or market regimes.",
    "Academic simulation; not financial advice.",
]


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"XAI-{stamp}-{TICKER}-lstm-v1"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _evenly_spaced_indices(total: int, count: int) -> np.ndarray:
    if total <= 0:
        raise ValueError("Training sequence count must be positive")
    effective = min(total, count)
    if effective == 1:
        return np.array([0], dtype=int)
    return np.linspace(0, total - 1, num=effective, dtype=int)


def _contribution_direction(value: float) -> str:
    if value > 0.0:
        return "increased_model_output"
    if value < 0.0:
        return "decreased_model_output"
    return "neutral_model_output"


def _rank_values_descending(names: Sequence[str], values: Sequence[float]) -> dict[str, int]:
    order = sorted(
        zip(names, values, strict=True),
        key=lambda item: (-abs(float(item[1])), str(item[0])),
    )
    return {name: rank for rank, (name, _val) in enumerate(order, start=1)}


def _validate_lstm_run_inventory(lstm_run_dir: Path) -> tuple[dict[str, Any], str]:
    reject_symlink_components(lstm_run_dir, label="lstm_run_dir")
    manifest_path = lstm_run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("LSTM run_manifest.json is missing")
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported LSTM run_manifest schema_version")
    inventory = manifest.get("artifact_inventory", {}).get("files", [])
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("LSTM artifact_inventory is missing or empty")
    for entry in inventory:
        rel = entry["path"]
        target = lstm_run_dir / rel
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"LSTM artifact is missing or symlinked: {rel}")
        if sha256_file(target) != entry["sha256"]:
            raise ValueError(f"LSTM artifact checksum mismatch: {rel}")
    return manifest, manifest_sha


def _compute_expected_gradients(
    keras_model: Any,
    holdout_sequences: np.ndarray,
    background_sequences: np.ndarray,
    *,
    integration_steps: int,
    tensorflow_module: Any,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute probability-space Expected Gradients summed over sequence timesteps.

    Returns (expected_value, direct_probabilities, feature_attributions[N, F]).
    """

    tf = tensorflow_module
    bg_tensor = tf.constant(background_sequences, dtype=tf.float32)
    bg_preds = tf.reshape(keras_model(bg_tensor, training=False), (-1,)).numpy().astype(np.float64)
    expected_value = float(np.mean(bg_preds))

    holdout_tensor = tf.constant(holdout_sequences, dtype=tf.float32)
    direct_probs = (
        tf.reshape(keras_model(holdout_tensor, training=False), (-1,))
        .numpy()
        .astype(np.float64)
    )

    alphas = np.linspace(
        0.5 / integration_steps,
        1.0 - 0.5 / integration_steps,
        num=integration_steps,
        dtype=np.float32,
    )
    alphas_tf = tf.constant(alphas[:, None, None, None], dtype=tf.float32)
    n_samples, seq_len, n_features = holdout_sequences.shape
    n_bg = background_sequences.shape[0]
    attributions = np.zeros((n_samples, n_features), dtype=np.float64)

    @tf.function
    def _grad_step(x_single: Any, bg_batch: Any) -> Any:
        # x_single: [1, T, F], bg_batch: [K, T, F]
        diff = x_single - bg_batch  # [K, T, F]
        # Interpolate: [M, K, T, F] -> flatten to [M*K, T, F]
        interpolated = bg_batch[None, :, :, :] + alphas_tf * diff[None, :, :, :]
        flat = tf.reshape(interpolated, (integration_steps * n_bg, seq_len, n_features))
        with tf.GradientTape() as tape:
            tape.watch(flat)
            preds = tf.reshape(keras_model(flat, training=False), (-1,))
            total = tf.reduce_sum(preds)
        grads = tape.gradient(total, flat)
        grads = tf.reshape(grads, (integration_steps, n_bg, seq_len, n_features))
        mean_grads = tf.reduce_mean(grads, axis=0)  # [K, T, F]
        ig_per_bg = diff * mean_grads  # [K, T, F]
        # Average over background K and sum over sequence timesteps T -> [F]
        return tf.reduce_sum(tf.reduce_mean(ig_per_bg, axis=0), axis=0)

    for idx in range(n_samples):
        x_one = tf.constant(holdout_sequences[idx : idx + 1], dtype=tf.float32)
        attr_vec = _grad_step(x_one, bg_tensor).numpy().astype(np.float64)
        attributions[idx] = attr_vec

    return expected_value, direct_probs, attributions


def build_lstm_explainability_pack(
    *,
    lstm_run_dir: Path,
    comparison_run_dir: Path,
    output_root: Path,
    run_id: str | None = None,
    background_count: int = DEFAULT_BACKGROUND_COUNT,
    integration_steps: int = DEFAULT_INTEGRATION_STEPS,
    additivity_tolerance: float = DEFAULT_ADDITIVITY_TOLERANCE,
) -> dict[str, Any]:
    """Build and verify an immutable Expected Gradients pack for M-005 and M-006."""

    import tensorflow as tf  # lazy import so CPU-only API stays TF-free

    lstm_run_dir = Path(lstm_run_dir).resolve()
    comparison_run_dir = Path(comparison_run_dir).resolve()
    output_root = Path(output_root).resolve()

    resolved_run_id = run_id or _default_run_id()
    if not LSTM_RUN_ID_PATTERN.fullmatch(resolved_run_id):
        raise ValueError(f"Invalid LSTM explanation run_id: {resolved_run_id}")

    lstm_manifest, lstm_manifest_sha = _validate_lstm_run_inventory(lstm_run_dir)
    cmp_verification = verify_unified_comparison_pack(comparison_run_dir)
    cmp_manifest_sha = sha256_file(comparison_run_dir / "manifest.json")
    cmp_id = str(cmp_verification["comparison_id"])

    # Verify the comparison pack binds this exact LSTM run.
    cmp_sources = json.loads(
        (comparison_run_dir / "source_roots.json").read_text(encoding="utf-8")
    )
    cmp_sources_by_role = {row["role"]: row for row in cmp_sources["sources"]}
    if cmp_sources_by_role["lstm"]["run_id"] != lstm_manifest["run_id"]:
        raise ValueError("Comparison pack binds a different LSTM run ID")
    if cmp_sources_by_role["lstm"]["integrity_root_sha256"] != lstm_manifest_sha:
        raise ValueError("Comparison pack binds a different LSTM run manifest SHA-256")

    date_alignment = json.loads(
        (comparison_run_dir / "date_alignment.json").read_text(encoding="utf-8")
    )
    holdout_keys = date_alignment["shared_project_holdout"]["common_keys"]
    if not holdout_keys:
        raise ValueError("Shared project holdout common_keys is empty")

    # Prepare the exact same chronological feature table from frozen_input/OGDC_prices.csv.
    prices_path = lstm_run_dir / "frozen_input" / "OGDC_prices.csv"
    prices = pd.read_csv(prices_path)
    prepared = prepare_training_data(prices, symbol=TICKER)
    all_rows = prepared.model_frame.copy()
    all_rows["_feature_date_str"] = pd.to_datetime(all_rows["feature_date"]).dt.strftime(
        "%Y-%m-%d"
    )
    all_rows["_target_date_str"] = pd.to_datetime(all_rows["target_date"]).dt.strftime(
        "%Y-%m-%d"
    )

    holdout_lookup = {
        (row["_feature_date_str"], row["_target_date_str"]): idx
        for idx, row in all_rows.iterrows()
    }
    holdout_indices: list[Any] = []
    for key in holdout_keys:
        pair = (str(key["feature_date"]), str(key["target_date"]))
        if pair not in holdout_lookup:
            raise ValueError(f"Holdout key missing from prepared feature frame: {pair}")
        holdout_indices.append(holdout_lookup[pair])
    holdout_rows = all_rows.loc[holdout_indices].copy()
    feature_dates = [str(key["feature_date"]) for key in holdout_keys]
    target_dates = [str(key["target_date"]) for key in holdout_keys]
    actual_classes = [int(key["actual_class"]) for key in holdout_keys]

    model_ids_map = dict(lstm_manifest["model_ids"])
    model_order = tuple(sorted(model_ids_map.keys()))
    if model_order != LSTM_MODEL_ORDER:
        raise ValueError(f"Unexpected LSTM model variants: {model_order}")

    output_root = prepare_output_root(
        output_root,
        repository_root=Path(__file__).resolve().parents[3],
        label="output_dir",
    )
    final_dir = output_root / resolved_run_id
    if final_dir.exists():
        raise FileExistsError(f"Explanation pack already exists: {final_dir}")

    staging_parent = Path(tempfile.mkdtemp(prefix=f".staging-{resolved_run_id}-", dir=output_root))
    staging_dir = staging_parent / resolved_run_id
    staging_dir.mkdir(parents=True, exist_ok=False)
    (staging_dir / "local_explanations").mkdir(parents=True, exist_ok=False)

    try:
        explainer_models: list[dict[str, Any]] = []
        additivity_models: list[dict[str, Any]] = []
        global_rows: list[dict[str, Any]] = []
        ranks_by_model: dict[str, dict[str, int]] = {}

        for variant_id in model_order:
            registered_id = str(model_ids_map[variant_id])
            model_dir = lstm_run_dir / "models" / registered_id
            bundle = joblib.load(model_dir / "lstm_bundle.joblib")
            feature_columns = tuple(bundle.feature_columns)
            if feature_columns != tuple(TECHNICAL_FEATURE_COLUMNS):
                raise ValueError(f"Unexpected feature columns for {variant_id}")

            train_batch = build_lstm_sequence_batch(
                prepared.model_frame,
                prepared.splits.train,
                scaler=bundle.scaler,
                preprocessor=bundle.preprocessor,
                feature_columns=feature_columns,
                sequence_length=bundle.sequence_length,
                require_every_target=False,
            )
            holdout_batch = build_lstm_sequence_batch(
                prepared.model_frame,
                holdout_rows,
                scaler=bundle.scaler,
                preprocessor=bundle.preprocessor,
                feature_columns=feature_columns,
                sequence_length=bundle.sequence_length,
                require_every_target=True,
            )

            bg_indices = _evenly_spaced_indices(len(train_batch.values), background_count)
            bg_sequences = np.asarray(train_batch.values[bg_indices], dtype=np.float32)
            holdout_sequences = np.asarray(holdout_batch.values, dtype=np.float32)

            keras_model = bundle.load_keras_model(tensorflow_module=tf)
            expected_value, direct_probs, attributions = _compute_expected_gradients(
                keras_model,
                holdout_sequences,
                bg_sequences,
                integration_steps=integration_steps,
                tensorflow_module=tf,
            )

            # Verify direct probabilities match persisted predictions_all_splits.csv.
            persisted_preds = pd.read_csv(
                comparison_run_dir / "evidence" / "predictions" / variant_id / "predictions_all_splits.csv"
            )
            persisted_preds["_key"] = list(
                zip(
                    persisted_preds["feature_date"].astype(str),
                    persisted_preds["target_date"].astype(str),
                    strict=True,
                )
            )
            pred_map = persisted_preds.set_index("_key")["probability_up"].to_dict()
            persisted_probs = np.array(
                [float(pred_map[(fd, td)]) for fd, td in zip(feature_dates, target_dates, strict=True)],
                dtype=np.float64,
            )
            max_pred_diff = float(np.max(np.abs(direct_probs - persisted_probs)))
            if max_pred_diff > PREDICTION_REPRODUCTION_TOLERANCE:
                raise ValueError(
                    f"{variant_id} direct prediction mismatch vs persisted predictions: {max_pred_diff}"
                )

            reconstructed = expected_value + np.sum(attributions, axis=1)
            additivity_errors = reconstructed - direct_probs
            abs_errors = np.abs(additivity_errors)
            max_abs_error = float(np.max(abs_errors))
            mean_abs_error = float(np.mean(abs_errors))
            failing = int(np.sum(abs_errors > additivity_tolerance))
            passing = int(len(abs_errors) - failing)
            if failing > 0:
                raise ValueError(
                    f"{variant_id} failed additivity tolerance {additivity_tolerance}: "
                    f"max_abs_error={max_abs_error:.6g} ({failing} rows)"
                )

            # Sanity check: attributions must be finite and non-degenerate.
            if not np.all(np.isfinite(attributions)) or float(np.max(np.abs(attributions))) <= 0.0:
                raise ValueError(f"{variant_id} produced degenerate or non-finite attributions")

            # Raw feature values on feature_date (latest session in the 20-day window).
            raw_feature_matrix = holdout_rows[list(feature_columns)].to_numpy(dtype=np.float64)

            local_records: list[dict[str, Any]] = []
            for row_idx in range(len(holdout_keys)):
                prob_up = float(direct_probs[row_idx])
                prob_down = float(1.0 - prob_up)
                pred_class = 1 if prob_up >= 0.5 else 0
                row_attrs = attributions[row_idx]
                ranks = _rank_values_descending(feature_columns, row_attrs)
                for feat_idx, feat_name in enumerate(feature_columns):
                    shap_val = float(row_attrs[feat_idx])
                    local_records.append(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "model_id": variant_id,
                            "registered_model_id": registered_id,
                            "algorithm": "lstm",
                            "ticker": TICKER,
                            "feature_date": feature_dates[row_idx],
                            "target_date": target_dates[row_idx],
                            "predicted_class": pred_class,
                            "probability_up": repr(prob_up),
                            "probability_down": repr(prob_down),
                            "actual_class": actual_classes[row_idx],
                            "output_space": "probability",
                            "expected_value": repr(expected_value),
                            "direct_model_output": repr(prob_up),
                            "reconstructed_model_output": repr(float(reconstructed[row_idx])),
                            "additivity_error": repr(float(additivity_errors[row_idx])),
                            "feature_name": feat_name,
                            "feature_value": repr(float(raw_feature_matrix[row_idx, feat_idx])),
                            "shap_value": repr(shap_val),
                            "absolute_contribution_rank": ranks[feat_name],
                            "contribution_direction": _contribution_direction(shap_val),
                        }
                    )

            local_df = pd.DataFrame(local_records, columns=list(LOCAL_EXPLANATION_COLUMNS))
            local_df.to_csv(
                staging_dir / "local_explanations" / f"{variant_id}.csv",
                index=False,
                lineterminator="\n",
            )

            # Global feature importance summary
            mean_abs = np.mean(np.abs(attributions), axis=0)
            signed_mean = np.mean(attributions, axis=0)
            total_mean_abs = float(np.sum(mean_abs))
            pos_counts = np.sum(attributions > 0.0, axis=0)
            neg_counts = np.sum(attributions < 0.0, axis=0)
            global_ranks = _rank_values_descending(feature_columns, mean_abs)
            ranks_by_model[variant_id] = global_ranks

            for feat_idx, feat_name in enumerate(feature_columns):
                m_abs = float(mean_abs[feat_idx])
                global_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "model_id": variant_id,
                        "registered_model_id": registered_id,
                        "algorithm": "lstm",
                        "feature_name": feat_name,
                        "feature_rank": global_ranks[feat_name],
                        "mean_absolute_shap_value": repr(m_abs),
                        "signed_mean_shap_value": repr(float(signed_mean[feat_idx])),
                        "share_of_total_absolute_attribution": repr(
                            m_abs / total_mean_abs if total_mean_abs > 0.0 else 0.0
                        ),
                        "positive_contribution_count": int(pos_counts[feat_idx]),
                        "negative_contribution_count": int(neg_counts[feat_idx]),
                    }
                )

            explainer_models.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "model_id": variant_id,
                    "registered_model_id": registered_id,
                    "algorithm": "lstm",
                    "estimator_class": "KerasSequentialLSTM",
                    "explainer_type": EXPLAINER_TYPE,
                    "explainer_method_label": EXPLAINER_METHOD_LABEL,
                    "output_space": "probability",
                    "class_explained": 1,
                    "sequence_length": int(bundle.sequence_length),
                    "feature_count": len(feature_columns),
                    "row_count": len(holdout_keys),
                    "background_row_count": int(len(bg_sequences)),
                    "integration_steps": int(integration_steps),
                    "background_data_policy": (
                        f"{len(bg_sequences)} evenly spaced sequences from the chronological "
                        "training split; original fitted train-only preprocessor"
                    ),
                    "temporal_aggregation": (
                        f"summed across all {bundle.sequence_length} sequence timesteps per feature"
                    ),
                    "expected_value": expected_value,
                    "additivity_tolerance": float(additivity_tolerance),
                    "prediction_reproduction_max_abs_diff": max_pred_diff,
                    "tensorflow_version": str(tf.__version__),
                }
            )
            additivity_models.append(
                {
                    "model_id": variant_id,
                    "registered_model_id": registered_id,
                    "output_space": "probability",
                    "numerical_tolerance": float(additivity_tolerance),
                    "maximum_absolute_error": max_abs_error,
                    "mean_absolute_error": mean_abs_error,
                    "row_count_passing_tolerance": passing,
                    "row_count_failing_tolerance": failing,
                }
            )

        global_df = pd.DataFrame(global_rows, columns=list(GLOBAL_IMPORTANCE_COLUMNS))
        global_df = global_df.sort_values(
            ["model_id", "feature_rank", "feature_name"], kind="stable"
        )
        global_df.to_csv(
            staging_dir / "global_feature_importance.csv",
            index=False,
            lineterminator="\n",
        )

        cross_rows = []
        for feat_name in TECHNICAL_FEATURE_COLUMNS:
            model_ranks = [ranks_by_model[m][feat_name] for m in model_order]
            row = {"feature_name": feat_name}
            for m in model_order:
                row[f"{m.replace('-', '_')}_rank"] = ranks_by_model[m][feat_name]
            row["all_model_rank_range"] = max(model_ranks) - min(model_ranks)
            cross_rows.append(row)
        cross_df = pd.DataFrame(cross_rows)
        cross_df.to_csv(
            staging_dir / "cross_model_feature_rankings.csv",
            index=False,
            lineterminator="\n",
        )

        created_at = _utc_now_z()
        write_json(
            staging_dir / "source_run_references.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": resolved_run_id,
                "sources": [
                    {
                        "role": "lstm_experiment",
                        "run_id": str(lstm_manifest["run_id"]),
                        "manifest_sha256": lstm_manifest_sha,
                    },
                    {
                        "role": "unified_comparison",
                        "run_id": cmp_id,
                        "manifest_sha256": cmp_manifest_sha,
                    },
                    {
                        "role": "model_training",
                        "run_id": str(lstm_manifest["baseline_training_run"]["run_id"]),
                        "manifest_sha256": str(
                            lstm_manifest["baseline_training_run"]["manifest_sha256"]
                        ),
                    },
                    {
                        "role": "vertical_slice",
                        "run_id": str(lstm_manifest["baseline_vertical_slice"]["run_id"]),
                        "manifest_sha256": str(
                            lstm_manifest["baseline_vertical_slice"]["manifest_sha256"]
                        ),
                    },
                ],
            },
        )
        write_json(
            staging_dir / "explainer_contract.json",
            {
                "schema_version": SCHEMA_VERSION,
                "output_space_rule": (
                    "Attributions and direct outputs are positive-class probabilities "
                    "integrated over the 20-session sequence and summed per feature."
                ),
                "models": explainer_models,
            },
        )
        write_json(
            staging_dir / "feature_matrix_contract.json",
            {
                "schema_version": SCHEMA_VERSION,
                "ticker": TICKER,
                "holdout_terminology": HOLDOUT_TERM,
                "feature_columns": list(TECHNICAL_FEATURE_COLUMNS),
                "row_count": len(holdout_keys),
                "feature_dates": feature_dates,
                "target_dates": target_dates,
            },
        )
        write_json(
            staging_dir / "additivity_report.json",
            {
                "schema_version": SCHEMA_VERSION,
                "status": "PASS",
                "signed_error_definition": "reconstructed_model_output - direct_model_output",
                "models": additivity_models,
            },
        )
        write_json(
            staging_dir / "run_manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": ARTIFACT_TYPE,
                "run_id": resolved_run_id,
                "status": "PASS",
                "created_at": created_at,
                "ticker": TICKER,
                "holdout_terminology": HOLDOUT_TERM,
                "models": list(model_order),
                "explainer_type": EXPLAINER_TYPE,
                "tensorflow_version": str(tf.__version__),
                "disclaimer": ACADEMIC_DISCLAIMER,
            },
        )
        write_json(
            staging_dir / "final_summary.json",
            {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": ARTIFACT_TYPE,
                "run_id": resolved_run_id,
                "status": "PASS",
                "ticker": TICKER,
                "holdout_terminology": HOLDOUT_TERM,
                "row_count": len(holdout_keys),
                "models": list(model_order),
                "explainer_type": EXPLAINER_TYPE,
                "shap_version": f"ExpectedGradients (TF {tf.__version__})",
                "limitations": LSTM_LIMITATIONS,
                "disclaimer": ACADEMIC_DISCLAIMER,
            },
        )

        # Build SHA-256 inventory manifest.
        files = sorted(
            path.relative_to(staging_dir).as_posix()
            for path in staging_dir.rglob("*")
            if path.is_file() and path.name != "artifact_manifest.json"
        )
        write_json(
            staging_dir / "artifact_manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": ARTIFACT_TYPE,
                "run_id": resolved_run_id,
                "status": "PASS",
                "inventory": {
                    "algorithm": "sha256",
                    "root": ".",
                    "excludes": ["artifact_manifest.json"],
                    "files": [
                        {"path": rel, "sha256": sha256_file(staging_dir / rel)}
                        for rel in files
                    ],
                },
                "disclaimer": ACADEMIC_DISCLAIMER,
            },
        )

        # Self-verify staged pack before atomic publication.
        verification = verify_lstm_explainability_pack(staging_dir)
        atomic_rename_noreplace(staging_dir, final_dir)
        return {
            "run_id": resolved_run_id,
            "output_dir": str(final_dir),
            "status": verification["status"],
            "integrity_status": verification["integrity_status"],
            "artifact_manifest_sha256": verification["artifact_manifest_sha256"],
            "row_count": len(holdout_keys),
            "models": list(model_order),
            "additivity": additivity_models,
        }
    finally:
        remove_staging_tree(staging_parent, output_root=output_root)


def verify_lstm_explainability_pack(pack_dir: Path) -> dict[str, Any]:
    """Offline, model-free cryptographic & semantic verifier for LSTM packs."""

    pack_dir = Path(pack_dir)
    reject_symlink_components(pack_dir, label="lstm_explainability_pack")
    if not pack_dir.is_dir():
        raise ValueError("LSTM explanation pack directory does not exist")

    manifest_path = pack_dir / "artifact_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("artifact_manifest.json is missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("artifact_type") != ARTIFACT_TYPE
        or manifest.get("status") != "PASS"
        or manifest.get("disclaimer") != ACADEMIC_DISCLAIMER
    ):
        raise ValueError("LSTM explanation pack manifest header is invalid")
    run_id = str(manifest.get("run_id", ""))
    if not LSTM_RUN_ID_PATTERN.fullmatch(run_id) or run_id != pack_dir.name:
        raise ValueError("LSTM explanation pack run_id does not match directory name")

    inventory_entries = manifest.get("inventory", {}).get("files", [])
    if not isinstance(inventory_entries, list) or not inventory_entries:
        raise ValueError("artifact_manifest.json inventory is empty")

    expected_inventory: dict[str, str] = {}
    for entry in inventory_entries:
        rel = str(entry["path"])
        posix = PurePosixPath(rel)
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"Unsafe inventory path: {rel}")
        if posix.suffix.lower() in _FORBIDDEN_SUFFIXES:
            raise ValueError(f"Executable model artifact is forbidden in pack: {rel}")
        expected_inventory[rel] = str(entry["sha256"])

    actual_files = sorted(
        path.relative_to(pack_dir).as_posix()
        for path in pack_dir.rglob("*")
        if path.is_file() and path.name != "artifact_manifest.json"
    )
    if set(actual_files) != set(expected_inventory):
        raise ValueError("LSTM explanation pack files do not match artifact_manifest.json")

    payloads: dict[str, bytes] = {}
    for rel, expected_sha in expected_inventory.items():
        path = pack_dir / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unsafe or missing pack member: {rel}")
        raw = path.read_bytes()
        if _sha256_bytes(raw) != expected_sha:
            raise ValueError(f"Checksum mismatch for {rel}")
        text = raw.decode("utf-8")
        if contains_sensitive_text(text):
            raise ValueError(f"Prohibited local path or sensitive text in {rel}")
        payloads[rel] = raw

    required_files = {
        "source_run_references.json",
        "run_manifest.json",
        "final_summary.json",
        "explainer_contract.json",
        "feature_matrix_contract.json",
        "additivity_report.json",
        "global_feature_importance.csv",
        "cross_model_feature_rankings.csv",
        *(f"local_explanations/{model_id}.csv" for model_id in LSTM_MODEL_ORDER),
    }
    if not required_files <= set(payloads):
        raise ValueError("LSTM explanation pack is missing required artifacts")

    features_contract = json.loads(payloads["feature_matrix_contract.json"])
    explainer_contract = json.loads(payloads["explainer_contract.json"])
    additivity_report = json.loads(payloads["additivity_report.json"])
    summary = json.loads(payloads["final_summary.json"])

    if summary.get("status") != "PASS" or additivity_report.get("status") != "PASS":
        raise ValueError("LSTM explanation pack status is not PASS")
    feature_columns = list(features_contract["feature_columns"])
    target_dates = list(features_contract["target_dates"])
    row_count = int(features_contract["row_count"])
    if row_count <= 0 or len(target_dates) != row_count:
        raise ValueError("feature_matrix_contract row_count disagrees with target_dates")

    explainers_by_model = {m["model_id"]: m for m in explainer_contract["models"]}
    additivity_by_model = {m["model_id"]: m for m in additivity_report["models"]}
    global_df = pd.read_csv(
        io.BytesIO(payloads["global_feature_importance.csv"]),
        float_precision="round_trip",
    )
    cross_df = pd.read_csv(
        io.BytesIO(payloads["cross_model_feature_rankings.csv"]),
        float_precision="round_trip",
    )

    replayed_ranks: dict[str, dict[str, int]] = {}
    for model_id in LSTM_MODEL_ORDER:
        local_df = pd.read_csv(
            io.BytesIO(payloads[f"local_explanations/{model_id}.csv"]),
            keep_default_na=False,
            float_precision="round_trip",
        )
        if tuple(local_df.columns) != LOCAL_EXPLANATION_COLUMNS:
            raise ValueError(f"Unexpected columns in local_explanations/{model_id}.csv")
        if len(local_df) != row_count * len(feature_columns):
            raise ValueError(f"Unexpected row count in local_explanations/{model_id}.csv")

        tolerance = float(explainers_by_model[model_id]["additivity_tolerance"])
        expected_val = float(explainers_by_model[model_id]["expected_value"])
        max_err = 0.0
        for tdate, group in local_df.groupby("target_date", sort=False):
            if len(group) != len(feature_columns):
                raise ValueError(f"{model_id} date {tdate} has incomplete features")
            shap_sum = float(group["shap_value"].astype(float).sum())
            direct = float(group["direct_model_output"].iloc[0])
            reconstructed = expected_val + shap_sum
            err = abs(reconstructed - direct)
            if not math.isfinite(err) or err > tolerance:
                raise ValueError(
                    f"{model_id} date {tdate} failed additivity replay: err={err} > {tolerance}"
                )
            if err > max_err:
                max_err = err

        reported_max = float(additivity_by_model[model_id]["maximum_absolute_error"])
        if not math.isclose(max_err, reported_max, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"{model_id} reported maximum_absolute_error disagrees with replay")

        # Verify global importance replay matches CSV
        mean_abs_by_feat = (
            local_df.assign(_abs=local_df["shap_value"].astype(float).abs())
            .groupby("feature_name")["_abs"]
            .mean()
            .to_dict()
        )
        ranks = _rank_values_descending(
            feature_columns, [mean_abs_by_feat[f] for f in feature_columns]
        )
        replayed_ranks[model_id] = ranks
        model_global = global_df.loc[global_df["model_id"] == model_id]
        if len(model_global) != len(feature_columns):
            raise ValueError(f"Global importance row count mismatch for {model_id}")
        for row in model_global.itertuples():
            fname = str(row.feature_name)
            if int(row.feature_rank) != ranks[fname]:
                raise ValueError(f"Global feature rank mismatch for {model_id}.{fname}")
            if not math.isclose(
                float(row.mean_absolute_shap_value),
                float(mean_abs_by_feat[fname]),
                rel_tol=1e-6,
                abs_tol=1e-9,
            ):
                raise ValueError(f"Global mean_absolute_shap_value mismatch for {model_id}.{fname}")

    for row in cross_df.itertuples():
        fname = str(row.feature_name)
        m5_r = int(row.M_005_rank)
        m6_r = int(row.M_006_rank)
        if m5_r != replayed_ranks["M-005"][fname] or m6_r != replayed_ranks["M-006"][fname]:
            raise ValueError(f"Cross-model ranking mismatch for {fname}")
        if int(row.all_model_rank_range) != abs(m5_r - m6_r):
            raise ValueError(f"Cross-model rank_range mismatch for {fname}")

    return {
        "run_id": run_id,
        "status": "PASS",
        "integrity_status": "PASS",
        "authentication_status": "NOT_AUTHENTICATED",
        "artifact_manifest_sha256": manifest_sha256,
        "row_count": row_count,
        "models": list(LSTM_MODEL_ORDER),
    }
