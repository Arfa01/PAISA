"""Tests for Task 8: validation-selected model next-session forecast + evaluated past sessions."""

from __future__ import annotations

import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from paisa.api import explanations_router
from paisa.api.artifact_repository import clear_artifact_repository_cache
from paisa.api.main import app
from paisa.experiments.selected_forecast import (
    ACADEMIC_DISCLAIMER,
    ARTIFACT_TYPE,
    SCHEMA_VERSION,
    build_selected_model_forecast_pack,
    compute_staleness,
)
from paisa.experiments.training_features import TECHNICAL_FEATURE_COLUMNS
from paisa.features import build_features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_unified_comparison_api import (  # noqa: E402
    _make_comparison_pack,
    _reseal_pack,
    _write_json,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rename_and_customize_pack(
    cmp_root: Path,
    *,
    comparison_id: str,
    selected_variant: str = "M-005",
    prob_up_by_variant: dict[str, float] | None = None,
) -> Path:
    """Create a valid sealed CMP pack with a custom comparison_id and validation winner."""

    raw_dir = _make_comparison_pack(cmp_root)
    pack_dir = cmp_root / comparison_id
    if pack_dir != raw_dir:
        raw_dir.rename(pack_dir)

    for rel in (
        "comparison_contract.json",
        "date_alignment.json",
        "final_summary.json",
        "manifest.json",
        "metrics.json",
        "rankings.json",
        "source_roots.json",
    ):
        p = pack_dir / rel
        data = json.loads(p.read_text(encoding="utf-8"))
        if "comparison_id" in data:
            data["comparison_id"] = comparison_id
        _write_json(p, data)

    summary = json.loads((pack_dir / "final_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((pack_dir / "metrics.json").read_text(encoding="utf-8"))
    rankings = json.loads((pack_dir / "rankings.json").read_text(encoding="utf-8"))

    reg_by_variant = {
        row["competitor_id"]: row["registered_model_id"]
        for row in metrics["validation_model_metrics"]
    }

    val_rows = metrics["validation_model_metrics"]
    current_best = max(
        val_rows,
        key=lambda r: (
            float(r["balanced_accuracy"]),
            float(r["f1"]),
            float(r["accuracy"]),
        ),
    )
    target_row = next(r for r in val_rows if r["competitor_id"] == selected_variant)
    if target_row is not current_best:
        metric_fields = (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "matthews_corrcoef",
            "roc_auc",
            "brier_score",
            "log_loss",
            "expected_calibration_error",
            "confusion_matrix",
            "predicted_class_counts",
            "predicted_class_distribution",
            "calibration",
        )
        for field in metric_fields:
            if field in target_row and field in current_best:
                target_row[field], current_best[field] = (
                    current_best[field],
                    target_row[field],
                )

    winner = next(r for r in val_rows if r["competitor_id"] == selected_variant)
    summary["reported_outcomes"]["validation_selected_model"].update(
        {
            "variant_id": selected_variant,
            "registered_model_id": reg_by_variant[selected_variant],
            "balanced_accuracy": winner["balanced_accuracy"],
            "accuracy": winner["accuracy"],
            "f1": winner["f1"],
        }
    )

    lstm_rows = [r for r in val_rows if r["competitor_id"] in ("M-005", "M-006")]
    best_lstm = max(
        lstm_rows,
        key=lambda r: (
            float(r["balanced_accuracy"]),
            float(r["f1"]),
            float(r["accuracy"]),
            -int(r["competitor_id"].split("-")[1]),
        ),
    )
    summary["reported_outcomes"]["lstm_validation_preferred_model"].update(
        {
            "variant_id": best_lstm["competitor_id"],
            "registered_model_id": best_lstm["registered_model_id"],
            "balanced_accuracy": best_lstm["balanced_accuracy"],
            "accuracy": best_lstm["accuracy"],
            "f1": best_lstm["f1"],
        }
    )

    val_by_id = {r["competitor_id"]: r for r in val_rows}
    for key in ("validation_model_selection", "lstm_validation_preference"):
        rows = rankings[key]
        for row in rows:
            src = val_by_id[row["competitor_id"]]
            row["balanced_accuracy"] = src["balanced_accuracy"]
            row["f1"] = src["f1"]
            row["accuracy"] = src["accuracy"]
        rows.sort(
            key=lambda r: (
                -float(r["balanced_accuracy"]),
                -float(r["f1"]),
                -float(r["accuracy"]),
                int(r["competitor_id"].split("-")[1]),
            )
        )
        for idx, row in enumerate(rows, 1):
            row["rank"] = idx

    _write_json(pack_dir / "final_summary.json", summary)
    _write_json(pack_dir / "metrics.json", metrics)
    _write_json(pack_dir / "rankings.json", rankings)

    probs = prob_up_by_variant or {
        "M-001": 0.44,
        "M-002": 0.58,
        "M-003": 0.49,
        "M-004": 0.53,
        "M-005": 0.61,
        "M-006": 0.52,
    }
    for variant, reg_id in reg_by_variant.items():
        p_up = probs.get(variant, 0.55)
        p_down = 1.0 - p_up
        pred_cls = int(p_up > p_down)
        csv_path = pack_dir / "evidence" / "predictions" / variant / "predictions_all_splits.csv"
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "schema_version",
                "model_id",
                "ticker",
                "feature_date",
                "target_date",
                "predicted_class",
                "probability_up",
                "probability_down",
                "actual_class",
            ]
        )
        writer.writerow(["1.0", reg_id, "OGDC", "2026-12-09", "2026-12-10", 0, 0.45, 0.55, 0])
        writer.writerow(["1.0", reg_id, "OGDC", "2026-12-10", "2026-12-11", pred_cls, p_up, p_down, 1])
        csv_path.write_text(buf.getvalue(), encoding="utf-8")

    src_roots = json.loads((pack_dir / "source_roots.json").read_text(encoding="utf-8"))

    trn_path = pack_dir / "evidence/source_manifests/baseline_training_run_manifest.json"
    old_trn_sha = _sha(trn_path)
    trn_doc = json.loads(trn_path.read_text(encoding="utf-8"))
    for entry in trn_doc.get("artifact_inventory", {}).get("files", []):
        rel = entry.get("path", "")
        if rel.endswith("predictions_all_splits.csv"):
            for m in ("M-001", "M-002", "M-003", "M-004"):
                if m in rel:
                    entry["sha256"] = _sha(
                        pack_dir / f"evidence/predictions/{m}/predictions_all_splits.csv"
                    )
    _write_json(trn_path, trn_doc)
    new_trn_sha = _sha(trn_path)

    vsl_cert_path = pack_dir / "evidence/source_manifests/baseline_vertical_manifest_certificate.json"
    vsl_text = vsl_cert_path.read_text(encoding="utf-8")
    if old_trn_sha in vsl_text:
        vsl_cert_path.write_text(vsl_text.replace(old_trn_sha, new_trn_sha), encoding="utf-8")

    for name in ("baseline_psx_prices", "lstm_ogdc_prices"):
        prices = pack_dir / f"evidence/market_data/{name}.csv"
        prices.write_text("date,ticker,source\n2026-12-11,OGDC,pypsx_api\n", encoding="utf-8")
    vsl = json.loads(vsl_cert_path.read_text())
    for entry in vsl["artifact_inventory"]["files"]:
        if entry["path"] == "input_snapshot/psx_prices.csv":
            entry["sha256"] = _sha(pack_dir / "evidence/market_data/baseline_psx_prices.csv")
    _write_json(vsl_cert_path, vsl)

    lstm_art_path = pack_dir / "evidence/source_manifests/lstm_artifact_manifest.json"
    lstm_art = json.loads(lstm_art_path.read_text(encoding="utf-8"))
    for entry in lstm_art.get("files", []):
        rel = entry.get("path", "")
        if rel == "frozen_input/OGDC_prices.csv":
            entry["sha256"] = _sha(pack_dir / "evidence/market_data/lstm_ogdc_prices.csv")
        if rel.endswith("predictions_all_splits.csv"):
            for m in ("M-005", "M-006"):
                if m in rel:
                    entry["sha256"] = _sha(
                        pack_dir / f"evidence/predictions/{m}/predictions_all_splits.csv"
                    )
    _write_json(lstm_art_path, lstm_art)
    new_lstm_art_sha = _sha(lstm_art_path)

    lstm_run_path = pack_dir / "evidence/source_manifests/lstm_run_manifest.json"
    lstm_run_doc = json.loads(lstm_run_path.read_text(encoding="utf-8"))
    if isinstance(lstm_run_doc.get("baseline_training_run"), dict):
        lstm_run_doc["baseline_training_run"]["manifest_sha256"] = new_trn_sha
    for entry in lstm_run_doc.get("artifact_inventory", {}).get("files", []):
        rel = entry.get("path", "")
        if rel == "frozen_input/OGDC_prices.csv":
            entry["sha256"] = _sha(pack_dir / "evidence/market_data/lstm_ogdc_prices.csv")
        if rel == "artifact_manifest.json":
            entry["sha256"] = new_lstm_art_sha
        elif rel.endswith("predictions_all_splits.csv"):
            for m in ("M-005", "M-006"):
                if m in rel:
                    entry["sha256"] = _sha(
                        pack_dir / f"evidence/predictions/{m}/predictions_all_splits.csv"
                    )
    _write_json(lstm_run_path, lstm_run_doc)

    for ev in src_roots.get("evidence_files", []):
        p = pack_dir / ev["pack_path"]
        if p.is_file():
            ev["sha256"] = _sha(p)
    for src in src_roots.get("sources", []):
        role = src.get("role")
        if role == "baseline_training":
            src["integrity_root_sha256"] = new_trn_sha
            src["integrity_root_pack_sha256"] = new_trn_sha
        elif role == "baseline_vertical_slice":
            src["integrity_root_pack_sha256"] = _sha(vsl_cert_path)
        elif role == "lstm":
            digest = _sha(lstm_run_path)
            src["integrity_root_sha256"] = digest
            src["integrity_root_pack_sha256"] = digest
    _write_json(pack_dir / "source_roots.json", src_roots)
    _reseal_pack(pack_dir)
    return pack_dir


def _make_sealed_forecast_pack(
    forecast_root: Path,
    cmp_dir: Path,
    *,
    forecast_id: str,
    variant_id: str,
    algorithm: str,
    probability_up: float = 0.63,
    latest_data_date: str = "2026-12-11",
    estimated_next_session_date: str = "2026-12-14",
) -> Path:
    """Create a sealed forecast pack bound to ``cmp_dir``."""

    cmp_id = cmp_dir.name
    cmp_manifest_sha = _sha(cmp_dir / "manifest.json")
    pack_dir = forecast_root / forecast_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    prob_down = round(1.0 - probability_up, 6)
    pred_cls = 1 if probability_up >= 0.5 else 0
    features = sorted(TECHNICAL_FEATURE_COLUMNS, key=lambda name: (name != "close_lag_1", name))
    contributions = [
        {"feature_name": name, "feature_value": 290.69, "rank": i,
         "shap_value": probability_up - 0.5 if i == 1 else 0.0}
        for i, name in enumerate(features, 1)
    ]
    forecast_doc = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "forecast_id": forecast_id,
        "ticker": "OGDC",
        "comparison_id": cmp_id,
        "comparison_manifest_sha256": cmp_manifest_sha,
        "selected_model": {
            "variant_id": variant_id,
            "registered_model_id": f"{variant_id}-api-fixture-registered-model",
            "algorithm": algorithm,
            "label": "test model",
            "training_run_id": "LSTM-api-fixture" if algorithm == "lstm" else "TRN-api-fixture",
            "trained_at": "2026-12-12T07:27:37Z",
            "sequence_length": 20 if algorithm == "lstm" else 1,
        },
        "data_provider": "pypsx_api",
        "prices_sha256": "a" * 64,
        "latest_data_date": latest_data_date,
        "estimated_next_session_date": estimated_next_session_date,
        "forecast_session_label": f"Next trading session after {latest_data_date}",
        "generated_at": "2026-12-14T06:00:00Z",
        "prediction": {
            "target": "next_trading_day_direction",
            "predicted_direction": "up" if pred_cls == 1 else "down",
            "predicted_class": pred_cls,
            "confidence": round(max(probability_up, prob_down), 6),
            "class_probabilities": {"down": prob_down, "up": round(probability_up, 6)},
        },
        "parity_check": {
            "feature_date": "2026-12-10",
            "target_date": "2026-12-11",
            "reproduced_probability_up": probability_up,
            "stored_probability_up": probability_up,
            "max_abs_diff": 0.0,
            "tolerance": 1e-5,
            "passed": True,
        },
        "local_explanation": {
            "explainer_method": "Expected Gradients (LSTM)" if algorithm == "lstm" else "Tree SHAP",
            "expected_value": 0.5,
            "probability_up": probability_up,
            "additivity_error": 0.0,
            "top_contributions": contributions[:8],
            "contributions": contributions,
            "interpretation_policy": "Attributions describe model behaviour.",
        },
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
    _write_json(pack_dir / "forecast.json", forecast_doc)
    _write_json(
        pack_dir / "artifact_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": ARTIFACT_TYPE,
            "forecast_id": forecast_id,
            "ticker": "OGDC",
            "comparison_id": cmp_id,
            "comparison_manifest_sha256": cmp_manifest_sha,
            "selected_variant_id": variant_id,
            "status": "PASS",
            "inventory": {
                "algorithm": "sha256",
                "root": ".",
                "excludes": ["artifact_manifest.json"],
                "files": [{"path": "forecast.json", "sha256": _sha(pack_dir / "forecast.json")}],
            },
            "disclaimer": ACADEMIC_DISCLAIMER,
        },
    )
    return pack_dir


def _setup_env(tmp_path: Path, monkeypatch, *, default_cmp: str | None = None) -> TestClient:
    monkeypatch.setenv("PAISA_UNIFIED_COMPARISON_ROOT", str(tmp_path / "comparisons"))
    monkeypatch.setenv("PAISA_FORECAST_ROOT", str(tmp_path / "forecasts"))
    if default_cmp:
        monkeypatch.setenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID", default_cmp)
    else:
        monkeypatch.delenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID", raising=False)
    monkeypatch.setenv("PAISA_EXPLAINABILITY_ROOT", str(tmp_path / "explainability"))
    clear_artifact_repository_cache()
    explanations_router._cache.clear()
    return TestClient(app)


def test_selection_follows_results_file_without_code_changes(tmp_path, monkeypatch):
    cmp_root = tmp_path / "comparisons"
    fct_root = tmp_path / "forecasts"

    c1 = _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-first", selected_variant="M-005"
    )
    _make_sealed_forecast_pack(
        fct_root, c1, forecast_id="FCT-20261212-130000-OGDC", variant_id="M-005", algorithm="lstm", probability_up=0.63
    )

    client = _setup_env(tmp_path, monkeypatch)
    r1 = client.get("/api/v1/predictions/selected/OGDC")
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["mode"] == "forecast"
    assert b1["selected_model"]["variant_id"] == "M-005"
    assert b1["latest_data_date"] == "2026-12-11"
    assert b1["estimated_next_session_date"] == "2026-12-14"
    assert b1["estimated_next_session_date"] > b1["latest_data_date"]
    assert b1["prediction"]["class_probabilities"]["up"] == 0.63
    assert b1["actual_outcome"] is None

    # Past evaluated session returns actual outcome
    r1_past = client.get("/api/v1/predictions/selected/OGDC?target_date=2026-12-11")
    assert r1_past.status_code == 200, r1_past.text
    bp = r1_past.json()
    assert bp["mode"] == "evaluated_past_session"
    assert bp["target_date"] == "2026-12-11"
    assert bp["actual_outcome"] == {
        "actual_class": 1,
        "actual_direction": "up",
        "prediction_correct": True,
    }

    # Newer comparison where M-002 wins validation -> API switches automatically to M-002!
    c2 = _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261213-120000-OGDC-second", selected_variant="M-002"
    )
    _make_sealed_forecast_pack(
        fct_root,
        c2,
        forecast_id="FCT-20261213-130000-OGDC",
        variant_id="M-002",
        algorithm="random_forest",
        probability_up=0.58,
    )
    clear_artifact_repository_cache()
    r2 = client.get("/api/v1/predictions/selected/OGDC")
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["comparison_id"] == "CMP-20261213-120000-OGDC-second"
    assert b2["selected_model"]["variant_id"] == "M-002"
    assert b2["selected_model"]["algorithm"] == "random_forest"
    assert b2["prediction"]["class_probabilities"]["up"] == 0.58
    assert b2["local_explanation"]["explainer_method"] == "Tree SHAP"


def test_offline_tree_forecast_reproduces_stored_probability_and_forecasts_after_latest_date(
    tmp_path, monkeypatch
):
    """Parity test: offline forecast path reproduces stored probability & forecasts after latest data."""

    # 1) Build synthetic chronological price series ending on Friday 2026-12-11
    dates = pd.bdate_range(end="2026-12-11", periods=90)
    rng = np.random.default_rng(42)
    closes = 250.0 + np.cumsum(rng.normal(0.15, 2.0, size=len(dates)))
    prices = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "ticker": "OGDC",
            "open": closes * (1.0 + rng.normal(0.0, 0.003, size=len(dates))),
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": rng.integers(500_000, 3_000_000, size=len(dates)),
            "source": "pypsx_api",
        }
    )
    prices_csv = tmp_path / "prices.csv"
    prices.to_csv(prices_csv, index=False)

    featured = build_features(prices).dropna(subset=list(TECHNICAL_FEATURE_COLUMNS)).reset_index(drop=True)
    labelled = featured.dropna(subset=["target_next_day_up"]).reset_index(drop=True)

    # 2) Fit a real train-only Pipeline (SimpleImputer + StandardScaler + RandomForestClassifier)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=15, max_depth=4, random_state=7)),
        ]
    )
    pipe.fit(labelled[list(TECHNICAL_FEATURE_COLUMNS)], labelled["target_next_day_up"].astype(int))

    # Predict on the last evaluated row (feature_date = 2026-12-10, target_date = 2026-12-11)
    eval_row = labelled.iloc[[-1]]
    stored_prob_up = float(pipe.predict_proba(eval_row[list(TECHNICAL_FEATURE_COLUMNS)])[0, 1])

    # 3) Create a verified CMP pack with M-002 winning validation and exact stored_prob_up
    cmp_root = tmp_path / "comparisons"
    cmp_dir = _rename_and_customize_pack(
        cmp_root,
        comparison_id="CMP-20261212-120000-OGDC-tree",
        selected_variant="M-002",
        prob_up_by_variant={
            "M-001": 0.44,
            "M-002": stored_prob_up,
            "M-003": 0.49,
            "M-004": 0.53,
            "M-005": 0.61,
            "M-006": 0.52,
        },
    )

    # 4) Materialize the matching training run with the saved model.joblib + manifest.json
    trn_root = tmp_path / "model_training"
    trn_dir = trn_root / "TRN-api-fixture"
    reg_id = "M-002-api-fixture-registered-model"
    model_dir = trn_dir / "models" / reg_id
    model_dir.mkdir(parents=True, exist_ok=True)
    model_bin = model_dir / "model.joblib"
    joblib.dump(pipe, model_bin)
    split_metric = {
        "accuracy": 0.5,
        "balanced_accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "matthews_corrcoef": 0.0,
        "roc_auc": 0.5,
        "brier_score": 0.25,
        "confusion_matrix": [[5, 5], [5, 5]],
        "class_distribution": {"0": 10, "1": 10},
        "observed_classes": [0, 1],
        "complete_class_coverage": True,
        "selection_eligible": True,
        "metric_warnings": [],
        "support": 20,
        "positive_label": 1,
        "average": "binary",
        "zero_division": 0,
    }
    _write_json(
        model_dir / "manifest.json",
        {
            "schema_version": "1.0",
            "model_id": reg_id,
            "algorithm": "random_forest",
            "artifact_path": f"{reg_id}/model.joblib",
            "artifact_sha256": _sha(model_bin),
            "class_mapping": {
                "estimator_classes": [0, 1],
                "probability_fields_by_class": {"0": "probability_down", "1": "probability_up"},
            },
            "code_version": "test",
            "created_at": "2026-12-11T11:40:33Z",
            "data_provenance": {
                "actual_feature_start": str(featured["date"].iloc[0]),
                "actual_feature_end": str(featured["date"].iloc[-1]),
                "corporate_actions_policy": "not_modeled",
                "dataset_sha256": _sha(prices_csv),
                "dividends_included": False,
                "included_symbols": ["OGDC"],
                "input_schema_version": "paisa-price-v0",
                "price_adjustment": "unknown",
                "provider": "pypsx_api",
                "requested_start": str(featured["date"].iloc[0]),
                "requested_end": str(featured["date"].iloc[-1]),
                "requested_symbols": ["OGDC"],
            },
            "dirty_tree": False,
            "feature_set": {
                "columns": list(TECHNICAL_FEATURE_COLUMNS),
                "feature_code_version": "test",
                "feature_set_id": "technical-daily-v1",
                "transforms": [{"fit_scope": "train_only", "name": "median_imputer", "parameters": {}}],
            },
            "library_versions": {"joblib": "1.0", "numpy": "2.0", "pandas": "2.0", "scikit-learn": "1.0"},
            "metrics": {"train": split_metric, "validation": split_metric, "test": split_metric},
            "model_configuration": {"n_estimators": 15, "max_depth": 4},
            "prediction_horizon": {"value": 1, "unit": "trading_session"},
            "random_seed": 7,
            "source_fingerprint": "a" * 40,
            "symbols": ["OGDC"],
            "target_definition": {
                "name": "target_next_day_up",
                "positive_class_condition": "close[target_date] > close[feature_date]",
                "class_labels": {"0": "down_or_flat", "1": "up"},
            },
            "training_dates": {
                "data_feature_start": str(featured["date"].iloc[0]),
                "data_feature_end": str(featured["date"].iloc[-1]),
                "train_target_start": str(featured["date"].iloc[0]),
                "train_target_end": str(featured["date"].iloc[30]),
                "validation_target_start": str(featured["date"].iloc[31]),
                "validation_target_end": str(featured["date"].iloc[45]),
                "test_target_start": str(featured["date"].iloc[46]),
                "test_target_end": str(featured["date"].iloc[-1]),
            },
        },
    )
    # Copy the exact run_manifest.json from comparison evidence so SHA-256 matches
    (trn_dir / "run_manifest.json").write_bytes(
        (cmp_dir / "evidence/source_manifests/baseline_training_run_manifest.json").read_bytes()
    )

    # 5) Run offline forecast builder (no model ID or run ID passed!)
    fct_root = tmp_path / "forecasts"
    built = build_selected_model_forecast_pack(
        comparison_run_dir=cmp_dir,
        output_root=fct_root,
        model_training_root=trn_root,
        prices_csv=prices_csv,
    )

    assert built["selected_model"]["variant_id"] == "M-002"
    assert built["latest_data_date"] == "2026-12-11"
    assert built["estimated_next_session_date"] == "2026-12-14"
    assert built["estimated_next_session_date"] > built["latest_data_date"]
    assert built["parity_check"]["passed"] is True
    assert built["parity_check"]["max_abs_diff"] <= 1e-5
    assert built["local_explanation"]["contributions"]

    # 6) Verify API serves that exact forecast pack
    client = _setup_env(tmp_path, monkeypatch)
    res = client.get("/api/v1/predictions/selected/OGDC")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["mode"] == "forecast"
    assert body["forecast_id"] == built["forecast_id"]
    assert body["prediction"]["class_probabilities"]["up"] == built["prediction"]["class_probabilities"]["up"]


def test_fail_closed_on_missing_or_tampered_forecast_pack_never_falls_back(tmp_path, monkeypatch):
    cmp_root = tmp_path / "comparisons"
    fct_root = tmp_path / "forecasts"
    cmp_dir = _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-tamper", selected_variant="M-005"
    )
    client = _setup_env(tmp_path, monkeypatch)

    # Missing forecast pack -> 409 (never falls back to v0 or past row!)
    res_missing = client.get("/api/v1/predictions/selected/OGDC")
    assert res_missing.status_code == 409

    # Valid forecast pack -> 200
    fct_dir = _make_sealed_forecast_pack(
        fct_root, cmp_dir, forecast_id="FCT-20261214-070000-OGDC", variant_id="M-005", algorithm="lstm"
    )
    assert client.get("/api/v1/predictions/selected/OGDC").status_code == 200

    # Tamper with forecast.json -> 409 fail-closed
    (fct_dir / "forecast.json").write_text(
        (fct_dir / "forecast.json").read_text(encoding="utf-8").replace("0.63", "0.99"),
        encoding="utf-8",
    )
    res_tampered = client.get("/api/v1/predictions/selected/OGDC")
    assert res_tampered.status_code == 409
    assert "integrity" in res_tampered.json()["detail"].lower()


def test_staleness_detection():
    # Monday 14 Dec -> last completed trading day is Friday 11 Dec
    fresh = compute_staleness("2026-12-11", reference_date=date(2026, 12, 14))
    assert fresh["is_data_stale"] is False
    assert fresh["data_age_trading_days"] == 0
    assert fresh["stale_data_warning"] is None

    # Thursday 10 Dec on Monday 14 Dec -> 1 trading day stale
    stale = compute_staleness("2026-12-10", reference_date=date(2026, 12, 14))
    assert stale["is_data_stale"] is True
    assert stale["data_age_trading_days"] == 1
    assert "2026-12-10" in (stale["stale_data_warning"] or "")


def test_unknown_ticker_returns_404_and_never_falls_back_to_v0(tmp_path, monkeypatch):
    cmp_root = tmp_path / "comparisons"
    _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-only", selected_variant="M-005"
    )
    client = _setup_env(tmp_path, monkeypatch)
    res = client.get("/api/v1/predictions/selected/HBL")
    assert res.status_code == 404


def test_real_lstm_forecast_pack_and_past_session_parity(monkeypatch):
    runs_root = Path("/runs")
    cmp_root = runs_root / "model_comparisons"
    fct_root = runs_root / "forecasts"
    xai_root = runs_root / "explainability"
    if not (cmp_root.is_dir() and fct_root.is_dir()):
        pytest.skip("Real verified artifacts not mounted at /runs")

    monkeypatch.setenv("PAISA_UNIFIED_COMPARISON_ROOT", str(cmp_root))
    monkeypatch.setenv("PAISA_FORECAST_ROOT", str(fct_root))
    monkeypatch.setenv("PAISA_EXPLAINABILITY_ROOT", str(xai_root))
    monkeypatch.delenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID", raising=False)
    clear_artifact_repository_cache()
    explanations_router._cache.clear()

    client = TestClient(app)

    # 1) Default endpoint serves the real M-005 LSTM next-session forecast
    r_fct = client.get("/api/v1/predictions/selected/OGDC")
    assert r_fct.status_code == 200, r_fct.text
    bf = r_fct.json()
    assert bf["mode"] == "forecast"
    assert bf["selected_model"]["variant_id"] == "M-005"
    assert bf["selected_model"]["algorithm"] == "lstm"
    assert bf["latest_data_date"] == "2026-12-11"
    assert bf["estimated_next_session_date"] == "2026-12-14"
    assert bf["estimated_next_session_date"] > bf["latest_data_date"]
    assert bf["parity_check"]["passed"] is True
    assert bf["parity_check"]["max_abs_diff"] <= 1e-5
    assert bf["local_explanation"] is not None
    assert "Expected Gradients" in bf["local_explanation"]["explainer_method"]
    assert bf["actual_outcome"] is None

    # 2) Evaluated past session returns exact offline probability + actual outcome
    r_past = client.get("/api/v1/predictions/selected/OGDC?target_date=2026-12-11")
    assert r_past.status_code == 200, r_past.text
    bp = r_past.json()
    assert bp["mode"] == "evaluated_past_session"
    assert bp["target_date"] == "2026-12-11"
    assert bp["actual_outcome"] is not None
    assert bp["actual_outcome"]["actual_class"] in (0, 1)
    assert bp["local_explanation"] is not None
    assert "Expected Gradients" in bp["local_explanation"]["explainer_method"]

@pytest.mark.parametrize("field,value", [
    ("registered_model_id", "M-005-other-registration"),
    ("training_run_id", "LSTM-other-training"),
    ("training_run_id", None),
    ("algorithm", "random_forest"),
    ("variant_id", "M-006"),
    ("selected_variant_id", "M-006"),
    ("comparison_manifest_sha256", "b" * 64),
    ("data_provider", "psx_dps"),
    ("data_provider", None),
    ("tolerance", 1.0),
    ("max_abs_diff", 0.001),
    ("stored_probability_up", 0.2),
])
def test_resealed_forecast_must_match_verified_winner(tmp_path, monkeypatch, field, value):
    cmp_dir = _rename_and_customize_pack(
        tmp_path / "comparisons", comparison_id="CMP-20261212-120000-OGDC-lineage"
    )
    folder = _make_sealed_forecast_pack(
        tmp_path / "forecasts", cmp_dir, forecast_id="FCT-20261214-070000-OGDC",
        variant_id="M-005", algorithm="lstm"
    )
    client = _setup_env(tmp_path, monkeypatch)
    url = "/api/v1/predictions/selected/OGDC"
    assert client.get(url).status_code == 200
    path = folder / "forecast.json"
    doc = json.loads(path.read_text())
    manifest_path = folder / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if field in doc["selected_model"]:
        doc["selected_model"][field] = value
    if field in doc["parity_check"]:
        doc["parity_check"][field] = value
    if field in doc:
        doc[field] = value
    if field in manifest:
        manifest[field] = value
    _write_json(path, doc)
    manifest["inventory"]["files"][0]["sha256"] = _sha(path)
    _write_json(manifest_path, manifest)
    assert client.get(url).status_code == 409
    assert client.get(url + "?target_date=2026-12-11").status_code == 200

@pytest.mark.parametrize("probability, expected", [(0.5, 0), (0.5000001, 1), (0.4999999, 0)])
def test_replay_preserves_classifier_tie_policy_before_rounding(tmp_path, monkeypatch, probability, expected):
    _rename_and_customize_pack(
        tmp_path / "comparisons", comparison_id="CMP-20261212-120000-OGDC-tie",
        prob_up_by_variant={"M-005": probability},
    )
    client = _setup_env(tmp_path, monkeypatch)
    response = client.get("/api/v1/predictions/selected/OGDC?target_date=2026-12-11")
    assert response.status_code == 200
    prediction = response.json()["prediction"]
    assert prediction["predicted_class"] == expected
    probabilities = prediction["class_probabilities"]
    assert (probabilities["up"] > probabilities["down"]) == bool(expected)
    assert prediction["confidence"] == max(probabilities.values())


def _serve_modified_forecast(tmp_path, monkeypatch, change):
    comparison = _rename_and_customize_pack(
        tmp_path / "comparisons", comparison_id="CMP-20261212-120000-OGDC-validation"
    )
    folder = _make_sealed_forecast_pack(
        tmp_path / "forecasts", comparison, forecast_id="FCT-20261214-070000-OGDC",
        variant_id="M-005", algorithm="lstm",
    )
    path = folder / "forecast.json"
    doc = json.loads(path.read_text())
    change(doc)
    _write_json(path, doc, allow_nan=True)
    manifest_path = folder / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inventory"]["files"][0]["sha256"] = _sha(path)
    _write_json(manifest_path, manifest)
    return _setup_env(tmp_path, monkeypatch).get("/api/v1/predictions/selected/OGDC")


@pytest.mark.parametrize("change", [
    {"class_probabilities": {"up": 1.1, "down": -0.1}},
    {"class_probabilities": {"up": 0.63, "down": 0.42}},
    {"class_probabilities": {"up": float("nan"), "down": 0.37}},
    {"confidence": float("inf")}, {"confidence": 0.37}, {"predicted_class": True},
    {"predicted_class": 0}, {"predicted_direction": "down"}, {"target": "other"},
    {"class_probabilities": {"up": 0.5, "down": 0.5}, "predicted_class": 0,
     "predicted_direction": "down", "confidence": 0.5},
])
def test_resealed_invalid_prediction_returns_integrity_error(tmp_path, monkeypatch, change):
    response = _serve_modified_forecast(tmp_path, monkeypatch, lambda doc: doc["prediction"].update(change))
    assert response.status_code == 409


@pytest.mark.parametrize("up", [0.0, 0.49, 0.5, 1.0])
def test_forecast_threshold_includes_half(tmp_path, monkeypatch, up):
    def change(doc):
        doc["prediction"].update(
            class_probabilities={"up": up, "down": 1 - up}, confidence=max(up, 1 - up),
            predicted_class=int(up >= 0.5), predicted_direction="up" if up >= 0.5 else "down",
        )

    response = _serve_modified_forecast(tmp_path, monkeypatch, change)
    assert response.status_code == 200
    assert response.json()["prediction"]["predicted_class"] == int(up >= 0.5)


@pytest.mark.parametrize("mutate", [
    lambda x: x.update(explainer_method="Tree SHAP"),
    lambda x: x["contributions"].pop(),
    lambda x: x["contributions"][-1].update(feature_name="unknown"),
    lambda x: x["contributions"][-1].update(feature_name="close_lag_1"),
    lambda x: x["contributions"][-1].update(feature_value=float("nan")),
    lambda x: x["contributions"][-1].update(rank=1),
    lambda x: x["top_contributions"][0].update(shap_value=100),
    lambda x: x["top_contributions"][0].update(feature_value=0),
    lambda x: x.update(expected_value=0.6, probability_up=0.73),
    lambda x: x.update(additivity_error=0.9),
    lambda x: x.update(expected_value=0.501, additivity_error=0.001),
    lambda x: x.update(expected_value=0.5001, additivity_error=0),
])
def test_invalid_attribution_only_withholds_explanation(tmp_path, monkeypatch, mutate):
    response = _serve_modified_forecast(tmp_path, monkeypatch, lambda doc: mutate(doc["local_explanation"]))
    assert response.status_code == 200
    assert response.json()["prediction"]["confidence"] == 0.63
    assert response.json()["local_explanation"] is None
    assert response.json()["explanation_unavailable_reason"]


def test_expected_gradients_residual_uses_method_tolerance(tmp_path, monkeypatch):
    def change(doc):
        doc["local_explanation"].update(expected_value=0.49993803361, additivity_error=0.00006196639)

    response = _serve_modified_forecast(tmp_path, monkeypatch, change)
    assert response.status_code == 200
    assert response.json()["local_explanation"]["additivity_error"] == 0.00006196639
