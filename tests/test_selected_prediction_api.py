"""Tests for Task 8: validation-selected model prediction + local explanation API."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from paisa.api import explanations_router
from paisa.api.artifact_repository import clear_artifact_repository_cache
from paisa.api.main import app

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_unified_comparison_api import (  # noqa: E402
    _make_comparison_pack,
    _reseal_pack,
    _write_json,
)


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

    # Update comparison_id everywhere inside authored JSONs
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

    # Switch validation winner cleanly by swapping confusion-matrix-consistent metrics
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

    # Also update lstm_validation_preferred_model to match the better of M-005/M-006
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

    # Rebuild validation_model_selection & lstm_validation_preference preserving exact schema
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
        p_down = round(1.0 - p_up, 6)
        pred_cls = 1 if p_up >= 0.5 else 0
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

    # Reseal source manifests + source_roots.json + manifest.json so integrity checks pass
    import hashlib

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    src_roots = json.loads((pack_dir / "source_roots.json").read_text(encoding="utf-8"))

    # Update baseline_training_run_manifest.json (M-001..M-004 predictions)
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

    # Propagate new baseline_training hash into baseline_vertical_manifest_certificate.json if referenced
    vsl_cert_path = pack_dir / "evidence/source_manifests/baseline_vertical_manifest_certificate.json"
    vsl_text = vsl_cert_path.read_text(encoding="utf-8")
    if old_trn_sha in vsl_text:
        vsl_cert_path.write_text(vsl_text.replace(old_trn_sha, new_trn_sha), encoding="utf-8")

    # Update lstm_artifact_manifest.json (M-005..M-006 predictions) + lstm_run_manifest.json
    lstm_art_path = pack_dir / "evidence/source_manifests/lstm_artifact_manifest.json"
    lstm_art = json.loads(lstm_art_path.read_text(encoding="utf-8"))
    for entry in lstm_art.get("files", []):
        rel = entry.get("path", "")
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
        if rel == "artifact_manifest.json":
            entry["sha256"] = new_lstm_art_sha
        elif rel.endswith("predictions_all_splits.csv"):
            for m in ("M-005", "M-006"):
                if m in rel:
                    entry["sha256"] = _sha(
                        pack_dir / f"evidence/predictions/{m}/predictions_all_splits.csv"
                    )
    _write_json(lstm_run_path, lstm_run_doc)

    # Update source_roots.json evidence_files and source root manifest hashes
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


def _setup_env(tmp_path: Path, monkeypatch, *, default_cmp: str | None = None) -> TestClient:
    monkeypatch.setenv("PAISA_UNIFIED_COMPARISON_ROOT", str(tmp_path / "comparisons"))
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
    _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-first", selected_variant="M-005"
    )

    client = _setup_env(tmp_path, monkeypatch)
    r1 = client.get("/api/v1/predictions/selected/OGDC")
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["comparison_id"] == "CMP-20261212-120000-OGDC-first"
    assert b1["selected_model"]["variant_id"] == "M-005"
    assert b1["selected_model"]["algorithm"] == "lstm"
    assert b1["prediction"]["class_probabilities"]["up"] == 0.61
    assert b1["prediction"]["predicted_direction"] == "up"
    assert b1["feature_date"] == "2026-12-10"
    assert b1["target_date"] == "2026-12-11"
    assert "majority-class-baseline" in b1["evaluation"]["validation"]["baselines"]
    assert "previous-direction-baseline" in b1["evaluation"]["shared_holdout"]["baselines"]
    assert "Academic simulation" in b1["disclaimer"]

    # Newer pack where M-002 wins validation -> API switches automatically to M-002!
    _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261213-120000-OGDC-second", selected_variant="M-002"
    )
    clear_artifact_repository_cache()
    r2 = client.get("/api/v1/predictions/selected/OGDC")
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["comparison_id"] == "CMP-20261213-120000-OGDC-second"
    assert b2["selected_model"]["variant_id"] == "M-002"
    assert b2["selected_model"]["algorithm"] == "random_forest"
    assert b2["prediction"]["class_probabilities"]["up"] == 0.58


def test_tampered_pack_fails_closed_409_never_falls_back_to_v0(tmp_path, monkeypatch):
    cmp_root = tmp_path / "comparisons"
    p1 = _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-tamper", selected_variant="M-005"
    )

    client = _setup_env(tmp_path, monkeypatch, default_cmp="CMP-20261212-120000-OGDC-tamper")
    assert client.get("/api/v1/predictions/selected/OGDC").status_code == 200

    pred_csv = p1 / "evidence" / "predictions" / "M-005" / "predictions_all_splits.csv"
    pred_csv.write_text(pred_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    clear_artifact_repository_cache()
    tampered = client.get("/api/v1/predictions/selected/OGDC")
    assert tampered.status_code == 409
    assert "baseline_random_forest" not in tampered.text


def test_unknown_ticker_returns_404_and_never_falls_back_to_v0(tmp_path, monkeypatch):
    cmp_root = tmp_path / "comparisons"
    _rename_and_customize_pack(
        cmp_root, comparison_id="CMP-20261212-120000-OGDC-only", selected_variant="M-005"
    )

    client = _setup_env(tmp_path, monkeypatch)
    res = client.get("/api/v1/predictions/selected/UNKNOWN")
    assert res.status_code == 404
    assert "baseline_random_forest" not in res.text


def test_real_cmp_pack_matches_offline_pipeline_and_attaches_expected_gradients(monkeypatch):
    """When mounted in Docker (/runs), prove API prediction == offline pipeline bit-for-bit."""

    runs_root = Path("/runs")
    cmp_dir = runs_root / "model_comparisons" / "CMP-20261212-123934-OGDC-pypsx"
    if not cmp_dir.is_dir():
        pytest.skip("Real /runs comparison pack not mounted in this environment")

    monkeypatch.setenv("PAISA_UNIFIED_COMPARISON_ROOT", str(runs_root / "model_comparisons"))
    monkeypatch.setenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID", cmp_dir.name)
    monkeypatch.setenv("PAISA_EXPLAINABILITY_ROOT", str(runs_root / "explainability"))
    clear_artifact_repository_cache()
    explanations_router._cache.clear()

    client = TestClient(app)
    res = client.get("/api/v1/predictions/selected/OGDC?target_date=2026-12-11")
    assert res.status_code == 200, res.text
    body = res.json()

    # Compare directly against offline pipeline predictions_all_splits.csv
    pred_csv = cmp_dir / "evidence" / "predictions" / "M-005" / "predictions_all_splits.csv"
    offline_rows = list(csv.DictReader(pred_csv.open("r", encoding="utf-8")))
    offline_row = next(r for r in offline_rows if r["target_date"] == "2026-12-11")

    assert body["selected_model"]["variant_id"] == "M-005"
    assert body["selected_model"]["algorithm"] == "lstm"
    assert body["feature_date"] == offline_row["feature_date"]
    assert body["target_date"] == offline_row["target_date"]
    assert body["prediction"]["predicted_class"] == int(offline_row["predicted_class"])
    assert abs(body["prediction"]["class_probabilities"]["up"] - float(offline_row["probability_up"])) < 1e-6

    # Verify Expected Gradients local explanation is attached & agrees with probability_up
    expl = body["local_explanation"]
    assert expl is not None
    assert expl["explainer_method"] == "Expected Gradients (LSTM)"
    assert abs(expl["probability_up"] - float(offline_row["probability_up"])) < 1e-4
    assert len(expl["top_contributions"]) == 8
