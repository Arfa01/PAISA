"""API & integrity tests for Task 6 experiment comparison packs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from paisa.api import experiment_comparisons_router as router_mod
from paisa.api.main import app
from paisa.experiments.results_pack import (
    PACK_ARTIFACT_TYPE,
    PACK_SCHEMA_VERSION,
    verify_experiment_comparison_pack,
)


def _write_synthetic_pack(
    root: Path,
    *,
    run_id: str = "EXP-20261213-220000-test-v1",
    stocks: list[dict] | None = None,
    arms: list[dict] | None = None,
) -> Path:
    pack_dir = root / run_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    stock_list = stocks or [
        {"id": "OGDC", "label": "OGDC (single-stock)", "open_price_verified": True},
        {"id": "HBL", "label": "HBL (new stock)", "open_price_verified": False},
    ]
    arm_list = arms or [
        {"id": "price_only", "label": "A · Price only"},
        {"id": "price_plus_custom", "label": "F · Custom new arm"},
    ]

    records = []
    for st in stock_list:
        for arm in arm_list:
            records.append(
                {
                    "stock": st["id"],
                    "model_id": "M-001",
                    "arm": arm["id"],
                    "label": "close_to_close",
                    "test_period": "walk_forward_all",
                    "is_repeated_evaluation": False,
                    "open_price_verified": st["open_price_verified"],
                    "open_price_note": "Verified" if st["open_price_verified"] else "Not cross-checked",
                    "rows": 250,
                    "date_start": "2022-01-03",
                    "date_end": "2022-12-30",
                    "balanced_accuracy": 0.50 if arm["id"] == "price_only" else 0.52,
                    "mcc": 0.0 if arm["id"] == "price_only" else 0.04,
                    "accuracy": 0.50 if arm["id"] == "price_only" else 0.52,
                    "f1": 0.50,
                    "pred_up_rate": 0.50,
                    "actual_up_rate": 0.50,
                    "baselines": {
                        "majority_class_bal_acc": 0.50,
                        "majority_class_acc": 0.51,
                        "prev_dir_bal_acc": 0.5145,
                        "prev_dir_mcc": 0.029,
                        "prev_dir_acc": 0.5145,
                        "buy_and_hold_return": 0.25,
                    },
                    "bootstrap_vs_price_only": None
                    if arm["id"] == "price_only"
                    else {
                        "diff_bal_acc": 0.02,
                        "ci_95_low": -0.01,
                        "ci_95_high": 0.05,
                        "p_value": 0.12,
                        "significant_05": False,
                        "block_size_days": 10,
                        "n_boot": 1000,
                    },
                    "bootstrap_vs_macro": None,
                    "portfolio_result": None,
                }
            )

    run_manifest = {
        "schema_version": PACK_SCHEMA_VERSION,
        "artifact_type": PACK_ARTIFACT_TYPE,
        "run_id": run_id,
        "status": "PASS",
        "created_at_utc": "2026-12-13T17:00:00+00:00",
        "record_count": len(records),
        "timing_policy": "Strict pre-open 08:00 PKT cutoff",
        "significance_policy": "Date-block bootstrap only",
        "dimensions": {
            "stocks": stock_list,
            "models": [{"id": "M-001", "label": "M-001 · Random Forest"}],
            "arms": arm_list,
            "labels": [{"id": "close_to_close", "label": "Close-to-close (primary)"}],
            "test_periods": [
                {
                    "id": "walk_forward_all",
                    "label": "All walk-forward (2022–2026)",
                    "is_repeated_evaluation": False,
                }
            ],
        },
        "source_provenance": {},
        "limitations": ["Academic simulation; not financial advice."],
        "disclaimer": "Academic simulation; not financial advice.",
    }
    metrics_table = {
        "schema_version": PACK_SCHEMA_VERSION,
        "run_id": run_id,
        "records": records,
    }

    m_bytes = (json.dumps(run_manifest, indent=2) + "\n").encode("utf-8")
    t_bytes = (json.dumps(metrics_table, indent=2) + "\n").encode("utf-8")
    (pack_dir / "run_manifest.json").write_bytes(m_bytes)
    (pack_dir / "metrics_table.json").write_bytes(t_bytes)

    art = {
        "schema_version": PACK_SCHEMA_VERSION,
        "artifact_type": PACK_ARTIFACT_TYPE,
        "run_id": run_id,
        "status": "PASS",
        "inventory": {
            "algorithm": "sha256",
            "root": ".",
            "excludes": ["artifact_manifest.json"],
            "files": [
                {"path": "metrics_table.json", "sha256": hashlib.sha256(t_bytes).hexdigest()},
                {"path": "run_manifest.json", "sha256": hashlib.sha256(m_bytes).hexdigest()},
            ],
        },
        "disclaimer": "Academic simulation; not financial advice.",
    }
    (pack_dir / "artifact_manifest.json").write_bytes((json.dumps(art, indent=2) + "\n").encode("utf-8"))
    return pack_dir


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setenv("PAISA_EXPERIMENT_COMPARISONS_ROOT", str(tmp_path))
    monkeypatch.delenv("PAISA_DEFAULT_EXPERIMENT_COMPARISON_RUN_ID", raising=False)
    router_mod._cache.clear()
    return TestClient(app)


def test_dynamic_discovery_serves_new_stocks_and_arms_without_code_changes(tmp_path, monkeypatch):
    _write_synthetic_pack(tmp_path, run_id="EXP-20261213-210000-older-v1")
    _write_synthetic_pack(tmp_path, run_id="EXP-20261213-220000-newer-v1")

    client = _client(tmp_path, monkeypatch)
    listed = client.get("/api/v1/experiment-comparisons")
    assert listed.status_code == 200
    assert listed.json()["default_run_id"] == "EXP-20261213-220000-newer-v1"
    assert len(listed.json()["runs"]) == 2

    default_res = client.get("/api/v1/experiment-comparisons/default")
    assert default_res.status_code == 200
    body = default_res.json()
    assert body["run_id"] == "EXP-20261213-220000-newer-v1"
    assert body["verification_status"] == "PASS"
    assert [s["id"] for s in body["dimensions"]["stocks"]] == ["OGDC", "HBL"]
    assert [a["id"] for a in body["dimensions"]["arms"]] == ["price_only", "price_plus_custom"]
    assert len(body["records"]) == 4


def test_tampered_pack_fails_closed_with_409(tmp_path, monkeypatch):
    run_id = "EXP-20261213-220000-tamper-v1"
    pack_dir = _write_synthetic_pack(tmp_path, run_id=run_id)
    client = _client(tmp_path, monkeypatch)

    assert client.get(f"/api/v1/experiment-comparisons/{run_id}").status_code == 200

    # Tamper with metrics_table.json (even 1 byte change)
    metrics_path = pack_dir / "metrics_table.json"
    metrics_path.write_text(metrics_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    tampered = client.get(f"/api/v1/experiment-comparisons/{run_id}")
    assert tampered.status_code == 409
    assert "SHA-256 mismatch" in tampered.json()["detail"]


def test_invalid_and_missing_run_ids_fail_safely(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/api/v1/experiment-comparisons/default").status_code == 404
    assert client.get("/api/v1/experiment-comparisons/EXP-20261213-999999-missing").status_code == 404
    assert client.get("/api/v1/experiment-comparisons/not-valid-id").status_code == 400


def test_extra_file_in_pack_rejected_fail_closed(tmp_path):
    pack_dir = _write_synthetic_pack(tmp_path, run_id="EXP-20261213-220000-extra-v1")
    (pack_dir / "sneaky.txt").write_text("injected", encoding="utf-8")
    with pytest.raises(Exception, match="Unexpected pack file set"):
        verify_experiment_comparison_pack(pack_dir)
