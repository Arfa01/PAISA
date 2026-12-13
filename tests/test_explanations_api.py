"""Read-only explanations API over verified Tree SHAP packs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from paisa.api.main import app
from paisa.api import explanations_router
from test_tree_shap_explainability import FIXTURE_RUN_ID, _build_pack


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("PAISA_EXPLAINABILITY_ROOT", str(tmp_path))
    monkeypatch.delenv("PAISA_DEFAULT_EXPLAINABILITY_RUN_ID", raising=False)
    explanations_router._cache.clear()
    return TestClient(app)


def test_explanations_serve_the_newest_verified_pack(tmp_path, monkeypatch):
    _build_pack(tmp_path)
    client = _client(tmp_path, monkeypatch)

    listing = client.get("/api/v1/explanations").json()
    assert listing["default_run_id"] == FIXTURE_RUN_ID

    detail = client.get("/api/v1/explanations/default")
    assert detail.status_code == 200
    body = detail.json()
    assert body["run_id"] == FIXTURE_RUN_ID
    assert body["integrity_status"] == "PASS"
    assert [model["model_id"] for model in body["models"]] == [
        "M-001",
        "M-002",
        "M-003",
        "M-004",
    ]
    assert len(body["target_dates"]) == body["row_count"]
    assert body["disclaimer"] == "Academic simulation; not financial advice."

    target_date = body["target_dates"][0]
    local = client.get(
        f"/api/v1/explanations/{FIXTURE_RUN_ID}/local/M-003/{target_date}"
    ).json()
    reconstructed = local["expected_value"] + sum(
        item["shap_value"] for item in local["contributions"]
    )
    assert abs(reconstructed - local["probability_up"]) < 1e-3
    assert [item["rank"] for item in local["contributions"]] == sorted(
        item["rank"] for item in local["contributions"]
    )


def test_explanations_refuse_tampered_packs_and_unknown_ids(tmp_path, monkeypatch):
    pack = _build_pack(tmp_path)
    client = _client(tmp_path, monkeypatch)

    assert client.get("/api/v1/explanations/XAI-unknown").status_code == 404
    assert (
        client.get(
            f"/api/v1/explanations/{FIXTURE_RUN_ID}/local/M-009/2026-01-01"
        ).status_code
        == 404
    )
    summary = pack / "global_feature_importance.csv"
    summary.write_text(summary.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert client.get(f"/api/v1/explanations/{FIXTURE_RUN_ID}").status_code == 409


def test_no_pack_means_no_default(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/api/v1/explanations").json()["default_run_id"] is None
    assert client.get("/api/v1/explanations/default").status_code == 404


def _build_synthetic_lstm_pack(
    output_root,
    *,
    run_id: str = "XAI-20261024-150000-OGDC-lstm-v1",
    comparison_run_id: str,
    target_dates: list[str],
    feature_dates: list[str],
    feature_columns: list[str],
):
    import hashlib
    import json
    from pathlib import Path
    import pandas as pd
    from paisa.explainability.lstm_shap import (
        ACADEMIC_DISCLAIMER,
        ARTIFACT_TYPE,
        EXPLAINER_METHOD_LABEL,
        EXPLAINER_TYPE,
        GLOBAL_IMPORTANCE_COLUMNS,
        HOLDOUT_TERM,
        LOCAL_EXPLANATION_COLUMNS,
        LSTM_LIMITATIONS,
        LSTM_MODEL_ORDER,
        SCHEMA_VERSION,
        TICKER,
    )

    pack_dir = Path(output_root) / run_id
    (pack_dir / "local_explanations").mkdir(parents=True, exist_ok=True)
    global_rows = []
    explainer_models = []
    additivity_models = []
    ranks_by_model = {}

    for m_idx, model_id in enumerate(LSTM_MODEL_ORDER):
        reg_id = f"{model_id}-synthetic-lstm-reg"
        expected_value = 0.48 + 0.01 * m_idx
        local_rows = []
        # Deterministic per-feature attributions with exact additivity
        per_feat_abs = {f: 0.0 for f in feature_columns}
        per_feat_signed = {f: 0.0 for f in feature_columns}
        per_feat_pos = {f: 0 for f in feature_columns}
        per_feat_neg = {f: 0 for f in feature_columns}

        for d_idx, (fd, td) in enumerate(zip(feature_dates, target_dates, strict=True)):
            attrs = [
                (0.005 * (len(feature_columns) - fi) / len(feature_columns))
                * (1.0 if (fi + d_idx + m_idx) % 2 == 0 else -1.0)
                for fi in range(len(feature_columns))
            ]
            prob_up = expected_value + sum(attrs)
            order = sorted(
                zip(feature_columns, attrs, strict=True),
                key=lambda item: (-abs(item[1]), item[0]),
            )
            ranks = {name: r for r, (name, _) in enumerate(order, start=1)}
            for fi, fname in enumerate(feature_columns):
                val = attrs[fi]
                per_feat_abs[fname] += abs(val)
                per_feat_signed[fname] += val
                if val > 0:
                    per_feat_pos[fname] += 1
                elif val < 0:
                    per_feat_neg[fname] += 1
                local_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "model_id": model_id,
                        "registered_model_id": reg_id,
                        "algorithm": "lstm",
                        "ticker": TICKER,
                        "feature_date": fd,
                        "target_date": td,
                        "predicted_class": 1 if prob_up >= 0.5 else 0,
                        "probability_up": repr(prob_up),
                        "probability_down": repr(1.0 - prob_up),
                        "actual_class": d_idx % 2,
                        "output_space": "probability",
                        "expected_value": repr(expected_value),
                        "direct_model_output": repr(prob_up),
                        "reconstructed_model_output": repr(prob_up),
                        "additivity_error": repr(0.0),
                        "feature_name": fname,
                        "feature_value": repr(100.0 + fi),
                        "shap_value": repr(val),
                        "absolute_contribution_rank": ranks[fname],
                        "contribution_direction": (
                            "increased_model_output" if val > 0 else "decreased_model_output"
                        ),
                    }
                )
        pd.DataFrame(local_rows, columns=list(LOCAL_EXPLANATION_COLUMNS)).to_csv(
            pack_dir / "local_explanations" / f"{model_id}.csv",
            index=False,
            lineterminator="\n",
        )
        n_days = len(target_dates)
        mean_abs = {f: per_feat_abs[f] / n_days for f in feature_columns}
        total_mean_abs = sum(mean_abs.values())
        g_order = sorted(
            [(f, mean_abs[f]) for f in feature_columns],
            key=lambda item: (-item[1], item[0]),
        )
        g_ranks = {f: r for r, (f, _) in enumerate(g_order, start=1)}
        ranks_by_model[model_id] = g_ranks
        for fname in feature_columns:
            global_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "model_id": model_id,
                    "registered_model_id": reg_id,
                    "algorithm": "lstm",
                    "feature_name": fname,
                    "feature_rank": g_ranks[fname],
                    "mean_absolute_shap_value": repr(mean_abs[fname]),
                    "signed_mean_shap_value": repr(per_feat_signed[fname] / n_days),
                    "share_of_total_absolute_attribution": repr(
                        mean_abs[fname] / total_mean_abs
                    ),
                    "positive_contribution_count": per_feat_pos[fname],
                    "negative_contribution_count": per_feat_neg[fname],
                }
            )
        explainer_models.append(
            {
                "schema_version": SCHEMA_VERSION,
                "model_id": model_id,
                "registered_model_id": reg_id,
                "algorithm": "lstm",
                "estimator_class": "KerasSequentialLSTM",
                "explainer_type": EXPLAINER_TYPE,
                "explainer_method_label": EXPLAINER_METHOD_LABEL,
                "output_space": "probability",
                "class_explained": 1,
                "sequence_length": 20,
                "feature_count": len(feature_columns),
                "row_count": n_days,
                "background_row_count": 25,
                "integration_steps": 50,
                "expected_value": expected_value,
                "additivity_tolerance": 5e-4,
            }
        )
        additivity_models.append(
            {
                "model_id": model_id,
                "registered_model_id": reg_id,
                "output_space": "probability",
                "numerical_tolerance": 5e-4,
                "maximum_absolute_error": 0.0,
                "mean_absolute_error": 0.0,
                "row_count_passing_tolerance": n_days,
                "row_count_failing_tolerance": 0,
            }
        )

    pd.DataFrame(global_rows, columns=list(GLOBAL_IMPORTANCE_COLUMNS)).to_csv(
        pack_dir / "global_feature_importance.csv", index=False, lineterminator="\n"
    )
    cross_rows = [
        {
            "feature_name": fname,
            "M_005_rank": ranks_by_model["M-005"][fname],
            "M_006_rank": ranks_by_model["M-006"][fname],
            "all_model_rank_range": abs(
                ranks_by_model["M-005"][fname] - ranks_by_model["M-006"][fname]
            ),
        }
        for fname in feature_columns
    ]
    pd.DataFrame(cross_rows).to_csv(
        pack_dir / "cross_model_feature_rankings.csv", index=False, lineterminator="\n"
    )

    def _dump(name: str, obj: object) -> None:
        (pack_dir / name).write_text(
            json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    _dump(
        "source_run_references.json",
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "sources": [
                {"role": "lstm_experiment", "run_id": "LSTM-fixture-01", "manifest_sha256": "a" * 64},
                {"role": "unified_comparison", "run_id": comparison_run_id, "manifest_sha256": "b" * 64},
                {"role": "model_training", "run_id": "TRN-fixture-01", "manifest_sha256": "c" * 64},
                {"role": "vertical_slice", "run_id": "VSL-fixture-01", "manifest_sha256": "d" * 64},
            ],
        },
    )
    _dump("explainer_contract.json", {"schema_version": SCHEMA_VERSION, "models": explainer_models})
    _dump(
        "feature_matrix_contract.json",
        {
            "schema_version": SCHEMA_VERSION,
            "ticker": TICKER,
            "holdout_terminology": HOLDOUT_TERM,
            "feature_columns": feature_columns,
            "row_count": len(target_dates),
            "feature_dates": feature_dates,
            "target_dates": target_dates,
        },
    )
    _dump(
        "additivity_report.json",
        {"schema_version": SCHEMA_VERSION, "status": "PASS", "models": additivity_models},
    )
    _dump(
        "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": ARTIFACT_TYPE,
            "run_id": run_id,
            "status": "PASS",
            "created_at": "2026-12-13T10:00:00Z",
            "ticker": TICKER,
            "holdout_terminology": HOLDOUT_TERM,
            "models": list(LSTM_MODEL_ORDER),
            "disclaimer": ACADEMIC_DISCLAIMER,
        },
    )
    _dump(
        "final_summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": ARTIFACT_TYPE,
            "run_id": run_id,
            "status": "PASS",
            "ticker": TICKER,
            "holdout_terminology": HOLDOUT_TERM,
            "row_count": len(target_dates),
            "models": list(LSTM_MODEL_ORDER),
            "shap_version": "ExpectedGradients (TF 2.21.0)",
            "limitations": LSTM_LIMITATIONS,
            "disclaimer": ACADEMIC_DISCLAIMER,
        },
    )
    files = sorted(
        p.relative_to(pack_dir).as_posix()
        for p in pack_dir.rglob("*")
        if p.is_file() and p.name != "artifact_manifest.json"
    )
    _dump(
        "artifact_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": ARTIFACT_TYPE,
            "run_id": run_id,
            "status": "PASS",
            "inventory": {
                "algorithm": "sha256",
                "root": ".",
                "excludes": ["artifact_manifest.json"],
                "files": [
                    {
                        "path": rel,
                        "sha256": hashlib.sha256((pack_dir / rel).read_bytes()).hexdigest(),
                    }
                    for rel in files
                ],
            },
            "disclaimer": ACADEMIC_DISCLAIMER,
        },
    )
    return pack_dir


def test_companion_lstm_pack_merges_all_six_models_on_same_dates(tmp_path, monkeypatch):
    import json

    tree_pack = _build_pack(tmp_path)
    tree_sources = {
        row["role"]: row["run_id"]
        for row in json.loads(
            (tree_pack / "source_run_references.json").read_text(encoding="utf-8")
        )["sources"]
    }
    tree_features = json.loads(
        (tree_pack / "feature_matrix_contract.json").read_text(encoding="utf-8")
    )
    lstm_run_id = "XAI-20261024-150000-OGDC-lstm-v1"
    lstm_pack = _build_synthetic_lstm_pack(
        tmp_path,
        run_id=lstm_run_id,
        comparison_run_id=tree_sources["unified_comparison"],
        target_dates=tree_features["target_dates"],
        feature_dates=tree_features["feature_dates"],
        feature_columns=tree_features["models"][0]["ordered_feature_columns"],
    )

    client = _client(tmp_path, monkeypatch)
    detail = client.get("/api/v1/explanations/default")
    assert detail.status_code == 200
    body = detail.json()
    assert body["run_id"] == FIXTURE_RUN_ID
    assert body["companion_lstm_run_id"] == lstm_run_id
    assert [m["model_id"] for m in body["models"]] == [
        "M-001",
        "M-002",
        "M-003",
        "M-004",
        "M-005",
        "M-006",
    ]
    assert body["models"][4]["algorithm"] == "lstm"
    assert body["models"][4]["explainer_method"] == "Expected Gradients (LSTM)"
    assert set(body["cross_model"][0]["ranks"].keys()) == {
        "M-001",
        "M-002",
        "M-003",
        "M-004",
        "M-005",
        "M-006",
    }

    target_date = body["target_dates"][0]
    m5_local = client.get(
        f"/api/v1/explanations/{FIXTURE_RUN_ID}/local/M-005/{target_date}"
    )
    assert m5_local.status_code == 200
    m5_payload = m5_local.json()
    assert m5_payload["model_id"] == "M-005"
    assert m5_payload["algorithm"] == "lstm"
    assert m5_payload["source_pack_run_id"] == lstm_run_id
    reconstructed = m5_payload["expected_value"] + sum(
        item["shap_value"] for item in m5_payload["contributions"]
    )
    assert abs(reconstructed - m5_payload["probability_up"]) < 1e-4

    # Direct query of the standalone LSTM pack also works and rejects tampering.
    direct = client.get(f"/api/v1/explanations/{lstm_run_id}")
    assert direct.status_code == 200
    assert [m["model_id"] for m in direct.json()["models"]] == ["M-005", "M-006"]

    (lstm_pack / "global_feature_importance.csv").write_text("tampered\n", encoding="utf-8")
    explanations_router._cache.clear()
    assert client.get(f"/api/v1/explanations/{lstm_run_id}").status_code == 409


def test_lstm_pack_with_different_comparison_is_not_merged(tmp_path, monkeypatch):
    import json

    tree_pack = _build_pack(tmp_path)
    tree_features = json.loads(
        (tree_pack / "feature_matrix_contract.json").read_text(encoding="utf-8")
    )
    _build_synthetic_lstm_pack(
        tmp_path,
        run_id="XAI-20261024-160000-OGDC-lstm-v1",
        comparison_run_id="CMP-DIFFERENT-WINDOW",
        target_dates=tree_features["target_dates"],
        feature_dates=tree_features["feature_dates"],
        feature_columns=tree_features["models"][0]["ordered_feature_columns"],
    )

    client = _client(tmp_path, monkeypatch)
    body = client.get("/api/v1/explanations/default").json()
    assert body["companion_lstm_run_id"] is None
    assert [m["model_id"] for m in body["models"]] == ["M-001", "M-002", "M-003", "M-004"]
