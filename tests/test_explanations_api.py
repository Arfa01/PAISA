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
