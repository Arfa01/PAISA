"""Tests for Task 7 Phase 2: worker, single-job lock, fixed allowlist, verify-then-promote, manual model promote.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from paisa.api.main import app
from paisa.control import (
    ADMIN_PASSWORD_HASH_ENV,
    ADMIN_USERNAME_ENV,
    AUTH_ENABLED_ENV,
    CONTROL_DB_ENV,
    COOKIE_SECURE_ENV,
    CSRF_HEADER_NAME,
    SECRETS_FILE_ENV,
    SECRETS_KEY_ENV,
    SESSION_SECRET_ENV,
)
from paisa.control.auth import hash_password
from paisa.control.secrets_store import EncryptedSecretsStore
from paisa.control.store import ControlStore
from paisa.control.worker import (
    JobContext,
    JobType,
    JobWorker,
    PriceSnapshotValidationError,
    latest_live_price_snapshot,
    promote_verified_pack,
    write_dated_price_snapshot,
)


@pytest.fixture()
def phase2_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    runs_root = tmp_path / "runs"
    cmp_root = runs_root / "model_comparisons"
    cmp_root.mkdir(parents=True)
    db_path = tmp_path / "control.sqlite3"
    secrets_path = tmp_path / "secrets.enc"
    password = "Phase2StrongPassword!2026"
    master_key = "phase2-master-key-at-least-32-chars-long"

    monkeypatch.setenv(CONTROL_DB_ENV, str(db_path))
    monkeypatch.setenv(SECRETS_FILE_ENV, str(secrets_path))
    monkeypatch.setenv(SECRETS_KEY_ENV, master_key)
    monkeypatch.setenv(AUTH_ENABLED_ENV, "true")
    monkeypatch.setenv(ADMIN_USERNAME_ENV, "waqas-admin")
    monkeypatch.setenv(ADMIN_PASSWORD_HASH_ENV, hash_password(password))
    monkeypatch.setenv(SESSION_SECRET_ENV, "phase2-session-secret-0123456789")
    monkeypatch.setenv(COOKIE_SECURE_ENV, "false")
    monkeypatch.setenv("PAISA_UNIFIED_COMPARISON_ROOT", str(cmp_root))

    return {
        "tmp_path": tmp_path,
        "runs_root": runs_root,
        "cmp_root": cmp_root,
        "db_path": db_path,
        "secrets_path": secrets_path,
        "master_key": master_key,
        "username": "waqas-admin",
        "password": password,
    }


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return str(resp.json()["csrf_token"])


def _make_verified_cmp_run(cmp_root: Path, run_id: str, model_id: str) -> Path:
    run_dir = cmp_root / run_id
    run_dir.mkdir(parents=True)
    summary = run_dir / "summary.json"
    summary_bytes = json.dumps({"selected_model": model_id, "val_bal_acc": 0.54}).encode("utf-8")
    summary.write_bytes(summary_bytes)
    summary_sha = hashlib.sha256(summary_bytes).hexdigest()

    manifest = {
        "status": "PASS",
        "created_at_utc": "2026-12-14T10:00:00+00:00",
        "ticker": "OGDC",
        "selected_model": {"variant_id": model_id, "algorithm": "lstm"},
        "artifact_inventory": [
            {"path": "summary.json", "sha256": summary_sha},
        ],
    }
    (run_dir / "comparison_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


def test_fixed_job_allowlist_and_single_job_lock(phase2_env: dict[str, Any]) -> None:
    client = TestClient(app)
    csrf = _login(client, phase2_env["username"], phase2_env["password"])
    headers = {CSRF_HEADER_NAME: csrf}

    # Unknown / free-form job_type must be rejected with 422
    bad = client.post("/api/v1/admin/jobs", json={"job_type": "rm -rf /"}, headers=headers)
    assert bad.status_code == 422

    # First valid job enqueues cleanly (202)
    r1 = client.post(
        "/api/v1/admin/jobs",
        json={"job_type": "refresh_prices_and_forecast", "ticker": "ogdc"},
        headers=headers,
    )
    assert r1.status_code == 202
    job1_id = r1.json()["job"]["job_id"]
    assert r1.json()["job"]["status"] == "queued"
    assert r1.json()["job"]["params"]["ticker"] == "OGDC"

    # Second concurrent job MUST be rejected with 409 Conflict
    r2 = client.post(
        "/api/v1/admin/jobs",
        json={"job_type": "refresh_news"},
        headers=headers,
    )
    assert r2.status_code == 409

    # Cancelling the queued job frees the lock
    cancel = client.post(f"/api/v1/admin/jobs/{job1_id}/cancel", headers=headers)
    assert cancel.status_code == 200
    assert cancel.json()["job"]["status"] == "cancelled"

    r3 = client.post(
        "/api/v1/admin/jobs",
        json={"job_type": "rebuild_forecast_only"},
        headers=headers,
    )
    assert r3.status_code == 202


def test_dated_price_snapshot_preserves_v0_and_validates_rows(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    v0_csv = tmp_path / "v0" / "data" / "OGDC.csv"
    v0_csv.parent.mkdir(parents=True)
    v0_original = b"date,open,high,low,close,volume\n2026-12-10,100,101,99,100.5,1000\n"
    v0_csv.write_bytes(v0_original)

    good_csv = (
        b"date,open,high,low,close,volume\n"
        b"2026-12-10,100,101,99,100.5,1000\n"
        b"2026-12-11,101,103,100,102.0,1500\n"
    )
    snap = write_dated_price_snapshot(
        runs_root=runs_root,
        job_id="JOB-20261214-120000-abcdef",
        ticker="OGDC",
        raw_csv=good_csv,
    )
    assert snap["latest_data_date"] == "2026-12-11"
    assert snap["row_count"] == 2
    assert Path(snap["path"]).is_file()
    assert Path(snap["path"] + ".sha256").is_file()
    # Frozen /v0/data CSV must remain byte-identical
    assert v0_csv.read_bytes() == v0_original

    # Non-monotonic dates rejected
    bad_order = (
        b"date,open,high,low,close,volume\n"
        b"2026-12-11,101,103,100,102.0,1500\n"
        b"2026-12-10,100,101,99,100.5,1000\n"
    )
    with pytest.raises(PriceSnapshotValidationError):
        write_dated_price_snapshot(
            runs_root=runs_root,
            job_id="JOB-20261214-120001-abcdef",
            ticker="OGDC",
            raw_csv=bad_order,
        )

    # Negative price rejected
    bad_price = b"date,open,high,low,close,volume\n2026-12-11,-5,103,100,102.0,1500\n"
    with pytest.raises(PriceSnapshotValidationError):
        write_dated_price_snapshot(
            runs_root=runs_root,
            job_id="JOB-20261214-120002-abcdef",
            ticker="OGDC",
            raw_csv=bad_price,
        )


def test_worker_verify_then_promote_and_secret_log_scrubbing(phase2_env: dict[str, Any]) -> None:
    store = ControlStore(phase2_env["db_path"])
    secrets_store = EncryptedSecretsStore(
        phase2_env["secrets_path"], master_key=phase2_env["master_key"]
    )
    secret_val = "pypsx_live_secret_value_XYZ987654"
    secrets_store.set_secrets({"pypsx_api_key": secret_val}, updated_by="waqas-admin")

    runs_root: Path = phase2_env["runs_root"]
    forecasts_root = runs_root / "forecasts"
    forecasts_root.mkdir(parents=True)
    # Seed an existing good forecast pack
    existing_good = forecasts_root / "FCT-20261213-163000-OGDC"
    existing_good.mkdir()
    (existing_good / "marker.txt").write_text("good-pack", encoding="utf-8")

    def failing_handler(ctx: JobContext) -> dict[str, Any]:
        ctx.log(f"Using key {secret_val} to build forecast...")
        staged_pack = ctx.staging_dir / "FCT-20261214-163000-OGDC"
        staged_pack.mkdir()
        (staged_pack / "marker.txt").write_text("corrupt", encoding="utf-8")

        def fail_verifier(_p: Path) -> None:
            raise ValueError("SHA-256 mismatch in staged forecast")

        promote_verified_pack(
            staged_pack_dir=staged_pack,
            target_root=forecasts_root,
            verifier=fail_verifier,
        )
        return {}

    def passing_handler(ctx: JobContext) -> dict[str, Any]:
        staged_pack = ctx.staging_dir / "FCT-20261214-170000-OGDC"
        staged_pack.mkdir()
        (staged_pack / "marker.txt").write_text("verified-pack", encoding="utf-8")
        promoted = promote_verified_pack(
            staged_pack_dir=staged_pack,
            target_root=forecasts_root,
            verifier=lambda p: (p / "marker.txt").read_text(encoding="utf-8"),
        )
        return {"forecast_id": promoted.name}

    # 1) Failing job: leaves existing good pack untouched, cleans staging, redacts secret from logs
    job_fail = store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    worker_fail = JobWorker(
        store=store,
        secrets=secrets_store,
        runs_root=runs_root,
        handlers={JobType.REFRESH_PRICES_AND_FORECAST: failing_handler},
    )
    res_fail = worker_fail.run_once()
    assert res_fail is not None
    assert res_fail["status"] == "failed"
    assert (existing_good / "marker.txt").read_text(encoding="utf-8") == "good-pack"
    assert not (forecasts_root / "FCT-20261214-163000-OGDC").exists()
    assert not (runs_root / "_staging" / job_fail["job_id"]).exists()

    logs = store.get_job_logs(job_fail["job_id"])
    joined_logs = "\n".join(entry["message"] for entry in logs)
    assert secret_val not in joined_logs
    assert "[REDACTED]" in joined_logs

    # 2) Passing job: promotes verified pack cleanly
    store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    worker_ok = JobWorker(
        store=store,
        secrets=secrets_store,
        runs_root=runs_root,
        handlers={JobType.REFRESH_PRICES_AND_FORECAST: passing_handler},
    )
    res_ok = worker_ok.run_once()
    assert res_ok is not None
    assert res_ok["status"] == "succeeded"
    assert (forecasts_root / "FCT-20261214-170000-OGDC" / "marker.txt").read_text(
        encoding="utf-8"
    ) == "verified-pack"
    # Existing good pack is preserved alongside the new pack
    assert (existing_good / "marker.txt").exists()


def test_manual_model_promote_verifies_sha256_and_queues_forecast(
    phase2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cmp_root: Path = phase2_env["cmp_root"]
    _make_verified_cmp_run(cmp_root, "CMP-20261212-123934-OGDC-pypsx", "M-005")
    _make_verified_cmp_run(cmp_root, "CMP-20261214-150000-OGDC-candidate", "M-006")
    tampered_dir = _make_verified_cmp_run(cmp_root, "CMP-20261214-160000-OGDC-tampered", "M-004")
    (tampered_dir / "summary.json").write_text('{"tampered": true}', encoding="utf-8")

    monkeypatch.setenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID", "CMP-20261212-123934-OGDC-pypsx")

    client = TestClient(app)
    csrf = _login(client, phase2_env["username"], phase2_env["password"])
    headers = {CSRF_HEADER_NAME: csrf}

    # Before manual promote: old run is active, candidate is NOT silently active
    runs_resp = client.get("/api/v1/admin/runs")
    assert runs_resp.status_code == 200
    runs_data = runs_resp.json()
    assert runs_data["active_comparison_run_id"] == "CMP-20261212-123934-OGDC-pypsx"
    by_id = {r["run_id"]: r for r in runs_data["runs"]}
    assert by_id["CMP-20261212-123934-OGDC-pypsx"]["is_active"] is True
    assert by_id["CMP-20261214-150000-OGDC-candidate"]["is_active"] is False
    assert by_id["CMP-20261214-150000-OGDC-candidate"]["verified"] is True
    assert by_id["CMP-20261214-160000-OGDC-tampered"]["verified"] is False

    # Promoting tampered candidate MUST fail closed with 409
    bad_promote = client.post(
        "/api/v1/admin/active-run",
        json={"comparison_run_id": "CMP-20261214-160000-OGDC-tampered"},
        headers=headers,
    )
    assert bad_promote.status_code == 409

    # Promoting verified candidate succeeds, updates active pointer, and queues forecast rebuild
    ok_promote = client.post(
        "/api/v1/admin/active-run",
        json={"comparison_run_id": "CMP-20261214-150000-OGDC-candidate"},
        headers=headers,
    )
    assert ok_promote.status_code == 200
    body = ok_promote.json()
    assert body["active_pointer"]["run_id"] == "CMP-20261214-150000-OGDC-candidate"
    assert body["forecast_rebuild_job"]["job_type"] == "rebuild_forecast_only"

    # Freshness endpoint now reports the manually promoted comparison run
    fresh = client.get("/api/v1/system/freshness")
    assert fresh.status_code == 200
    assert fresh.json()["active_comparison_run_id"] == "CMP-20261214-150000-OGDC-candidate"


def test_recover_stale_running_jobs_unblocks_queue(phase2_env: dict[str, Any]) -> None:
    store = ControlStore(phase2_env["db_path"])
    secrets_store = EncryptedSecretsStore(
        phase2_env["secrets_path"], master_key=phase2_env["master_key"]
    )
    job = store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    claimed = store.claim_next_queued_job()
    assert claimed is not None and claimed["status"] == "running"

    # Simulate worker crash & restart: recover_stale_jobs marks it failed and frees the lock
    worker = JobWorker(store=store, secrets=secrets_store, runs_root=phase2_env["runs_root"])
    recovered = worker.recover_stale_jobs()
    assert recovered == [job["job_id"]]
    stale = store.get_job(job["job_id"])
    assert stale is not None and stale["status"] == "failed"

    # Subsequent job enqueues cleanly without 409
    next_job = store.enqueue_job(
        job_type=JobType.REBUILD_FORECAST_ONLY.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    assert next_job["status"] == "queued"


def test_dated_price_snapshot_refuses_overwrite_and_verifies_sha256(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    csv_v1 = b"date,open,high,low,close,volume\n2026-12-11,101,103,100,102.0,1500\n"
    csv_v2 = b"date,open,high,low,close,volume\n2026-12-11,101,103,100,105.0,1500\n"

    snap = write_dated_price_snapshot(
        runs_root=runs_root,
        job_id="JOB-20261214-120000-111111",
        ticker="OGDC",
        raw_csv=csv_v1,
    )
    # Identical content is idempotent
    snap_same = write_dated_price_snapshot(
        runs_root=runs_root,
        job_id="JOB-20261214-120001-111111",
        ticker="OGDC",
        raw_csv=csv_v1,
    )
    assert snap_same["sha256"] == snap["sha256"]

    # Different digest for the same date MUST be refused
    with pytest.raises(PriceSnapshotValidationError, match="Refusing to overwrite"):
        write_dated_price_snapshot(
            runs_root=runs_root,
            job_id="JOB-20261214-120002-111111",
            ticker="OGDC",
            raw_csv=csv_v2,
        )

    # Valid snapshot passes latest_live_price_snapshot verification
    assert latest_live_price_snapshot(runs_root, "OGDC") == Path(snap["path"])

    # Tampering the snapshot CSV causes latest_live_price_snapshot to fail closed
    Path(snap["path"]).write_bytes(csv_v2)
    with pytest.raises(PriceSnapshotValidationError, match="SHA-256 mismatch"):
        latest_live_price_snapshot(runs_root, "OGDC")


def test_cancel_checked_before_promote_never_reports_cancelled_after_live(
    phase2_env: dict[str, Any],
) -> None:
    store = ControlStore(phase2_env["db_path"])
    secrets_store = EncryptedSecretsStore(
        phase2_env["secrets_path"], master_key=phase2_env["master_key"]
    )
    forecasts_root = phase2_env["runs_root"] / "forecasts"
    forecasts_root.mkdir(parents=True)

    # Case 1: cancel arrives BEFORE promote -> job is cancelled and pack is NOT promoted
    def cancel_before_promote(ctx: JobContext) -> dict[str, Any]:
        staged = ctx.staging_dir / "FCT-20261214-180000-OGDC"
        staged.mkdir()
        (staged / "ok.txt").write_text("ok", encoding="utf-8")
        store.request_cancel(ctx.job["job_id"])
        promote_verified_pack(
            staged_pack_dir=staged,
            target_root=forecasts_root,
            verifier=lambda _p: None,
            cancel_check=ctx.is_cancel_requested,
        )
        return {}

    store.enqueue_job(
        job_type=JobType.REBUILD_FORECAST_ONLY.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    worker1 = JobWorker(
        store=store,
        secrets=secrets_store,
        runs_root=phase2_env["runs_root"],
        handlers={JobType.REBUILD_FORECAST_ONLY: cancel_before_promote},
    )
    res1 = worker1.run_once()
    assert res1 is not None and res1["status"] == "cancelled"
    assert not (forecasts_root / "FCT-20261214-180000-OGDC").exists()

    # Case 2: cancel arrives AFTER promote -> pack is live so job reports succeeded
    def cancel_after_promote(ctx: JobContext) -> dict[str, Any]:
        staged = ctx.staging_dir / "FCT-20261214-180500-OGDC"
        staged.mkdir()
        (staged / "ok.txt").write_text("live", encoding="utf-8")
        promoted = promote_verified_pack(
            staged_pack_dir=staged,
            target_root=forecasts_root,
            verifier=lambda _p: None,
            cancel_check=ctx.is_cancel_requested,
        )
        store.request_cancel(ctx.job["job_id"])
        return {"forecast_id": promoted.name}

    store.enqueue_job(
        job_type=JobType.REBUILD_FORECAST_ONLY.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    worker2 = JobWorker(
        store=store,
        secrets=secrets_store,
        runs_root=phase2_env["runs_root"],
        handlers={JobType.REBUILD_FORECAST_ONLY: cancel_after_promote},
    )
    res2 = worker2.run_once()
    assert res2 is not None and res2["status"] == "succeeded"
    assert (forecasts_root / "FCT-20261214-180500-OGDC" / "ok.txt").exists()
