"""Tests for Task 7 Phase 1: whole-dashboard auth, SQLite WAL control store, write-only secrets.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import stat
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
    SESSION_COOKIE_NAME,
    SESSION_SECRET_ENV,
    TRUST_PROXY_ENV,
)
from paisa.control.auth import _cookie_secure, hash_password, verify_password
from paisa.control.secrets_store import EncryptedSecretsStore, SecretsStoreError
from paisa.control.store import ControlStore


@pytest.fixture()
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    db_path = tmp_path / "control.sqlite3"
    secrets_path = tmp_path / "secrets.enc"
    password = "CorrectHorseBatteryStaple!2026"
    pw_hash = hash_password(password)
    master_key = "super-secret-master-key-for-testing-32bytes"

    monkeypatch.setenv(CONTROL_DB_ENV, str(db_path))
    monkeypatch.setenv(SECRETS_FILE_ENV, str(secrets_path))
    monkeypatch.setenv(SECRETS_KEY_ENV, master_key)
    monkeypatch.setenv(AUTH_ENABLED_ENV, "true")
    monkeypatch.setenv(ADMIN_USERNAME_ENV, "waqas-admin")
    monkeypatch.setenv(ADMIN_PASSWORD_HASH_ENV, pw_hash)
    monkeypatch.setenv(SESSION_SECRET_ENV, "test-session-signing-secret-1234567890")
    monkeypatch.setenv(COOKIE_SECURE_ENV, "false")
    monkeypatch.delenv(TRUST_PROXY_ENV, raising=False)

    return {
        "db_path": db_path,
        "secrets_path": secrets_path,
        "username": "waqas-admin",
        "password": password,
        "master_key": master_key,
    }


def _login(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["authenticated"] is True
    assert data["csrf_token"]
    return str(data["csrf_token"])


def test_password_hashing_roundtrip() -> None:
    hashed = hash_password("MyStrongPassword!99")
    assert hashed.startswith("scrypt$")
    assert verify_password("MyStrongPassword!99", hashed) is True
    assert verify_password("WrongPassword!99", hashed) is False
    with pytest.raises(ValueError):
        hash_password("short")


def test_whole_dashboard_auth_gate_blocks_all_data_and_admin_routes(
    auth_env: dict[str, Any],
) -> None:
    client = TestClient(app)

    # Public routes stay reachable
    assert client.get("/health").status_code == 200
    sess = client.get("/api/v1/auth/session")
    assert sess.status_code == 200
    assert sess.json()["auth_enabled"] is True
    assert sess.json()["authenticated"] is False

    # Every dashboard data route and admin route is blocked with 401
    for path in (
        "/stocks",
        "/api/v1/experiment-comparisons",
        "/api/v1/system/freshness",
        "/api/v1/admin/settings",
        "/api/v1/admin/schedule",
        "/api/v1/admin/secrets/status",
    ):
        resp = client.get(path)
        assert resp.status_code == 401, f"Expected 401 for {path}, got {resp.status_code}"

    # After login, dashboard routes succeed
    csrf = _login(client, auth_env["username"], auth_env["password"])
    assert SESSION_COOKIE_NAME in client.cookies
    assert client.get("/api/v1/system/freshness").status_code == 200
    assert client.get("/api/v1/experiment-comparisons").status_code == 200
    assert client.get("/api/v1/admin/settings").status_code == 200

    # Mutating route without CSRF fails with 403
    no_csrf = client.put("/api/v1/admin/settings", json={"stocks": ["OGDC", "PPL"]})
    assert no_csrf.status_code == 403

    # Mutating route with wrong CSRF fails with 403
    bad_csrf = client.put(
        "/api/v1/admin/settings",
        json={"stocks": ["OGDC", "PPL"]},
        headers={CSRF_HEADER_NAME: "wrong-token"},
    )
    assert bad_csrf.status_code == 403

    # Mutating route with valid CSRF succeeds and persists
    ok = client.put(
        "/api/v1/admin/settings",
        json={"stocks": ["ogdc", "ppl", "mari"], "stale_threshold_trading_days": 3},
        headers={CSRF_HEADER_NAME: csrf},
    )
    assert ok.status_code == 200
    assert ok.json()["stocks"] == ["OGDC", "PPL", "MARI"]
    assert ok.json()["stale_threshold_trading_days"] == 3


def test_logout_revokes_session_server_side(auth_env: dict[str, Any]) -> None:
    client = TestClient(app)
    _login(client, auth_env["username"], auth_env["password"])
    saved_cookie = client.cookies.get(SESSION_COOKIE_NAME)
    assert saved_cookie is not None

    out = client.post("/api/v1/auth/logout")
    assert out.status_code == 200
    assert out.json()["authenticated"] is False

    # Replaying the revoked cookie must fail with 401
    replay_client = TestClient(app)
    replay_client.cookies.set(SESSION_COOKIE_NAME, saved_cookie)
    assert replay_client.get("/api/v1/system/freshness").status_code == 401
    assert replay_client.get("/api/v1/admin/settings").status_code == 401


def test_login_rate_limiting_returns_429(auth_env: dict[str, Any]) -> None:
    client = TestClient(app)
    for _ in range(5):
        r = client.post(
            "/api/v1/auth/login",
            json={"username": auth_env["username"], "password": "wrong-password"},
        )
        assert r.status_code == 401

    blocked = client.post(
        "/api/v1/auth/login",
        json={"username": auth_env["username"], "password": auth_env["password"]},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_admin_routes_fail_closed_when_auth_not_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CONTROL_DB_ENV, str(tmp_path / "control.sqlite3"))
    monkeypatch.delenv(ADMIN_PASSWORD_HASH_ENV, raising=False)
    monkeypatch.setenv(AUTH_ENABLED_ENV, "false")

    client = TestClient(app)
    # Read-only health still works, admin routes MUST fail closed with 503
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/admin/settings").status_code == 503
    assert client.get("/api/v1/admin/secrets/status").status_code == 503


def test_write_only_encrypted_secrets_and_redaction(auth_env: dict[str, Any]) -> None:
    client = TestClient(app)
    csrf = _login(client, auth_env["username"], auth_env["password"])

    # Initially unconfigured
    st0 = client.get("/api/v1/admin/secrets/status")
    assert st0.status_code == 200
    assert all(item["configured"] is False for item in st0.json()["secrets"])

    # Unknown key rejected with 422
    bad_key = client.put(
        "/api/v1/admin/secrets",
        json={"secrets": {"arbitrary_key": "value-123456"}},
        headers={CSRF_HEADER_NAME: csrf},
    )
    assert bad_key.status_code == 422

    # Valid write-only secret saved encrypted
    secret_val = "psx_live_super_secret_token_987654321"
    put_resp = client.put(
        "/api/v1/admin/secrets",
        json={"secrets": {"pypsx_api_key": secret_val}},
        headers={CSRF_HEADER_NAME: csrf},
    )
    assert put_resp.status_code == 200
    # Response body must NEVER contain the secret value
    assert secret_val not in put_resp.text
    status_items = {item["key_name"]: item for item in put_resp.json()["secrets"]}
    assert status_items["pypsx_api_key"]["configured"] is True
    assert status_items["pypsx_api_key"]["updated_at_utc"] is not None
    assert status_items["currencyfreaks_api_key"]["configured"] is False

    # Raw encrypted file must NOT contain plaintext secret and must be 0o600 on POSIX
    secrets_path: Path = auth_env["secrets_path"]
    raw_bytes = secrets_path.read_bytes()
    assert secret_val.encode("utf-8") not in raw_bytes
    if os.name != "nt":
        assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600

    # Worker accessor decrypts accurately and log scrubber redacts it
    store = EncryptedSecretsStore(secrets_path, master_key=auth_env["master_key"])
    assert store.get_secret_for_worker("pypsx_api_key") == secret_val
    scrubbed = store.scrub_secrets(f"Request failed with key={secret_val} on retry")
    assert secret_val not in scrubbed
    assert "[REDACTED]" in scrubbed

    # Tampered secrets file fails closed
    tampered = raw_bytes[:-3] + b"XXX"
    secrets_path.write_bytes(tampered)
    with pytest.raises(SecretsStoreError):
        store.get_secret_for_worker("pypsx_api_key")


def test_prediction_history_requires_viewer_session_and_reports_matched_rates(auth_env: dict[str, Any]) -> None:
    client = TestClient(app)
    url = "/api/v1/prediction-history?ticker=OGDC"
    assert client.get(url).status_code == 401
    _login(client, auth_env["username"], auth_env["password"])
    assert client.get(url).json()["rows"] == []

    store = ControlStore(auth_env["db_path"])
    forecast = {
        "ticker": "OGDC", "estimated_next_session_date": "2026-12-15",
        "forecast_id": "FCT-20261214-163500-OGDC", "generated_at": "2026-12-14T11:35:00Z",
        "latest_data_date": "2026-12-14", "selected_model": {"variant_id": "M-005"},
        "prediction": {"predicted_direction": "down", "class_probabilities": {"up": 0.3}},
    }
    store.record_prediction(forecast)
    store.record_prediction({**forecast, "forecast_id": "regenerated"})
    store.score_predictions("OGDC", {"2026-12-11": 150, "2026-12-14": 151.5, "2026-12-15": 151})
    response = client.get(url).json()
    assert response["scored_sessions"] == 1
    assert response["hit_rate"] == 1
    assert response["previous_day_hit_rate"] == 0
    assert [row["forecast_id"] for row in response["rows"]] == [forecast["forecast_id"]]


def test_schedule_and_audit_log_persist(auth_env: dict[str, Any]) -> None:
    client = TestClient(app)
    csrf = _login(client, auth_env["username"], auth_env["password"])

    upd = client.put(
        "/api/v1/admin/schedule",
        json={
            "enabled": True,
            "daily_time_pkt": "16:30",
            "retry_time_pkt": "08:00",
            "run_prices_and_forecast": True,
            "run_news": True,
            "quarterly_retrain_enabled": False,
        },
        headers={CSRF_HEADER_NAME: csrf},
    )
    assert upd.status_code == 200
    assert upd.json()["enabled"] is True
    assert upd.json()["daily_time_pkt"] == "16:30"

    # Re-open ControlStore fresh from disk to confirm WAL persistence
    reloaded = ControlStore(auth_env["db_path"])
    assert reloaded.get_schedule()["enabled"] is True
    assert reloaded.get_schedule()["run_news"] is True

    audit = client.get("/api/v1/admin/audit?limit=20")
    assert audit.status_code == 200
    actions = [entry["action"] for entry in audit.json()["entries"]]
    assert "auth.login" in actions
    assert "admin.schedule.update" in actions


def test_cookie_secure_fails_closed_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(COOKIE_SECURE_ENV, raising=False)
    assert _cookie_secure() is True
    monkeypatch.setenv(COOKIE_SECURE_ENV, "false")
    assert _cookie_secure() is False


def test_xff_ignored_unless_trust_proxy_enabled(
    auth_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(app)

    # Without PAISA_TRUST_PROXY, spoofing X-Forwarded-For does NOT bypass rate limit
    for i in range(5):
        r = client.post(
            "/api/v1/auth/login",
            json={"username": auth_env["username"], "password": "wrong-password"},
            headers={"X-Forwarded-For": f"198.51.100.{i + 1}"},
        )
        assert r.status_code == 401

    blocked = client.post(
        "/api/v1/auth/login",
        json={"username": auth_env["username"], "password": auth_env["password"]},
        headers={"X-Forwarded-For": "203.0.113.99"},
    )
    assert blocked.status_code == 429

    # With PAISA_TRUST_PROXY=true, rightmost hop is used (spoofed left hops cannot evade)
    monkeypatch.setenv(TRUST_PROXY_ENV, "true")
    for i in range(5):
        r = client.post(
            "/api/v1/auth/login",
            json={"username": auth_env["username"], "password": "wrong-password"},
            headers={"X-Forwarded-For": f"10.0.0.{i + 1}, 203.0.113.42"},
        )
        assert r.status_code == 401

    blocked_proxy = client.post(
        "/api/v1/auth/login",
        json={"username": auth_env["username"], "password": auth_env["password"]},
        headers={"X-Forwarded-For": "10.0.0.99, 203.0.113.42"},
    )
    assert blocked_proxy.status_code == 429


def test_rate_limit_is_atomic_under_concurrency(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "concurrent.sqlite3")

    def _attempt(_idx: int) -> bool:
        allowed, _ = store.check_and_increment_rate_limit(
            bucket_key="login:concurrent-ip",
            max_attempts=5,
            window_seconds=900,
        )
        return allowed

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_attempt, range(12)))

    assert results.count(True) == 5
    assert results.count(False) == 7


def test_system_freshness_reports_null_when_unknown_and_populated_fields(
    auth_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    import sqlite3

    runs_root = tmp_path / "runs"
    forecasts_root = runs_root / "forecasts"
    forecasts_root.mkdir(parents=True)
    news_db = tmp_path / "missing_news.sqlite3"
    monkeypatch.setenv("PAISA_FORECAST_ROOT", str(forecasts_root))
    monkeypatch.setenv("PAISA_NEWS_DB", str(news_db))

    client = TestClient(app)
    _login(client, auth_env["username"], auth_env["password"])

    # Empty state: all four new fields return null (no invented values)
    empty = client.get("/api/v1/system/freshness")
    assert empty.status_code == 200
    body_empty = empty.json()
    assert body_empty["last_price_date"] is None
    assert body_empty["last_forecast_time"] is None
    assert body_empty["last_news_refresh"] is None
    assert body_empty["last_successful_job"] is None
    assert "schedule_enabled" in body_empty
    assert "daily_time_pkt" in body_empty

    # Populate live price snapshot, forecast.json, read-only news DB, and succeeded job
    live_dir = runs_root / "live_prices" / "OGDC"
    live_dir.mkdir(parents=True)
    (live_dir / "2026-12-15.csv").write_text("date,close\n2026-12-15,150.0\n", encoding="utf-8")

    fct_dir = forecasts_root / "FCT-20261215-113500-OGDC"
    fct_dir.mkdir(parents=True)
    (fct_dir / "forecast.json").write_text(
        json.dumps(
            {
                "forecast_id": "FCT-20261215-113500-OGDC",
                "latest_data_date": "2026-12-14",
                "generated_at": "2026-12-15T11:35:00Z",
            }
        ),
        encoding="utf-8",
    )

    conn = sqlite3.connect(str(news_db))
    conn.execute(
        "CREATE TABLE ingestion_runs (run_id TEXT PRIMARY KEY, started_at TEXT, completed_at TEXT, status TEXT)"
    )
    conn.execute(
        "INSERT INTO ingestion_runs VALUES ('NEWS-1', '2026-12-15T05:48:00Z', '2026-12-15T05:52:04Z', 'PASS')"
    )
    conn.commit()
    conn.close()

    store = ControlStore(auth_env["db_path"])
    job = store.enqueue_job(
        job_type="refresh_prices_and_forecast",
        trigger_source="scheduled",
        requested_by="scheduler",
        params={"ticker": "OGDC"},
    )
    claimed = store.claim_next_queued_job()
    assert claimed is not None and claimed["job_id"] == job["job_id"]
    store.complete_job(job["job_id"], status="succeeded", summary={"ok": True})

    populated = client.get("/api/v1/system/freshness")
    assert populated.status_code == 200
    body = populated.json()
    assert body["last_price_date"] == "2026-12-15"
    assert body["last_forecast_time"] == "2026-12-15T11:35:00Z"
    assert body["last_news_refresh"] == "2026-12-15T05:52:04Z"
    assert body["last_successful_job"] is not None
    assert body["last_successful_job"]["job_id"] == job["job_id"]
    assert body["last_successful_job"]["job_type"] == "refresh_prices_and_forecast"
    assert body["last_successful_job"]["finished_at_utc"] is not None
