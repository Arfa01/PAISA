"""Authentication, freshness, and admin control-plane routes for PAISA (Task 7).

All ``/api/v1/admin/*`` endpoints fail closed when authentication is not
configured or when the caller lacks a valid session cookie and CSRF header.
Write-only secret endpoints never echo secret values back over HTTP.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from paisa.control import (
    ADMIN_PASSWORD_HASH_ENV,
    SESSION_COOKIE_NAME,
    get_control_db_path,
    get_secrets_file_path,
)
from paisa.control.auth import (
    LOGIN_RATE_LIMIT_MAX,
    LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    create_login_session,
    get_admin_username,
    get_client_ip,
    get_cookie_path,
    is_auth_configured,
    is_whole_dashboard_auth_enabled,
    require_admin_session,
    resolve_session_from_request,
    verify_password,
    verify_session_cookie,
)
from paisa.control.secrets_store import (
    ALLOWED_SECRET_KEY_SET,
    EncryptedSecretsStore,
    SecretsNotConfiguredError,
    SecretsStoreError,
)
from paisa.control.store import ControlStore, JobAlreadyActiveError
from paisa.control.worker import JobType, sanitize_public_message
from paisa.experiments.sentiment_experiment import ACADEMIC_DISCLAIMER

router = APIRouter(prefix="/api/v1", tags=["control-v1"])

_TICKER_RE = re.compile(r"^[A-Z0-9]{2,12}$")
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_CMP_ID_RE = re.compile(r"^CMP-[A-Za-z0-9._-]{4,80}$")
_JOB_ID_RE = re.compile(r"^JOB-\d{8}-\d{6}-[0-9a-f]{6}$")


def _store() -> ControlStore:
    return ControlStore(get_control_db_path())


def _secrets_store() -> EncryptedSecretsStore:
    return EncryptedSecretsStore(get_secrets_file_path())


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SettingsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stocks: list[str] | None = None
    news_sources: dict[str, bool] | None = None
    stale_threshold_trading_days: int | None = Field(default=None, ge=1, le=30)

    @field_validator("stocks")
    @classmethod
    def _validate_stocks(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            sym = item.strip().upper()
            if not _TICKER_RE.fullmatch(sym):
                raise ValueError(f"Invalid PSX ticker symbol: {item!r}")
            if sym not in seen:
                seen.add(sym)
                cleaned.append(sym)
        if not cleaned:
            raise ValueError("At least one stock ticker must be configured.")
        return cleaned

    @field_validator("news_sources")
    @classmethod
    def _validate_news_sources(cls, value: dict[str, bool] | None) -> dict[str, bool] | None:
        if value is None:
            return None
        allowed = {"gdelt", "dawn_rss"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown news source(s): {sorted(unknown)}")
        return {k: bool(v) for k, v in value.items()}


class ScheduleUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    daily_time_pkt: str
    retry_time_pkt: str = "08:00"
    run_prices_and_forecast: bool = True
    run_news: bool = True
    quarterly_retrain_enabled: bool = False

    @field_validator("daily_time_pkt", "retry_time_pkt")
    @classmethod
    def _validate_hhmm(cls, value: str) -> str:
        cleaned = value.strip()
        if not _HHMM_RE.fullmatch(cleaned):
            raise ValueError("Time must be in 24-hour HH:MM format (e.g. '16:30').")
        return cleaned


class SecretsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    secrets: dict[str, str] = Field(min_length=1)

    @field_validator("secrets")
    @classmethod
    def _validate_secret_keys(cls, value: dict[str, str]) -> dict[str, str]:
        unknown = set(value) - ALLOWED_SECRET_KEY_SET
        if unknown:
            raise ValueError(f"Unsupported secret key(s): {sorted(unknown)}")
        for k, v in value.items():
            if not v.strip() or any(ord(ch) < 32 for ch in v):
                raise ValueError(f"Secret '{k}' must be a non-empty printable string.")
        return value


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_type: JobType
    ticker: str | None = None

    @field_validator("ticker")
    @classmethod
    def _validate_ticker(cls, value: str | None) -> str | None:
        if value is None:
            return None
        sym = value.strip().upper()
        if not _TICKER_RE.fullmatch(sym):
            raise ValueError(f"Invalid PSX ticker symbol: {value!r}")
        return sym


class PromoteRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_run_id: str = Field(min_length=8, max_length=96)
    enqueue_forecast_rebuild: bool = True

    @field_validator("comparison_run_id")
    @classmethod
    def _validate_cmp_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _CMP_ID_RE.fullmatch(cleaned):
            raise ValueError("Invalid comparison run identifier.")
        return cleaned


# ---- Authentication endpoints ----


@router.get("/auth/session")
def get_auth_session(request: Request) -> dict[str, Any]:
    auth_enabled = is_whole_dashboard_auth_enabled()
    configured = is_auth_configured()
    if not configured:
        return {
            "auth_enabled": auth_enabled,
            "auth_configured": False,
            "authenticated": False,
            "username": None,
            "csrf_token": None,
            "disclaimer": ACADEMIC_DISCLAIMER,
        }
    store = _store()
    session = resolve_session_from_request(request, store)
    if session is None:
        return {
            "auth_enabled": auth_enabled,
            "auth_configured": True,
            "authenticated": False,
            "username": None,
            "csrf_token": None,
            "disclaimer": ACADEMIC_DISCLAIMER,
        }
    return {
        "auth_enabled": auth_enabled,
        "auth_configured": True,
        "authenticated": True,
        "username": session["username"],
        "csrf_token": session["csrf_token"],
        "expires_at_utc": session["expires_at_utc"],
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.post("/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    if not is_auth_configured():
        raise HTTPException(
            status_code=503,
            detail="Admin authentication is not configured on this server.",
        )
    store = _store()
    client_ip = get_client_ip(request)
    bucket = f"login:{client_ip}"
    allowed, retry_after = store.check_and_increment_rate_limit(
        bucket_key=bucket,
        max_attempts=LOGIN_RATE_LIMIT_MAX,
        window_seconds=LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        store.record_audit(
            username=payload.username,
            action="auth.login",
            outcome="rate_limited",
            client_ip=client_ip,
        )
        raise HTTPException(
            status_code=429,
            detail="Too many failed sign-in attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    expected_user = get_admin_username()
    stored_hash = os.getenv(ADMIN_PASSWORD_HASH_ENV, "").strip()
    user_ok = hmac.compare_digest(payload.username.strip(), expected_user)
    pw_ok = verify_password(payload.password, stored_hash)
    if not (user_ok and pw_ok):
        store.record_audit(
            username=payload.username.strip(),
            action="auth.login",
            outcome="invalid_credentials",
            client_ip=client_ip,
        )
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    store.reset_rate_limit(bucket)
    session_info = create_login_session(store=store, username=expected_user, response=response)
    store.record_audit(
        username=expected_user,
        action="auth.login",
        outcome="success",
        client_ip=client_ip,
    )
    return {**session_info, "disclaimer": ACADEMIC_DISCLAIMER}


@router.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, Any]:
    store = _store()
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    session_id = verify_session_cookie(cookie_val)
    username: str | None = None
    if session_id is not None:
        session = store.get_active_session(session_id)
        if session is not None:
            username = session["username"]
        store.revoke_session(session_id)
        store.record_audit(
            username=username,
            action="auth.logout",
            outcome="success",
            client_ip=get_client_ip(request),
        )
    response.delete_cookie(key=SESSION_COOKIE_NAME, path=get_cookie_path())
    return {"authenticated": False, "disclaimer": ACADEMIC_DISCLAIMER}


# ---- System freshness (read-only; protected by whole-dashboard auth when enabled) ----


_ISO_DATE_CSV_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.csv$")


def _newest_pack_name(root_env: str, prefix: str) -> str | None:
    raw = os.getenv(root_env)
    if not raw:
        return None
    root = Path(raw)
    if not root.is_dir():
        return None
    names = sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and not child.is_symlink() and child.name.startswith(prefix)
    )
    return names[-1] if names else None


def _read_latest_forecast_fields(forecast_pack_id: str | None) -> tuple[str | None, str | None]:
    raw_root = os.getenv("PAISA_FORECAST_ROOT")
    if not raw_root or not forecast_pack_id:
        return None, None
    forecast_file = Path(raw_root) / forecast_pack_id / "forecast.json"
    if forecast_file.is_symlink() or not forecast_file.is_file():
        return None, None
    try:
        payload = json.loads(forecast_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    latest_data_date = payload.get("latest_data_date")
    generated_at = payload.get("generated_at")
    return (
        latest_data_date.strip() if isinstance(latest_data_date, str) and latest_data_date.strip() else None,
        generated_at.strip() if isinstance(generated_at, str) and generated_at.strip() else None,
    )


def _latest_live_price_date() -> str | None:
    raw_root = os.getenv("PAISA_FORECAST_ROOT")
    if not raw_root:
        return None
    live_root = Path(raw_root).parent / "live_prices"
    if live_root.is_symlink() or not live_root.is_dir():
        return None
    dates: list[str] = []
    try:
        for ticker_dir in live_root.iterdir():
            if ticker_dir.is_symlink() or not ticker_dir.is_dir():
                continue
            for item in ticker_dir.iterdir():
                if item.is_symlink() or not item.is_file():
                    continue
                match = _ISO_DATE_CSV_PATTERN.match(item.name)
                if match:
                    dates.append(match.group(1))
    except OSError:
        return None
    return max(dates) if dates else None


def _latest_news_refresh(jobs: list[dict[str, Any]]) -> str | None:
    raw_db = os.getenv("PAISA_NEWS_DB")
    if raw_db:
        db_path = Path(raw_db)
        if not db_path.is_symlink() and db_path.is_file():
            try:
                conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
                try:
                    row = conn.execute(
                        "SELECT MAX(COALESCE(completed_at, started_at)) "
                        "FROM ingestion_runs WHERE status IN ('PASS', 'PARTIAL')"
                    ).fetchone()
                finally:
                    conn.close()
                if row and isinstance(row[0], str) and row[0].strip():
                    return row[0].strip()
            except sqlite3.Error:
                pass
    for job in jobs:
        if job.get("status") == "succeeded" and job.get("job_type") == "refresh_news":
            finished = job.get("finished_at_utc") or job.get("created_at_utc")
            if isinstance(finished, str) and finished.strip():
                return finished.strip()
    return None


def _last_successful_job(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    for job in jobs:
        if job.get("status") == "succeeded":
            return {
                "job_id": job["job_id"],
                "job_type": job["job_type"],
                "finished_at_utc": job.get("finished_at_utc"),
            }
    return None


@router.get("/system/freshness")
def get_system_freshness() -> dict[str, Any]:
    store = _store()
    active_cmp = store.get_active_pointer("active_comparison")
    schedule = store.get_schedule()
    jobs = store.list_jobs(limit=50)
    latest_forecast_id = _newest_pack_name("PAISA_FORECAST_ROOT", "FCT-")
    forecast_price_date, forecast_generated_at = _read_latest_forecast_fields(latest_forecast_id)
    return {
        "active_comparison_run_id": (
            active_cmp["run_id"]
            if active_cmp
            else os.getenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID")
            or _newest_pack_name("PAISA_UNIFIED_COMPARISON_ROOT", "CMP-")
        ),
        "latest_forecast_pack_id": latest_forecast_id,
        "latest_experiment_pack_id": _newest_pack_name(
            "PAISA_EXPERIMENT_COMPARISONS_ROOT", "EXP-"
        ),
        "schedule_enabled": schedule["enabled"],
        "daily_time_pkt": schedule["daily_time_pkt"],
        "last_price_date": _latest_live_price_date() or forecast_price_date,
        "last_forecast_time": forecast_generated_at,
        "last_news_refresh": _latest_news_refresh(jobs),
        "last_successful_job": _last_successful_job(jobs),
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


# ---- Admin settings, schedule, write-only secrets & audit log ----


@router.get("/admin/settings")
def get_admin_settings(
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    return {**_store().get_settings(), "disclaimer": ACADEMIC_DISCLAIMER}


@router.put("/admin/settings")
def update_admin_settings(
    payload: SettingsUpdateRequest,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if payload.stocks is not None:
        updates["stocks"] = payload.stocks
    if payload.news_sources is not None:
        updates["news_sources"] = payload.news_sources
    if payload.stale_threshold_trading_days is not None:
        updates["stale_threshold_trading_days"] = payload.stale_threshold_trading_days
    if not updates:
        raise HTTPException(status_code=400, detail="No setting fields provided.")

    store = _store()
    updated = store.update_settings(updates, updated_by=session["username"])
    store.record_audit(
        username=session["username"],
        action="admin.settings.update",
        target=",".join(sorted(updates)),
        outcome="success",
        client_ip=get_client_ip(request),
        detail={"updated_keys": sorted(updates)},
    )
    return {**updated, "disclaimer": ACADEMIC_DISCLAIMER}


@router.get("/admin/schedule")
def get_admin_schedule(
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    return {**_store().get_schedule(), "disclaimer": ACADEMIC_DISCLAIMER}


@router.put("/admin/schedule")
def update_admin_schedule(
    payload: ScheduleUpdateRequest,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    store = _store()
    updated = store.update_schedule(
        enabled=payload.enabled,
        daily_time_pkt=payload.daily_time_pkt,
        retry_time_pkt=payload.retry_time_pkt,
        run_prices_and_forecast=payload.run_prices_and_forecast,
        run_news=payload.run_news,
        quarterly_retrain_enabled=payload.quarterly_retrain_enabled,
        updated_by=session["username"],
    )
    store.record_audit(
        username=session["username"],
        action="admin.schedule.update",
        target="schedule_config",
        outcome="success",
        client_ip=get_client_ip(request),
        detail={
            "enabled": payload.enabled,
            "daily_time_pkt": payload.daily_time_pkt,
            "quarterly_retrain_enabled": payload.quarterly_retrain_enabled,
        },
    )
    return {**updated, "disclaimer": ACADEMIC_DISCLAIMER}


@router.get("/admin/secrets/status")
def get_admin_secrets_status(
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    try:
        items = _secrets_store().get_status()
    except SecretsStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"secrets": items, "disclaimer": ACADEMIC_DISCLAIMER}


@router.put("/admin/secrets")
def put_admin_secrets(
    payload: SecretsUpdateRequest,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    store = _store()
    try:
        status = _secrets_store().set_secrets(payload.secrets, updated_by=session["username"])
    except SecretsNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SecretsStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    store.record_audit(
        username=session["username"],
        action="admin.secrets.update",
        target=",".join(sorted(payload.secrets)),
        outcome="success",
        client_ip=get_client_ip(request),
        detail={"keys_updated": sorted(payload.secrets)},
    )
    return {"secrets": status, "disclaimer": ACADEMIC_DISCLAIMER}


@router.get("/admin/audit")
def get_admin_audit(
    limit: int = Query(default=50, ge=1, le=200),
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    entries = _store().list_audit_log(limit=limit)
    return {"total": len(entries), "entries": entries, "disclaimer": ACADEMIC_DISCLAIMER}


# ---- Phase 2: Admin job queue (fixed allowlist, single-job lock) ----


@router.get("/admin/jobs")
def list_admin_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    jobs = _store().list_jobs(limit=limit)
    for job in jobs:
        if isinstance(job.get("error_message"), str):
            job["error_message"] = sanitize_public_message(job["error_message"])
    return {
        "total": len(jobs),
        "allowed_job_types": [item.value for item in JobType],
        "jobs": jobs,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.post("/admin/jobs", status_code=202)
def create_admin_job(
    payload: JobCreateRequest,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    store = _store()
    params: dict[str, Any] = {}
    if payload.ticker is not None:
        params["ticker"] = payload.ticker
    try:
        job = store.enqueue_job(
            job_type=payload.job_type.value,
            trigger_source="manual",
            requested_by=session["username"],
            params=params,
        )
    except JobAlreadyActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    store.record_audit(
        username=session["username"],
        action="admin.jobs.enqueue",
        target=job["job_id"],
        outcome="success",
        client_ip=get_client_ip(request),
        detail={"job_type": payload.job_type.value, "params": params},
    )
    return {"job": job, "disclaimer": ACADEMIC_DISCLAIMER}


@router.get("/admin/jobs/{job_id}")
def get_admin_job(
    job_id: str,
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    job = _store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"job": job, "disclaimer": ACADEMIC_DISCLAIMER}


@router.get("/admin/jobs/{job_id}/logs")
def get_admin_job_logs(
    job_id: str,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    store = _store()
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    logs = store.get_job_logs(job_id, after_seq=after_seq, limit=limit)
    return {
        "job_id": job_id,
        "status": job["status"],
        "entries": logs,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.post("/admin/jobs/{job_id}/cancel")
def cancel_admin_job(
    job_id: str,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    store = _store()
    updated = store.request_cancel(job_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    store.record_audit(
        username=session["username"],
        action="admin.jobs.cancel",
        target=job_id,
        outcome="success",
        client_ip=get_client_ip(request),
        detail={"status": updated["status"]},
    )
    return {"job": updated, "disclaimer": ACADEMIC_DISCLAIMER}


# ---- Phase 2: Manual candidate model promotion ----


def _comparison_root() -> Path | None:
    raw = os.getenv("PAISA_UNIFIED_COMPARISON_ROOT")
    return Path(raw) if raw else None


def _verify_comparison_manifest(run_dir: Path) -> dict[str, Any]:
    """Verify SHA-256 inventory of a ``CMP-*`` directory (fail-closed)."""
    if not run_dir.is_dir() or run_dir.is_symlink():
        raise ValueError("Comparison run directory does not exist.")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = run_dir / "comparison_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("manifest.json / comparison_manifest.json missing.")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("status") not in {"PASS", "COMPLETED"}:
        raise ValueError(f"Comparison manifest status is not PASS ({manifest.get('status')!r}).")

    # Verify every file listed in inventory / artifact_inventory / files
    inventory = manifest.get("inventory") or manifest.get("artifact_inventory") or manifest.get("files") or []
    if isinstance(inventory, dict) and "files" in inventory:
        inventory = inventory["files"]
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("Comparison manifest is missing SHA-256 artifact inventory.")
    for item in inventory:
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            raise ValueError("Malformed inventory entry in comparison manifest.")
        rel = Path(str(item["path"]))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe relative path in inventory: {rel}")
        target = run_dir / rel
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"Missing inventoried file: {rel}")
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != str(item["sha256"]):
            raise ValueError(f"SHA-256 mismatch for {rel}")

    # Extract optional comparison metrics for side-by-side Promote review vs previous-day baseline
    val_bal_acc: float | None = None
    holdout_bal_acc: float | None = None
    prev_day_baseline_bal_acc: float | None = None
    holdout_window: str | None = None
    for summary_name in ("final_summary.json", "comparison_summary.json", "summary.json"):
        summary_file = run_dir / summary_name
        if summary_file.is_file() and not summary_file.is_symlink():
            try:
                sdata = json.loads(summary_file.read_text(encoding="utf-8"))
                if isinstance(sdata, dict):
                    val_bal_acc = sdata.get("val_bal_acc") or sdata.get("validation_balanced_accuracy")
                    holdout_bal_acc = sdata.get("holdout_bal_acc") or sdata.get("test_balanced_accuracy")
                    prev_day_baseline_bal_acc = sdata.get("prev_day_baseline_bal_acc") or sdata.get(
                        "previous_day_baseline_bal_acc"
                    )
                    holdout_window = sdata.get("holdout_window")
                    if holdout_window is None and isinstance(sdata.get("shared_project_holdout"), dict):
                        ho = sdata["shared_project_holdout"]
                        if ho.get("target_start") and ho.get("target_end"):
                            holdout_window = f"{ho['target_start']}..{ho['target_end']}"
                    if manifest.get("selected_model") is None and isinstance(sdata.get("reported_outcomes"), dict):
                        ro = sdata["reported_outcomes"]
                        if isinstance(ro.get("validation_selected_model"), dict):
                            manifest["selected_model"] = ro["validation_selected_model"]
                            if val_bal_acc is None:
                                val_bal_acc = ro["validation_selected_model"].get("validation_balanced_accuracy")
                            if holdout_bal_acc is None:
                                holdout_bal_acc = ro["validation_selected_model"].get("test_balanced_accuracy")
                    if manifest.get("ticker") is None and manifest.get("symbol") is None:
                        manifest["symbol"] = sdata.get("symbol")
            except Exception:
                pass
            break

    return {
        "run_id": run_dir.name,
        "manifest_sha256": manifest_sha256,
        "status": manifest.get("status"),
        "created_at_utc": manifest.get("created_at_utc") or manifest.get("completed_at_utc"),
        "ticker": manifest.get("ticker") or manifest.get("symbol"),
        "selected_model": manifest.get("selected_model"),
        "holdout_window": holdout_window,
        "val_balanced_accuracy": float(val_bal_acc) if isinstance(val_bal_acc, (int, float)) else None,
        "holdout_balanced_accuracy": float(holdout_bal_acc)
        if isinstance(holdout_bal_acc, (int, float))
        else None,
        "prev_day_baseline_bal_acc": float(prev_day_baseline_bal_acc)
        if isinstance(prev_day_baseline_bal_acc, (int, float))
        else None,
    }


@router.get("/admin/runs")
def list_admin_comparison_runs(
    _session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    root = _comparison_root()
    store = _store()
    active_ptr = store.get_active_pointer("active_comparison")
    active_id = (
        active_ptr["run_id"]
        if active_ptr is not None
        else os.getenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID")
    )

    runs: list[dict[str, Any]] = []
    if root is not None and root.is_dir():
        for child in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not child.is_dir() or child.is_symlink() or not _CMP_ID_RE.fullmatch(child.name):
                continue
            try:
                info = _verify_comparison_manifest(child)
                runs.append(
                    {
                        **info,
                        "verified": True,
                        "is_active": child.name == active_id,
                        "error": None,
                    }
                )
            except Exception as exc:
                runs.append(
                    {
                        "run_id": child.name,
                        "manifest_sha256": None,
                        "status": "INTEGRITY_ERROR",
                        "created_at_utc": None,
                        "ticker": None,
                        "selected_model": None,
                        "holdout_window": None,
                        "val_balanced_accuracy": None,
                        "holdout_balanced_accuracy": None,
                        "prev_day_baseline_bal_acc": None,
                        "verified": False,
                        "is_active": child.name == active_id,
                        "error": str(exc),
                    }
                )

    return {
        "active_comparison_run_id": active_id,
        "promoted_at_utc": active_ptr["promoted_at_utc"] if active_ptr else None,
        "promoted_by": active_ptr["promoted_by"] if active_ptr else None,
        "runs": runs,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.post("/admin/active-run")
def promote_active_comparison_run(
    payload: PromoteRunRequest,
    request: Request,
    session: dict[str, Any] = Depends(require_admin_session),
) -> dict[str, Any]:
    root = _comparison_root()
    if root is None or not root.is_dir():
        raise HTTPException(status_code=404, detail="Unified comparison root is not configured.")
    run_dir = root / payload.comparison_run_id
    if not run_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Comparison run '{payload.comparison_run_id}' not found.",
        )

    try:
        verified = _verify_comparison_manifest(run_dir)
    except Exception as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot promote unverified comparison run: {exc}",
        ) from exc

    store = _store()
    pointer = store.set_active_pointer(
        pointer_name="active_comparison",
        run_id=verified["run_id"],
        manifest_sha256=verified["manifest_sha256"],
        promoted_by=session["username"],
    )

    queued_job: dict[str, Any] | None = None
    if payload.enqueue_forecast_rebuild:
        try:
            queued_job = store.enqueue_job(
                job_type=JobType.REBUILD_FORECAST_ONLY.value,
                trigger_source="promote",
                requested_by=session["username"],
                params={"comparison_run_id": verified["run_id"]},
            )
        except JobAlreadyActiveError:
            queued_job = None

    store.record_audit(
        username=session["username"],
        action="admin.active_run.promote",
        target=verified["run_id"],
        outcome="success",
        client_ip=get_client_ip(request),
        detail={
            "manifest_sha256": verified["manifest_sha256"],
            "forecast_rebuild_job_id": queued_job["job_id"] if queued_job else None,
        },
    )
    return {
        "active_pointer": pointer,
        "forecast_rebuild_job": queued_job,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
