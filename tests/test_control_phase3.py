"""Tests for Task 7 Phase 3: PKT scheduler and all 5 wired job handlers.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from paisa.control.scheduler import PktScheduler
from paisa.control.secrets_store import EncryptedSecretsStore
from paisa.control.store import ControlStore
from paisa.control.worker import (
    JobContext,
    JobType,
    JobWorker,
    _default_rebuild_experiment_pack_handler,
    _default_refresh_news_handler,
    _default_refresh_prices_and_forecast_handler,
    _default_run_comparison_and_shap_handler,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_pkt_scheduler_daily_weekend_retry_news_and_monthly(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    sched = PktScheduler(store)

    # 1) Disabled by default -> no job enqueued
    assert sched.tick(now_utc=_utc(2026, 12, 14, 12, 0)) is None

    store.update_schedule(
        enabled=True,
        daily_time_pkt="16:30",
        retry_time_pkt="08:00",
        run_prices_and_forecast=True,
        run_news=True,
        monthly_retrain_enabled=True,
        updated_by="waqas-admin",
    )

    # 2) Weekend (Saturday 2026-12-12 17:00 PKT = 12:00 UTC) -> no job
    assert sched.tick(now_utc=_utc(2026, 12, 12, 12, 0)) is None

    # 3) Monday 2026-12-14 before 16:30 PKT (16:00 PKT = 11:00 UTC) -> no job
    assert sched.tick(now_utc=_utc(2026, 12, 14, 11, 0)) is None

    # 4) Monday 2026-12-14 at 16:30 PKT (11:30 UTC) -> enqueues refresh_prices_and_forecast once
    job1 = sched.tick(now_utc=_utc(2026, 12, 14, 11, 30))
    assert job1 is not None
    assert job1["job_type"] == JobType.REFRESH_PRICES_AND_FORECAST.value
    assert job1["trigger_source"] == "scheduled"

    # While job1 is active, tick returns None (single-job lock)
    assert sched.tick(now_utc=_utc(2026, 12, 14, 11, 31)) is None

    # Mark job1 failed -> next tick same day enqueues refresh_news (since run_news=True)
    store.complete_job(job1["job_id"], status="failed", error_message="pypsx timeout")
    job_news = sched.tick(now_utc=_utc(2026, 12, 14, 11, 35))
    assert job_news is not None
    assert job_news["job_type"] == JobType.REFRESH_NEWS.value
    store.complete_job(job_news["job_id"], status="succeeded")

    # No duplicate daily trigger on same day
    assert sched.tick(now_utc=_utc(2026, 12, 14, 12, 0)) is None

    # 5) Tuesday 2026-12-15 at 08:05 PKT (03:05 UTC) -> retries because job1 failed!
    retry_job = sched.tick(now_utc=_utc(2026, 12, 15, 3, 5))
    assert retry_job is not None
    assert retry_job["job_type"] == JobType.REFRESH_PRICES_AND_FORECAST.value
    assert retry_job["trigger_source"] == "scheduled_retry"
    store.complete_job(retry_job["job_id"], status="succeeded")

    # Wednesday 2026-12-16 at 08:05 PKT (03:05 UTC) -> NO retry because last job succeeded
    assert sched.tick(now_utc=_utc(2026, 12, 16, 3, 5)) is None

    # 6) First business day of month (Fri 2027-01-01 16:35 PKT = 11:35 UTC):
    # First daily prices+forecast, then news, then monthly candidate retrain
    jan_prices = sched.tick(now_utc=_utc(2027, 1, 1, 11, 35))
    assert jan_prices is not None
    assert jan_prices["job_type"] == JobType.REFRESH_PRICES_AND_FORECAST.value
    store.complete_job(jan_prices["job_id"], status="succeeded")

    jan_news = sched.tick(now_utc=_utc(2027, 1, 1, 11, 40))
    assert jan_news is not None
    assert jan_news["job_type"] == JobType.REFRESH_NEWS.value
    store.complete_job(jan_news["job_id"], status="succeeded")

    jan_retrain = sched.tick(now_utc=_utc(2027, 1, 1, 11, 45))
    assert jan_retrain is not None
    assert jan_retrain["job_type"] == JobType.RUN_COMPARISON_AND_SHAP.value
    assert jan_retrain["trigger_source"] == "scheduled_monthly"
    store.complete_job(jan_retrain["job_id"], status="succeeded")

    # Idempotent: does not re-trigger monthly retrain in the same month
    assert sched.tick(now_utc=_utc(2027, 1, 1, 12, 0)) is None


def test_all_five_job_handlers_wired_no_stubs(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    worker = JobWorker(store=store, secrets=secrets, runs_root=tmp_path / "runs")
    for jt in JobType:
        assert jt in worker.handlers
        assert "unimplemented" not in worker.handlers[jt].__name__


def test_refresh_prices_and_forecast_handler_end_to_end(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    runs_root = tmp_path / "runs"
    sample_csv = b"date,open,high,low,close,volume\n2026-12-14,150,152,149,151.5,250000\n"

    def fake_fetcher(_ctx: JobContext, _ticker: str) -> bytes:
        return sample_csv

    def fake_forecast(_ctx: JobContext) -> dict[str, Any]:
        return {"forecast_id": "FCT-20261214-163500-OGDC", "latest_data_date": "2026-12-14"}

    store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="manual",
        requested_by="waqas-admin",
        params={"ticker": "OGDC"},
    )
    worker = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=runs_root,
        handlers={
            JobType.REFRESH_PRICES_AND_FORECAST: lambda ctx: _default_refresh_prices_and_forecast_handler(
                ctx, price_fetcher=fake_fetcher, forecast_builder=fake_forecast
            )
        },
    )
    res = worker.run_once()
    assert res is not None and res["status"] == "succeeded"
    assert res["summary"]["snapshots"][0]["latest_data_date"] == "2026-12-14"
    assert res["summary"]["forecast"]["forecast_id"] == "FCT-20261214-163500-OGDC"
    assert (runs_root / "live_prices" / "OGDC" / "2026-12-14.csv").is_file()


def test_refresh_news_handler_verifies_sqlite_integrity_before_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    news_db = tmp_path / "news" / "paisa_news_scored.sqlite3"
    news_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(str(news_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT)")
    conn.execute("INSERT INTO items (title) VALUES ('original-row')")
    conn.commit()
    conn.close()
    monkeypatch.setenv("PAISA_NEWS_DB", str(news_db))

    # 1) Corrupt staged DB -> fails closed and leaves live DB untouched
    def corrupt_runner(_ctx: JobContext, staged_db: Path, _sources: dict[str, bool]) -> None:
        staged_db.write_bytes(b"NOT A VALID SQLITE DATABASE")

    store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value, trigger_source="manual", requested_by="waqas-admin"
    )
    w_bad = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=tmp_path / "runs",
        handlers={
            JobType.REFRESH_NEWS: lambda ctx: _default_refresh_news_handler(
                ctx, runner=corrupt_runner
            )
        },
    )
    res_bad = w_bad.run_once()
    assert res_bad is not None and res_bad["status"] == "failed"

    conn = sqlite3.connect(str(news_db))
    assert conn.execute("SELECT title FROM items").fetchall() == [("original-row",)]
    conn.close()

    # 2) Valid staged DB -> passes integrity check and atomically replaces live DB
    def valid_runner(_ctx: JobContext, staged_db: Path, sources: dict[str, bool]) -> None:
        assert sources["dawn_rss"] is False
        c = sqlite3.connect(str(staged_db))
        c.execute("INSERT INTO items (title) VALUES ('fresh-gdelt-row')")
        c.commit()
        c.close()

    store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value, trigger_source="manual", requested_by="waqas-admin"
    )
    w_ok = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=tmp_path / "runs",
        handlers={
            JobType.REFRESH_NEWS: lambda ctx: _default_refresh_news_handler(
                ctx, runner=valid_runner
            )
        },
    )
    res_ok = w_ok.run_once()
    assert res_ok is not None and res_ok["status"] == "succeeded"

    conn = sqlite3.connect(str(news_db))
    titles = [row[0] for row in conn.execute("SELECT title FROM items ORDER BY id").fetchall()]
    conn.close()
    assert titles == ["original-row", "fresh-gdelt-row"]


def test_run_comparison_handler_promotes_as_unpromoted_candidate(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    runs_root = tmp_path / "runs"

    def fake_cmp_runner(_ctx: JobContext, staged_cmp_root: Path) -> Path:
        run_dir = staged_cmp_root / "CMP-20261214-200000-OGDC-monthly"
        run_dir.mkdir(parents=True)
        payload = b'{"selected_model": "M-006"}'
        (run_dir / "summary.json").write_bytes(payload)
        manifest = {
            "status": "PASS",
            "created_at_utc": "2026-12-14T20:00:00+00:00",
            "ticker": "OGDC",
            "selected_model": {"variant_id": "M-006", "algorithm": "lstm"},
            "artifact_inventory": [
                {"path": "summary.json", "sha256": hashlib.sha256(payload).hexdigest()}
            ],
        }
        (run_dir / "comparison_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return run_dir

    store.enqueue_job(
        job_type=JobType.RUN_COMPARISON_AND_SHAP.value,
        trigger_source="scheduled_monthly",
        requested_by="scheduler",
    )
    worker = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=runs_root,
        handlers={
            JobType.RUN_COMPARISON_AND_SHAP: lambda ctx: _default_run_comparison_and_shap_handler(
                ctx, runner=fake_cmp_runner
            )
        },
    )
    res = worker.run_once()
    assert res is not None and res["status"] == "succeeded"
    assert res["summary"]["candidate_comparison_run_id"] == "CMP-20261214-200000-OGDC-monthly"
    assert res["summary"]["promoted_to_active"] is False
    # Active pointer MUST remain untouched until manual admin promotion!
    assert store.get_active_pointer("active_comparison") is None
    assert (runs_root / "model_comparisons" / "CMP-20261214-200000-OGDC-monthly").is_dir()


def test_rebuild_experiment_pack_handler_verifies_before_promote(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    runs_root = tmp_path / "runs"

    def bad_exp_builder(_ctx: JobContext, staged_exp_root: Path) -> Path:
        bad = staged_exp_root / "EXP-20261214-210000-bad"
        bad.mkdir(parents=True)
        (bad / "run_manifest.json").write_text('{"status": "FAIL"}', encoding="utf-8")
        return bad

    store.enqueue_job(
        job_type=JobType.REBUILD_EXPERIMENT_PACK.value,
        trigger_source="manual",
        requested_by="waqas-admin",
    )
    worker = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=runs_root,
        handlers={
            JobType.REBUILD_EXPERIMENT_PACK: lambda ctx: _default_rebuild_experiment_pack_handler(
                ctx, builder=bad_exp_builder
            )
        },
    )
    res = worker.run_once()
    assert res is not None and res["status"] == "failed"
    assert not (runs_root / "experiment_comparisons" / "EXP-20261214-210000-bad").exists()
