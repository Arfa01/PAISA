"""Tests for Task 7 Phase 3: PKT scheduler and all 5 wired job handlers.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
from typing import Any

import time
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
    build_lstm_experiments_argv,
    build_refresh_news_argv,
    build_sentiment_inference_argv,
    build_tree_shap_argv,
    build_unified_comparison_argv,
    build_vertical_slice_argv,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_pkt_scheduler_daily_weekend_retry_news_and_quarterly(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    sched = PktScheduler(store)

    defaults = store.get_schedule()
    assert defaults["enabled"] and defaults["run_prices_and_forecast"] and defaults["run_news"]
    assert not defaults["quarterly_retrain_enabled"]

    store.update_schedule(
        enabled=True,
        daily_time_pkt="16:30",
        retry_time_pkt="08:00",
        run_prices_and_forecast=True,
        run_news=True,
        quarterly_retrain_enabled=True,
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

    # 6) First business day of quarter (Fri 2027-01-01 16:35 PKT = 11:35 UTC):
    # First daily prices+forecast, then news, then quarterly candidate retrain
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
    assert jan_retrain["trigger_source"] == "scheduled_quarterly"
    store.complete_job(jan_retrain["job_id"], status="succeeded")

    # Idempotent: does not re-trigger quarterly retrain in the same quarter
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
        from paisa.experiments.selected_forecast import ARTIFACT_TYPE

        forecast_id = "FCT-20261214-163500-OGDC"
        pack = runs_root / "forecasts" / forecast_id
        pack.mkdir(parents=True)
        payload = {
            "forecast_id": forecast_id,
            "ticker": "OGDC",
            "latest_data_date": "2026-12-14",
            "data_provider": "pypsx_api",
            "estimated_next_session_date": "2026-12-15",
            "generated_at": "2026-12-14T11:35:00+00:00",
            "selected_model": {
                "variant_id": "M-005",
                "registered_model_id": "M-005-lstm-registered",
                "training_run_id": "LSTM-20261212-122616-OGDC-pypsx",
                "algorithm": "lstm",
            },
            "prediction": {
                "target": "next_trading_day_direction",
                "predicted_class": 1,
                "predicted_direction": "up",
                "confidence": 0.7,
                "class_probabilities": {"up": 0.7, "down": 0.3},
            },
            "parity_check": {
                "passed": True,
                "max_abs_diff": 0.0,
                "tolerance": 1e-5,
                "reproduced_probability_up": 0.7,
                "stored_probability_up": 0.7,
            },
        }
        (pack / "forecast.json").write_text(json.dumps(payload), encoding="utf-8")
        (pack / "artifact_manifest.json").write_text(json.dumps({
            "artifact_type": ARTIFACT_TYPE, "status": "PASS", "forecast_id": forecast_id,
            "ticker": "OGDC", "selected_variant_id": "M-005",
            "inventory": {"files": [
                {"path": "forecast.json", "sha256": hashlib.sha256((pack / "forecast.json").read_bytes()).hexdigest()},
            ]},
        }), encoding="utf-8")
        return payload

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
    assert len(store.prediction_history("OGDC")) == 1

    store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="manual", requested_by="waqas-admin", params={"ticker": "OGDC"},
    )
    holiday = worker.run_once()
    assert holiday is not None and holiday["status"] == "succeeded"
    assert holiday["summary"] == {"skipped_no_new_session": True, "latest_data_date": "2026-12-14"}
    assert len(list((runs_root / "live_prices" / "OGDC").glob("*.csv"))) == 1
    assert len(store.prediction_history("OGDC")) == 1

    store.score_predictions("OGDC", {"2026-12-11": 150, "2026-12-14": 151.5, "2026-12-15": 151})
    row = store.prediction_history("OGDC")[0]
    assert row["actual_direction"] == "down"
    assert row["prev_day_direction"] == "up"
    assert row["predicted_direction"] == "up"
    store.score_predictions("OGDC", {"2026-12-14": 151.5, "2026-12-15": 153})
    assert store.prediction_history("OGDC") == [row]


def test_legacy_schedule_migrates_without_enabling_retraining(tmp_path: Path) -> None:
    path = tmp_path / "control.sqlite3"
    store = ControlStore(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "ALTER TABLE schedule_config RENAME COLUMN quarterly_retrain_enabled TO monthly_retrain_enabled"
        )
        conn.execute("UPDATE schedule_config SET enabled=0, run_news=0, monthly_retrain_enabled=1")
    schedule = ControlStore(path).get_schedule()
    assert not schedule["enabled"] and not schedule["run_news"]
    assert not schedule["quarterly_retrain_enabled"]
    assert store.get_schedule() == schedule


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
        run_dir = staged_cmp_root / "CMP-20261214-200000-OGDC-quarterly"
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
        trigger_source="scheduled_quarterly",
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
    assert res["summary"]["candidate_comparison_run_id"] == "CMP-20261214-200000-OGDC-quarterly"
    assert res["summary"]["promoted_to_active"] is False
    # Active pointer MUST remain untouched until manual admin promotion!
    assert store.get_active_pointer("active_comparison") is None
    assert (runs_root / "model_comparisons" / "CMP-20261214-200000-OGDC-quarterly").is_dir()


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


def _load_script_module(script_path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_job_argv_builders_parse_with_real_script_argparse(tmp_path: Path) -> None:
    """Parse every generated job argv with each real script's argparse parser."""
    repo_root = Path(__file__).resolve().parents[1]

    # 1) run_news_pipeline.py
    news_mod = _load_script_module(repo_root / "scripts" / "run_news_pipeline.py", "_news_cli")
    news_argv = build_refresh_news_argv(
        repo_root=repo_root,
        provider="gdelt-doc",
        config_path=repo_root / "configs" / "news" / "gdelt_ogdc_history.example.json",
        output_dir=tmp_path / "news_out",
        database_path=tmp_path / "news.sqlite3",
        storage_root=tmp_path,
    )
    news_args = news_mod.build_parser().parse_args(news_argv[1:])
    assert news_args.provider == "gdelt-doc"
    assert news_args.database == str(tmp_path / "news.sqlite3")
    assert news_args.allow_external_storage is True

    # 2) run_ogdc_vertical_slice.py
    vsl_mod = _load_script_module(repo_root / "scripts" / "run_ogdc_vertical_slice.py", "_vsl_cli")
    vsl_argv = build_vertical_slice_argv(
        repo_root=repo_root,
        output_dir=tmp_path / "vsl",
        model_output_dir=tmp_path / "mtr",
        run_id="VSL-20261214-120000-OGDC",
    )
    vsl_args = vsl_mod.parse_args(vsl_argv[1:])
    assert vsl_args.live_provider == "pypsx-api"
    assert vsl_args.run_id == "VSL-20261214-120000-OGDC"

    # 3) run_lstm_price_only_experiments.py
    lstm_mod = _load_script_module(
        repo_root / "scripts" / "run_lstm_price_only_experiments.py", "_lstm_cli"
    )
    lstm_argv = build_lstm_experiments_argv(
        repo_root=repo_root,
        prices_csv=tmp_path / "prices.csv",
        output_dir=tmp_path / "lstm",
        run_id="LSTM-20261214-120000-OGDC",
        baseline_training_run=tmp_path / "mtr" / "MTR-1",
        baseline_vertical_slice=tmp_path / "vsl" / "VSL-1",
    )
    lstm_args = lstm_mod.parse_args(lstm_argv[1:])
    assert lstm_args.run_id == "LSTM-20261214-120000-OGDC"
    assert lstm_args.no_zip is True

    # 4) build_unified_price_model_comparison.py
    cmp_mod = _load_script_module(
        repo_root / "scripts" / "build_unified_price_model_comparison.py", "_cmp_cli"
    )
    cmp_argv = build_unified_comparison_argv(
        repo_root=repo_root,
        comparison_id="CMP-20261214-120000-OGDC",
        output_dir=tmp_path / "cmp",
        training_run=tmp_path / "mtr" / "MTR-1",
        vertical_slice=tmp_path / "vsl" / "VSL-1",
        lstm_run=tmp_path / "lstm" / "LSTM-1",
    )
    cmp_args = cmp_mod.parse_args(cmp_argv[1:])
    assert cmp_args.comparison_id == "CMP-20261214-120000-OGDC"
    assert cmp_args.no_zip is True

    # 5) run_tree_shap_explainability.py
    shap_mod = _load_script_module(
        repo_root / "scripts" / "run_tree_shap_explainability.py", "_shap_cli"
    )
    shap_argv = build_tree_shap_argv(
        repo_root=repo_root,
        model_training_run=tmp_path / "mtr" / "MTR-1",
        comparison_run=tmp_path / "cmp" / "CMP-1",
        vertical_slice_run=tmp_path / "vsl" / "VSL-1",
        output_dir=tmp_path / "xai",
        run_id="XAI-20261214-120000-OGDC",
        trusted_model_training_root=tmp_path / "mtr",
    )
    shap_args = shap_mod.parse_args(shap_argv[1:])
    assert shap_args.run_id == "XAI-20261214-120000-OGDC"
    assert shap_args.no_zip is True

    # 6) run_sentiment_inference.py (FinBERT scoring on new headlines)
    sent_mod = _load_script_module(
        repo_root / "scripts" / "run_sentiment_inference.py", "_sent_cli"
    )
    sent_argv = build_sentiment_inference_argv(
        repo_root=repo_root,
        source_run_id="NEWS-20261215-041441-a6c4ee",
        database_path=tmp_path / "news.sqlite3",
        output_dir=tmp_path / "sent_out",
        model_cache=tmp_path / "model_cache",
        storage_root=tmp_path,
        device="cpu",
    )
    sent_args = sent_mod.build_parser().parse_args(sent_argv[1:])
    assert sent_args.source_run_id == "NEWS-20261215-041441-a6c4ee"
    assert sent_args.database == str(tmp_path / "news.sqlite3")
    assert sent_args.allow_external_storage is True
    assert sent_args.allow_partial is True
    assert sent_args.device == "cpu"


def test_run_fixed_script_includes_stdout_when_stderr_is_empty(tmp_path: Path) -> None:
    from paisa.control.worker import _run_fixed_script

    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    job = store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value, trigger_source="manual", requested_by="admin"
    )
    ctx = JobContext(
        job=job,
        store=store,
        secrets=secrets,
        runs_root=tmp_path / "runs",
        staging_dir=tmp_path / "staging",
    )
    failing_script = tmp_path / "fail_stdout_only.py"
    failing_script.write_text(
        'import sys; print("{\"quality_status\": \"FAIL\", \"reason\": \"empty_window\"}"); sys.exit(1)\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="empty_window"):
        _run_fixed_script(ctx, [str(failing_script)])


def test_refresh_news_runs_finbert_only_when_new_headlines_fetched(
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
    conn.commit()
    conn.close()
    monkeypatch.setenv("PAISA_NEWS_DB", str(news_db))

    scored_calls: list[str] = []

    def runner_with_new(_ctx: JobContext, staged_db: Path, _sources: dict[str, bool]) -> tuple[str, int]:
        c = sqlite3.connect(str(staged_db))
        c.execute("INSERT INTO items (title) VALUES ('OGDC announces discovery')")
        c.commit()
        c.close()
        return ("NEWS-20261215-090000-abc123", 1)

    def runner_zero_new(_ctx: JobContext, _staged_db: Path, _sources: dict[str, bool]) -> tuple[str, int]:
        return ("NEWS-20261215-090500-def456", 0)

    def fake_finbert(_ctx: JobContext, run_id: str, _staged_db: Path) -> None:
        scored_calls.append(run_id)

    # 1) New headline fetched -> FinBERT scoring runs before atomic swap
    store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value, trigger_source="manual", requested_by="admin"
    )
    w1 = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=tmp_path / "runs",
        handlers={
            JobType.REFRESH_NEWS: lambda ctx: _default_refresh_news_handler(
                ctx, runner=runner_with_new, sentiment_runner=fake_finbert
            )
        },
    )
    res1 = w1.run_once()
    assert res1 is not None and res1["status"] == "succeeded"
    assert res1["summary"]["scored_run_ids"] == ["NEWS-20261215-090000-abc123"]
    assert scored_calls == ["NEWS-20261215-090000-abc123"]

    # 2) Zero new headlines -> FinBERT scoring skipped cleanly
    store.enqueue_job(
        job_type=JobType.REFRESH_NEWS.value, trigger_source="manual", requested_by="admin"
    )
    w2 = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=tmp_path / "runs",
        handlers={
            JobType.REFRESH_NEWS: lambda ctx: _default_refresh_news_handler(
                ctx, runner=runner_zero_new, sentiment_runner=fake_finbert
            )
        },
    )
    res2 = w2.run_once()
    assert res2 is not None and res2["status"] == "succeeded"
    assert res2["summary"]["scored_run_ids"] == []
    assert scored_calls == ["NEWS-20261215-090000-abc123"]


def test_unfinished_intraday_bar_dropped_before_1600_pkt_and_kept_after(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    secrets = EncryptedSecretsStore(
        tmp_path / "secrets.enc", master_key="phase3-master-key-at-least-32-chars"
    )
    runs_root = tmp_path / "runs"

    # Log a live forecast targeting 2026-12-14 (as_of 2026-12-11)
    store.record_prediction(
        {
            "forecast_id": "FCT-20261211-163000-OGDC",
            "ticker": "OGDC",
            "generated_at": "2026-12-11T11:30:00+00:00",
            "latest_data_date": "2026-12-11",
            "estimated_next_session_date": "2026-12-14",
            "selected_model": {"variant_id": "M-005"},
            "prediction": {
                "class_probabilities": {"up": 0.61, "down": 0.39},
                "predicted_direction": "up",
            },
        }
    )

    csv_with_intraday = (
        b"date,ticker,open,high,low,close,volume\n"
        b"2026-12-10,OGDC,148,150,147,149.0,100000\n"
        b"2026-12-11,OGDC,149,151,148,150.0,120000\n"
        b"2026-12-14,OGDC,150,152,149,151.5,50000\n"
    )

    def _make_verified_forecast(
        forecast_id: str, latest_date: str, next_date: str, prob_up: float
    ) -> dict[str, Any]:
        from paisa.experiments.selected_forecast import ARTIFACT_TYPE

        pack = runs_root / "forecasts" / forecast_id
        pack.mkdir(parents=True, exist_ok=True)
        payload = {
            "forecast_id": forecast_id,
            "ticker": "OGDC",
            "latest_data_date": latest_date,
            "estimated_next_session_date": next_date,
            "generated_at": "2026-12-14T11:30:00+00:00",
            "selected_model": {
                "variant_id": "M-005",
                "registered_model_id": "M-005-lstm-registered",
                "training_run_id": "LSTM-20261212-122616-OGDC-pypsx",
                "algorithm": "lstm",
            },
            "prediction": {
                "target": "next_trading_day_direction",
                "predicted_class": 1,
                "predicted_direction": "up",
                "confidence": prob_up,
                "class_probabilities": {"up": prob_up, "down": round(1.0 - prob_up, 6)},
            },
            "parity_check": {
                "passed": True,
                "max_abs_diff": 0.0,
                "tolerance": 1e-5,
                "reproduced_probability_up": prob_up,
                "stored_probability_up": prob_up,
            },
        }
        (pack / "forecast.json").write_text(json.dumps(payload), encoding="utf-8")
        (pack / "artifact_manifest.json").write_text(
            json.dumps(
                {
                    "artifact_type": ARTIFACT_TYPE,
                    "status": "PASS",
                    "forecast_id": forecast_id,
                    "ticker": "OGDC",
                    "selected_variant_id": "M-005",
                    "inventory": {
                        "files": [
                            {
                                "path": "forecast.json",
                                "sha256": hashlib.sha256(
                                    (pack / "forecast.json").read_bytes()
                                ).hexdigest(),
                            }
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        return payload

    # 1) At 15:00 PKT (10:00 UTC) on 2026-12-14 -> 2026-12-14 intraday bar MUST be dropped!
    store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="manual",
        requested_by="admin",
        params={"ticker": "OGDC"},
    )
    w_early = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=runs_root,
        handlers={
            JobType.REFRESH_PRICES_AND_FORECAST: lambda ctx: _default_refresh_prices_and_forecast_handler(
                ctx,
                price_fetcher=lambda _c, _t: csv_with_intraday,
                forecast_builder=lambda _c: _make_verified_forecast(
                    "FCT-20261214-100000-OGDC", "2026-12-11", "2026-12-14", 0.61
                ),
                now_utc=_utc(2026, 12, 14, 10, 0),  # 15:00 PKT
            )
        },
    )
    res_early = w_early.run_once()
    assert res_early is not None and res_early["status"] == "succeeded"
    assert res_early["summary"]["snapshots"][0]["latest_data_date"] == "2026-12-11"
    assert not (runs_root / "live_prices" / "OGDC" / "2026-12-14.csv").exists()
    hist_early = store.prediction_history("OGDC")
    assert all(row["actual_direction"] is None for row in hist_early)

    # 2) At 16:30 PKT (11:30 UTC) on 2026-12-14 -> 2026-12-14 settled bar IS kept & scored!
    store.enqueue_job(
        job_type=JobType.REFRESH_PRICES_AND_FORECAST.value,
        trigger_source="scheduled",
        requested_by="scheduler",
        params={"ticker": "OGDC"},
    )
    w_settled = JobWorker(
        store=store,
        secrets=secrets,
        runs_root=runs_root,
        handlers={
            JobType.REFRESH_PRICES_AND_FORECAST: lambda ctx: _default_refresh_prices_and_forecast_handler(
                ctx,
                price_fetcher=lambda _c, _t: csv_with_intraday,
                forecast_builder=lambda _c: _make_verified_forecast(
                    "FCT-20261214-163000-OGDC", "2026-12-14", "2026-12-15", 0.55
                ),
                now_utc=_utc(2026, 12, 14, 11, 30),  # 16:30 PKT
            )
        },
    )
    res_settled = w_settled.run_once()
    assert res_settled is not None and res_settled["status"] == "succeeded"
    assert res_settled["summary"]["snapshots"][0]["latest_data_date"] == "2026-12-14"
    assert (runs_root / "live_prices" / "OGDC" / "2026-12-14.csv").is_file()
    hist_settled = store.prediction_history("OGDC")
    scored = [row for row in hist_settled if row["actual_direction"] is not None]
    assert len(scored) == 1
    assert scored[0]["actual_direction"] == "up"
    assert scored[0]["predicted_direction"] == "up"


def test_pypsx_live_csv_carries_provider_source_column(monkeypatch) -> None:
    """Live snapshots need a ``source`` column or forecast packs report provider 'unknown'."""
    import csv
    import io

    import pandas as pd

    from paisa.control import worker as worker_module
    from paisa.providers.pypsx_api_provider import PyPsxApiProvider

    frame = pd.DataFrame(
        {
            "date": ["2026-12-11"],
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [10],
        }
    )
    monkeypatch.setattr(PyPsxApiProvider, "fetch_history", lambda self, **kwargs: frame.copy())

    class _Secrets:
        def get_secret_for_worker(self, name: str) -> str:
            return "test-value"

    class _Ctx:
        secrets = _Secrets()

    raw = worker_module._fetch_pypsx_csv_bytes(_Ctx(), "OGDC")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    assert rows[0]["source"] == "pypsx_api"
    assert rows[0]["ticker"] == "OGDC"


def test_run_fixed_script_stops_a_child_that_exceeds_the_timeout(tmp_path: Path) -> None:
    import sys
    from types import SimpleNamespace

    from paisa.control.worker import _run_fixed_script

    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    ctx = SimpleNamespace(log=lambda _m: None, is_cancel_requested=lambda: False)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        _run_fixed_script(ctx, [str(sleeper)], timeout_seconds=1)
    assert time.monotonic() - started < 20
    assert sys.executable


def _news_ctx(tmp_path: Path, sources: dict[str, bool]):
    from types import SimpleNamespace

    staging = tmp_path / "staging"
    staging.mkdir()
    logs: list[str] = []
    return SimpleNamespace(
        job={"job_id": "JOB-TEST"},
        runs_root=tmp_path,
        staging_dir=staging,
        store=SimpleNamespace(get_settings=lambda: {"news_sources": sources}),
        log=logs.append,
        is_cancel_requested=lambda: False,
        logs=logs,
    )


def test_refresh_news_keeps_going_when_one_source_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from paisa.control import worker

    monkeypatch.setenv("PAISA_NEWS_DB", str(tmp_path / "news" / "n.sqlite3"))
    ctx = _news_ctx(tmp_path, {"gdelt": True, "dawn_rss": True})

    def fake_run(_ctx, argv, **_kw):
        if "gdelt-doc" in argv:
            raise RuntimeError("Subprocess exited with code 1: GDELT 429")
        if "rss" in argv:
            sqlite3.connect(argv[argv.index("--database") + 1]).close()
            return json.dumps({"run_id": "NEWS-20261216-000000-aaaaaaaa", "new_canonical_article_count": 0})
        raise AssertionError(argv)

    monkeypatch.setattr(worker, "_run_fixed_script", fake_run)
    result = worker._default_refresh_news_handler(ctx)
    assert result["scored_run_ids"] == []
    assert any("GDELT source failed" in line for line in ctx.logs)


def test_refresh_news_fails_when_every_source_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from paisa.control import worker

    monkeypatch.setenv("PAISA_NEWS_DB", str(tmp_path / "news" / "n.sqlite3"))
    ctx = _news_ctx(tmp_path, {"gdelt": True, "dawn_rss": False})

    def fake_run(_ctx, _argv, **_kw):
        raise RuntimeError("Subprocess exited with code 1: GDELT 429")

    monkeypatch.setattr(worker, "_run_fixed_script", fake_run)
    with pytest.raises(RuntimeError, match="All enabled news sources failed"):
        worker._default_refresh_news_handler(ctx)

def test_existing_forecast_with_unknown_provider_does_not_block_a_rebuild(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from paisa.control import worker as worker_module
    from paisa.experiments import selected_forecast

    (tmp_path / "forecasts" / "FCT-20261215-113006-OGDC").mkdir(parents=True)
    ctx = SimpleNamespace(
        runs_root=tmp_path,
        store=SimpleNamespace(get_active_pointer=lambda name: None),
    )

    def fake_verify(provider: str):
        return lambda *args, **kwargs: {
            "ticker": "OGDC",
            "latest_data_date": "2026-12-15",
            "data_provider": provider,
        }

    monkeypatch.setattr(selected_forecast, "verify_forecast_pack", fake_verify("unknown"))
    assert worker_module._has_verified_forecast(ctx, "OGDC", "2026-12-15") is False
    monkeypatch.setattr(selected_forecast, "verify_forecast_pack", fake_verify("pypsx_api"))
    assert worker_module._has_verified_forecast(ctx, "OGDC", "2026-12-15") is True
