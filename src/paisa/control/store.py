"""SQLite WAL control store for PAISA auth sessions, settings, schedules, jobs & audit.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Iterator

DEFAULT_TRACKED_STOCKS = ["OGDC", "PPL", "MARI", "POL"]
DEFAULT_NEWS_SOURCES = {
    "gdelt": True,
    "dawn_rss": False,  # Disabled by default: licence review required before public use.
}
DEFAULT_STALE_THRESHOLD_DAYS = 2


class JobAlreadyActiveError(RuntimeError):
    """Raised when a job is enqueued while another job is queued or running."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ControlStore:
    """Thread-safe SQLite WAL persistence for the PAISA control plane."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    csrf_token TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    revoked_at_utc TEXT,
                    last_seen_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rate_limits (
                    bucket_key TEXT PRIMARY KEY,
                    window_start_epoch REAL NOT NULL,
                    attempt_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    username TEXT,
                    action TEXT NOT NULL,
                    target TEXT,
                    outcome TEXT NOT NULL,
                    client_ip TEXT,
                    detail_json TEXT
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    updated_by TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schedule_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    enabled INTEGER NOT NULL DEFAULT 1,
                    daily_time_pkt TEXT NOT NULL DEFAULT '16:30',
                    retry_time_pkt TEXT NOT NULL DEFAULT '08:00',
                    run_prices_and_forecast INTEGER NOT NULL DEFAULT 1,
                    run_news INTEGER NOT NULL DEFAULT 1,
                    quarterly_retrain_enabled INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL,
                    updated_by TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS active_pointers (
                    pointer_name TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    promoted_at_utc TEXT NOT NULL,
                    promoted_by TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    trigger_source TEXT NOT NULL,
                    requested_by TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    started_at_utc TEXT,
                    finished_at_utc TEXT,
                    summary_json TEXT,
                    error_message TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS job_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_job_logs_job_seq
                    ON job_logs(job_id, seq);
                CREATE TABLE IF NOT EXISTS prediction_history (
                    ticker TEXT NOT NULL,
                    target_session_date TEXT NOT NULL,
                    forecast_id TEXT NOT NULL,
                    forecast_created_at_utc TEXT NOT NULL,
                    as_of_data_date TEXT NOT NULL,
                    model_variant_id TEXT NOT NULL,
                    probability_up REAL NOT NULL,
                    predicted_direction TEXT NOT NULL,
                    actual_close_prev REAL,
                    actual_close_target REAL,
                    actual_direction TEXT,
                    prev_day_direction TEXT,
                    scored_at_utc TEXT,
                    PRIMARY KEY (ticker, target_session_date)
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_status
                    ON jobs(status, created_at_utc);
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(schedule_config)")}
            if "quarterly_retrain_enabled" not in columns:
                # Preserve existing schedules and require a fresh opt-in to quarterly retraining.
                conn.execute(
                    "ALTER TABLE schedule_config ADD COLUMN quarterly_retrain_enabled "
                    "INTEGER NOT NULL DEFAULT 0"
                )
            now = utc_now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO schedule_config (
                    id, enabled, daily_time_pkt, retry_time_pkt,
                    run_prices_and_forecast, run_news, quarterly_retrain_enabled,
                    updated_at_utc, updated_by
                ) VALUES (1, 1, '16:30', '08:00', 1, 1, 0, ?, 'system')
                """,
                (now,),
            )
            default_settings = {
                "stocks": DEFAULT_TRACKED_STOCKS,
                "news_sources": DEFAULT_NEWS_SOURCES,
                "stale_threshold_trading_days": DEFAULT_STALE_THRESHOLD_DAYS,
            }
            for key, value in default_settings.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO app_settings (key, value_json, updated_at_utc, updated_by)
                    VALUES (?, ?, ?, 'system')
                    """,
                    (key, json.dumps(value), now),
                )

    def record_prediction(self, forecast: dict[str, Any]) -> None:
        prediction = forecast["prediction"]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_history (
                    ticker, target_session_date, forecast_id, forecast_created_at_utc,
                    as_of_data_date, model_variant_id, probability_up, predicted_direction
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, target_session_date) DO NOTHING
                """,
                (
                    forecast["ticker"], forecast["estimated_next_session_date"],
                    forecast["forecast_id"], forecast["generated_at"], forecast["latest_data_date"],
                    forecast["selected_model"]["variant_id"], prediction["class_probabilities"]["up"],
                    prediction["predicted_direction"],
                ),
            )

    def score_predictions(self, ticker: str, closes: dict[str, float]) -> None:
        with self._connect() as conn:
            pending = {
                row["target_session_date"]
                for row in conn.execute(
                    "SELECT target_session_date FROM prediction_history "
                    "WHERE ticker = ? AND scored_at_utc IS NULL",
                    (ticker,),
                )
            }
            ordered = sorted(closes.items())
            now = utc_now_iso()
            for index, (target_date, close) in enumerate(ordered):
                if target_date not in pending or index == 0:
                    continue
                previous_close = ordered[index - 1][1]
                baseline = None
                if index >= 2:
                    baseline = "up" if previous_close > ordered[index - 2][1] else "down"
                conn.execute(
                    """
                    UPDATE prediction_history SET actual_close_prev = ?, actual_close_target = ?,
                        actual_direction = ?, prev_day_direction = ?, scored_at_utc = ?
                    WHERE ticker = ? AND target_session_date = ? AND scored_at_utc IS NULL
                    """,
                    (previous_close, close, "up" if close > previous_close else "down",
                     baseline, now, ticker, target_date),
                )

    def prediction_history(self, ticker: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM prediction_history WHERE ticker = ? ORDER BY target_session_date DESC",
                    (ticker,),
                )
            ]

    # ---- Sessions ----

    def create_session(
        self,
        *,
        session_id: str,
        username: str,
        csrf_token: str,
        expires_at_utc: str,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, username, csrf_token,
                    created_at_utc, expires_at_utc, revoked_at_utc, last_seen_at_utc
                ) VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (session_id, username, csrf_token, now, expires_at_utc, now),
            )

    def get_active_session(self, session_id: str) -> dict[str, Any] | None:
        now_dt = datetime.now(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT session_id, username, csrf_token, created_at_utc,
                       expires_at_utc, revoked_at_utc, last_seen_at_utc
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if row is None or row["revoked_at_utc"] is not None:
                return None
            expires_dt = datetime.fromisoformat(row["expires_at_utc"])
            if expires_dt <= now_dt:
                return None
            conn.execute(
                "UPDATE sessions SET last_seen_at_utc = ? WHERE session_id = ?",
                (now_dt.isoformat(), session_id),
            )
            return dict(row)

    def revoke_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET revoked_at_utc = ? WHERE session_id = ? AND revoked_at_utc IS NULL",
                (utc_now_iso(), session_id),
            )

    # ---- Rate limiting ----

    def check_and_increment_rate_limit(
        self,
        *,
        bucket_key: str,
        max_attempts: int,
        window_seconds: int,
        now_epoch: float | None = None,
    ) -> tuple[bool, int]:
        """Atomically check and increment rate limit via ``BEGIN IMMEDIATE``.

        Returns ``(allowed, retry_after_seconds)``.
        """
        now = datetime.now(timezone.utc).timestamp() if now_epoch is None else now_epoch
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT window_start_epoch, attempt_count FROM rate_limits WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
            if row is None or (now - float(row["window_start_epoch"])) >= window_seconds:
                conn.execute(
                    """
                    INSERT INTO rate_limits (bucket_key, window_start_epoch, attempt_count)
                    VALUES (?, ?, 1)
                    ON CONFLICT(bucket_key) DO UPDATE SET
                        window_start_epoch = excluded.window_start_epoch,
                        attempt_count = 1
                    """,
                    (bucket_key, now),
                )
                conn.execute("COMMIT;")
                return True, 0
            count = int(row["attempt_count"])
            if count >= max_attempts:
                retry_after = max(1, int(window_seconds - (now - float(row["window_start_epoch"]))))
                conn.execute("ROLLBACK;")
                return False, retry_after
            conn.execute(
                "UPDATE rate_limits SET attempt_count = attempt_count + 1 WHERE bucket_key = ?",
                (bucket_key,),
            )
            conn.execute("COMMIT;")
            return True, 0
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def reset_rate_limit(self, bucket_key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM rate_limits WHERE bucket_key = ?", (bucket_key,))

    # ---- Audit log ----

    def record_audit(
        self,
        *,
        username: str | None,
        action: str,
        outcome: str,
        target: str | None = None,
        client_ip: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log (
                    timestamp_utc, username, action, target, outcome, client_ip, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    username,
                    action,
                    target,
                    outcome,
                    client_ip,
                    json.dumps(detail) if detail is not None else None,
                ),
            )

    def list_audit_log(self, *, limit: int = 50) -> list[dict[str, Any]]:
        clamped = max(1, min(200, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp_utc, username, action, target, outcome, client_ip, detail_json
                FROM audit_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (clamped,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            raw_detail = item.pop("detail_json")
            item["detail"] = json.loads(raw_detail) if raw_detail else None
            results.append(item)
        return results

    # ---- Settings ----

    def get_settings(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value_json, updated_at_utc, updated_by FROM app_settings"
            ).fetchall()
        out: dict[str, Any] = {}
        latest_updated: str | None = None
        latest_by: str | None = None
        for row in rows:
            out[row["key"]] = json.loads(row["value_json"])
            if latest_updated is None or row["updated_at_utc"] > latest_updated:
                latest_updated = row["updated_at_utc"]
                latest_by = row["updated_by"]
        out["updated_at_utc"] = latest_updated
        out["updated_by"] = latest_by
        return out

    def update_settings(self, updates: dict[str, Any], *, updated_by: str) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at_utc, updated_by)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at_utc = excluded.updated_at_utc,
                        updated_by = excluded.updated_by
                    """,
                    (key, json.dumps(value), now, updated_by),
                )
        return self.get_settings()

    # ---- Schedule ----

    def get_schedule(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT enabled, daily_time_pkt, retry_time_pkt,
                       run_prices_and_forecast, run_news, quarterly_retrain_enabled,
                       updated_at_utc, updated_by
                FROM schedule_config
                WHERE id = 1
                """
            ).fetchone()
        assert row is not None
        return {
            "enabled": bool(row["enabled"]),
            "daily_time_pkt": row["daily_time_pkt"],
            "retry_time_pkt": row["retry_time_pkt"],
            "run_prices_and_forecast": bool(row["run_prices_and_forecast"]),
            "run_news": bool(row["run_news"]),
            "quarterly_retrain_enabled": bool(row["quarterly_retrain_enabled"]),
            "updated_at_utc": row["updated_at_utc"],
            "updated_by": row["updated_by"],
        }

    def update_schedule(
        self,
        *,
        enabled: bool,
        daily_time_pkt: str,
        retry_time_pkt: str,
        run_prices_and_forecast: bool,
        run_news: bool,
        quarterly_retrain_enabled: bool,
        updated_by: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE schedule_config
                SET enabled = ?,
                    daily_time_pkt = ?,
                    retry_time_pkt = ?,
                    run_prices_and_forecast = ?,
                    run_news = ?,
                    quarterly_retrain_enabled = ?,
                    updated_at_utc = ?,
                    updated_by = ?
                WHERE id = 1
                """,
                (
                    int(enabled),
                    daily_time_pkt,
                    retry_time_pkt,
                    int(run_prices_and_forecast),
                    int(run_news),
                    int(quarterly_retrain_enabled),
                    now,
                    updated_by,
                ),
            )
        return self.get_schedule()

    # ---- Active pointers (used by Phase 2 manual model promote) ----

    def get_active_pointer(self, pointer_name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT pointer_name, run_id, manifest_sha256, promoted_at_utc, promoted_by
                FROM active_pointers
                WHERE pointer_name = ?
                """,
                (pointer_name,),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_active_pointer(
        self,
        *,
        pointer_name: str,
        run_id: str,
        manifest_sha256: str,
        promoted_by: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO active_pointers (
                    pointer_name, run_id, manifest_sha256, promoted_at_utc, promoted_by
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(pointer_name) DO UPDATE SET
                    run_id = excluded.run_id,
                    manifest_sha256 = excluded.manifest_sha256,
                    promoted_at_utc = excluded.promoted_at_utc,
                    promoted_by = excluded.promoted_by
                """,
                (pointer_name, run_id, manifest_sha256, now, promoted_by),
            )
        result = self.get_active_pointer(pointer_name)
        assert result is not None
        return result

    # ---- Jobs & logs (Phase 2 single-job queue) ----

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["params"] = json.loads(item.pop("params_json"))
        raw_summary = item.pop("summary_json")
        item["summary"] = json.loads(raw_summary) if raw_summary else None
        item["cancel_requested"] = bool(item["cancel_requested"])
        return item

    def enqueue_job(
        self,
        *,
        job_type: str,
        trigger_source: str,
        requested_by: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically enqueue a job if no other job is queued or running."""
        now_dt = datetime.now(timezone.utc)
        job_id = f"JOB-{now_dt.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        now_iso = now_dt.isoformat()
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            active = conn.execute(
                "SELECT job_id, job_type, status FROM jobs WHERE status IN ('queued', 'running') LIMIT 1"
            ).fetchone()
            if active is not None:
                conn.execute("ROLLBACK;")
                raise JobAlreadyActiveError(
                    f"Job '{active['job_id']}' ({active['job_type']}) is already {active['status']}."
                )
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_type, status, trigger_source, requested_by,
                    params_json, created_at_utc, cancel_requested
                ) VALUES (?, ?, 'queued', ?, ?, ?, ?, 0)
                """,
                (
                    job_id,
                    job_type,
                    trigger_source,
                    requested_by,
                    json.dumps(params or {}, sort_keys=True),
                    now_iso,
                ),
            )
            conn.execute("COMMIT;")
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert row is not None
            return self._row_to_job(row)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def recover_stale_running_jobs(
        self, *, reason: str = "Worker restarted while job was running; marked failed."
    ) -> list[str]:
        """Mark any leftover ``running`` jobs as ``failed`` on worker startup."""
        now_iso = utc_now_iso()
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            rows = conn.execute("SELECT job_id FROM jobs WHERE status = 'running'").fetchall()
            recovered = [str(r["job_id"]) for r in rows]
            if recovered:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed',
                        finished_at_utc = ?,
                        error_message = ?
                    WHERE status = 'running'
                    """,
                    (now_iso, reason),
                )
            conn.execute("COMMIT;")
            return recovered
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        """Atomically claim the oldest queued job if none is currently running."""
        now_iso = utc_now_iso()
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            running = conn.execute("SELECT job_id FROM jobs WHERE status = 'running' LIMIT 1").fetchone()
            if running is not None:
                conn.execute("ROLLBACK;")
                return None
            queued = conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at_utc ASC LIMIT 1"
            ).fetchone()
            if queued is None:
                conn.execute("ROLLBACK;")
                return None
            job_id = queued["job_id"]
            conn.execute(
                "UPDATE jobs SET status = 'running', started_at_utc = ? WHERE job_id = ?",
                (now_iso, job_id),
            )
            conn.execute("COMMIT;")
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row is not None else None
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def complete_job(
        self,
        job_id: str,
        *,
        status: str,
        summary: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any] | None:
        if status not in {"succeeded", "failed", "cancelled"}:
            raise ValueError(f"Invalid terminal job status: {status!r}")
        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    finished_at_utc = ?,
                    summary_json = ?,
                    error_message = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    now_iso,
                    json.dumps(summary) if summary is not None else None,
                    error_message,
                    job_id,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        now_iso = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            if row["status"] == "queued":
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'cancelled',
                        cancel_requested = 1,
                        finished_at_utc = ?,
                        error_message = 'Cancelled before execution.'
                    WHERE job_id = ?
                    """,
                    (now_iso, job_id),
                )
            elif row["status"] == "running":
                conn.execute(
                    "UPDATE jobs SET cancel_requested = 1 WHERE job_id = ?",
                    (job_id,),
                )
            updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(updated) if updated is not None else None

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        clamped = max(1, min(100, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at_utc DESC LIMIT ?",
                (clamped,),
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def append_job_log(self, job_id: str, *, level: str, message: str) -> int:
        now_iso = utc_now_iso()
        with self._connect() as conn:
            max_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM job_logs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            next_seq = int(max_row["max_seq"]) + 1 if max_row is not None else 1
            conn.execute(
                """
                INSERT INTO job_logs (job_id, seq, timestamp_utc, level, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, next_seq, now_iso, level.upper(), message),
            )
        return next_seq

    def get_job_logs(
        self, job_id: str, *, after_seq: int = 0, limit: int = 200
    ) -> list[dict[str, Any]]:
        clamped = max(1, min(500, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq, timestamp_utc, level, message
                FROM job_logs
                WHERE job_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (job_id, int(after_seq), clamped),
            ).fetchall()
        return [dict(row) for row in rows]
