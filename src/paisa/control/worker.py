"""Single-concurrency background worker, fixed job allowlist, and verify-then-promote.

Security & integrity invariants:
- Fixed ``JobType`` enum only (no arbitrary commands, shell strings, or user paths).
- Only one job executes at a time (enforced via SQLite ``BEGIN IMMEDIATE``).
- Daily price refreshes write immutable dated CSV snapshots under
  ``<runs_root>/live_prices/<TICKER>/<YYYY-MM-DD>.csv`` (+ ``.sha256``) and NEVER
  overwrite ``/v0/data/<TICKER>.csv`` or any frozen evaluation input.
- Every artifact pack is built in ``<runs_root>/_staging/<job_id>/``, verified via
  SHA-256 before promotion, and atomically moved into place only on ``PASS``.
  A failed job never replaces or deletes a good pack.
- Retrains write unpromoted candidate ``CMP-*`` packs and NEVER silently change
  the active model pointer.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Callable

from paisa.control.secrets_store import EncryptedSecretsStore
from paisa.control.store import ControlStore

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_TICKER_RE = re.compile(r"^[A-Z0-9]{2,12}$")
_REQUIRED_OHLCV_COLS = ("date", "open", "high", "low", "close", "volume")


class JobType(str, Enum):
    REFRESH_PRICES_AND_FORECAST = "refresh_prices_and_forecast"
    REFRESH_NEWS = "refresh_news"
    REBUILD_FORECAST_ONLY = "rebuild_forecast_only"
    RUN_COMPARISON_AND_SHAP = "run_comparison_and_shap"
    REBUILD_EXPERIMENT_PACK = "rebuild_experiment_pack"


ALLOWED_JOB_TYPES: frozenset[str] = frozenset(item.value for item in JobType)


class PriceSnapshotValidationError(ValueError):
    """Raised when a newly fetched price CSV fails monotonic/OHLCV checks."""


class PackPromotionError(RuntimeError):
    """Raised when a staged pack fails verification before promotion."""


class JobCancelledError(RuntimeError):
    """Raised when a job is cancelled before promoting any output."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_price_csv_bytes(raw_csv: bytes) -> tuple[str, int]:
    """Validate monotonic ISO dates, required OHLCV columns, and positive prices.

    Returns ``(latest_date, row_count)``.
    """
    try:
        text = raw_csv.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PriceSnapshotValidationError("Price CSV is not valid UTF-8.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise PriceSnapshotValidationError("Price CSV has no header row.")
    lower_map = {col.strip().lower(): col for col in reader.fieldnames if col}
    missing = [col for col in _REQUIRED_OHLCV_COLS if col not in lower_map]
    if missing:
        raise PriceSnapshotValidationError(f"Price CSV missing required column(s): {missing}")

    prev_date: str | None = None
    row_count = 0
    for row in reader:
        raw_date = (row.get(lower_map["date"]) or "").strip()
        if not _ISO_DATE_RE.fullmatch(raw_date):
            raise PriceSnapshotValidationError(f"Invalid ISO date in price CSV: {raw_date!r}")
        if prev_date is not None and raw_date <= prev_date:
            raise PriceSnapshotValidationError(
                f"Price CSV dates must be strictly increasing ({prev_date} -> {raw_date})."
            )
        for price_col in ("open", "high", "low", "close"):
            try:
                val = float((row.get(lower_map[price_col]) or "").strip())
            except ValueError as exc:
                raise PriceSnapshotValidationError(
                    f"Non-numeric {price_col} on {raw_date}."
                ) from exc
            if not (val > 0.0) or val != val:
                raise PriceSnapshotValidationError(
                    f"Non-positive {price_col} ({val}) on {raw_date}."
                )
        try:
            vol = float((row.get(lower_map["volume"]) or "").strip())
        except ValueError as exc:
            raise PriceSnapshotValidationError(f"Non-numeric volume on {raw_date}.") from exc
        if vol < 0.0 or vol != vol:
            raise PriceSnapshotValidationError(f"Negative volume ({vol}) on {raw_date}.")
        prev_date = raw_date
        row_count += 1

    if row_count == 0 or prev_date is None:
        raise PriceSnapshotValidationError("Price CSV contains zero data rows.")
    return prev_date, row_count


def write_dated_price_snapshot(
    *,
    runs_root: Path,
    job_id: str,
    ticker: str,
    raw_csv: bytes,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically promote an immutable dated price snapshot.

    Writes to ``<runs_root>/live_prices/<TICKER>/<YYYY-MM-DD>.csv`` plus a
    ``.sha256`` sidecar. Never touches ``/v0/data`` or frozen evaluation packs.
    """
    sym = ticker.strip().upper()
    if not _SAFE_TICKER_RE.fullmatch(sym):
        raise PriceSnapshotValidationError(f"Invalid ticker symbol: {ticker!r}")

    latest_date, row_count = validate_price_csv_bytes(raw_csv)
    snap_date = snapshot_date or latest_date
    if not _ISO_DATE_RE.fullmatch(snap_date):
        raise PriceSnapshotValidationError(f"Invalid snapshot date: {snap_date!r}")

    staging_dir = runs_root / "_staging" / job_id / "live_prices" / sym
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_csv = staging_dir / f"{snap_date}.csv"
    staged_sha = staging_dir / f"{snap_date}.csv.sha256"

    digest = _sha256_bytes(raw_csv)
    staged_csv.write_bytes(raw_csv)
    staged_sha.write_text(f"{digest}  {snap_date}.csv\n", encoding="utf-8")

    # Re-verify before promoting
    if _sha256_bytes(staged_csv.read_bytes()) != digest:
        raise PriceSnapshotValidationError("Staged price snapshot failed SHA-256 verification.")

    live_dir = runs_root / "live_prices" / sym
    live_dir.mkdir(parents=True, exist_ok=True)
    live_csv = live_dir / f"{snap_date}.csv"
    live_sha = live_dir / f"{snap_date}.csv.sha256"

    if live_csv.exists():
        existing_digest = _sha256_bytes(live_csv.read_bytes())
        if existing_digest != digest:
            staged_csv.unlink(missing_ok=True)
            staged_sha.unlink(missing_ok=True)
            raise PriceSnapshotValidationError(
                f"Refusing to overwrite existing dated price snapshot {live_csv.name} "
                "with a different SHA-256 digest."
            )
        # Idempotent identical snapshot: ensure sidecar exists, clean staging
        if not live_sha.exists():
            os.replace(staged_sha, live_sha)
        else:
            staged_sha.unlink(missing_ok=True)
        staged_csv.unlink(missing_ok=True)
    else:
        os.replace(staged_csv, live_csv)
        os.replace(staged_sha, live_sha)

    return {
        "ticker": sym,
        "snapshot_date": snap_date,
        "latest_data_date": latest_date,
        "row_count": row_count,
        "sha256": digest,
        "path": str(live_csv),
    }


def verify_price_snapshot_file(csv_path: Path) -> str:
    """Verify that ``csv_path`` has a matching ``.sha256`` sidecar (fail-closed)."""
    if not csv_path.is_file() or csv_path.is_symlink():
        raise PriceSnapshotValidationError(f"Price snapshot does not exist: {csv_path}")
    sha_path = Path(f"{csv_path}.sha256")
    if not sha_path.is_file() or sha_path.is_symlink():
        raise PriceSnapshotValidationError(f"Missing .sha256 sidecar for {csv_path.name}.")
    expected_line = sha_path.read_text(encoding="utf-8").strip()
    expected_digest = expected_line.split()[0] if expected_line else ""
    actual_digest = _sha256_bytes(csv_path.read_bytes())
    if not expected_digest or actual_digest != expected_digest:
        raise PriceSnapshotValidationError(
            f"SHA-256 mismatch for live price snapshot {csv_path.name}."
        )
    return actual_digest


def latest_live_price_snapshot(runs_root: Path, ticker: str) -> Path | None:
    sym = ticker.strip().upper()
    if not _SAFE_TICKER_RE.fullmatch(sym):
        return None
    live_dir = runs_root / "live_prices" / sym
    if not live_dir.is_dir():
        return None
    csvs = sorted(
        p
        for p in live_dir.iterdir()
        if p.is_file() and not p.is_symlink() and p.name.endswith(".csv")
    )
    if not csvs:
        return None
    latest = csvs[-1]
    verify_price_snapshot_file(latest)
    return latest


def promote_verified_pack(
    *,
    staged_pack_dir: Path,
    target_root: Path,
    verifier: Callable[[Path], Any],
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Verify a staged pack directory via ``verifier``, then atomically promote it.

    Checks ``cancel_check`` BEFORE promotion so a cancelled job never publishes
    a live pack. If ``verifier`` raises or the target already exists, nothing in
    ``target_root`` is overwritten or deleted.
    """
    if not staged_pack_dir.is_dir() or staged_pack_dir.is_symlink():
        raise PackPromotionError(f"Staged pack directory does not exist: {staged_pack_dir}")

    if cancel_check is not None and cancel_check():
        raise JobCancelledError("Job cancelled before pack verification/promotion.")

    try:
        verifier(staged_pack_dir)
    except Exception as exc:
        raise PackPromotionError(f"Staged pack failed verification: {exc}") from exc

    if cancel_check is not None and cancel_check():
        raise JobCancelledError("Job cancelled after verification, before atomic promotion.")

    target_root.mkdir(parents=True, exist_ok=True)
    dest = target_root / staged_pack_dir.name
    if dest.exists():
        raise PackPromotionError(f"Target pack already exists (refusing overwrite): {dest.name}")

    os.replace(staged_pack_dir, dest)
    return dest


@dataclass
class JobContext:
    job: dict[str, Any]
    store: ControlStore
    secrets: EncryptedSecretsStore
    runs_root: Path
    staging_dir: Path

    def log(self, message: str, *, level: str = "INFO") -> None:
        scrubbed = self.secrets.scrub_secrets(message)
        self.store.append_job_log(self.job["job_id"], level=level, message=scrubbed)

    def is_cancel_requested(self) -> bool:
        current = self.store.get_job(self.job["job_id"])
        return bool(current and current.get("cancel_requested"))


JobHandler = Callable[[JobContext], dict[str, Any]]


def _default_rebuild_forecast_handler(ctx: JobContext) -> dict[str, Any]:
    from paisa.experiments.selected_forecast import (
        build_selected_model_forecast_pack,
        verify_forecast_pack,
    )

    active_ptr = ctx.store.get_active_pointer("active_comparison")
    cmp_root = ctx.runs_root / "model_comparisons"
    cmp_id = (
        active_ptr["run_id"]
        if active_ptr is not None
        else os.getenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID")
    )
    if not cmp_id:
        candidates = sorted(
            p.name
            for p in cmp_root.iterdir()
            if p.is_dir() and not p.is_symlink() and p.name.startswith("CMP-")
        ) if cmp_root.is_dir() else []
        if not candidates:
            raise RuntimeError("No verified CMP-* comparison run available for forecast rebuild.")
        cmp_id = candidates[-1]

    cmp_dir = cmp_root / cmp_id
    ticker = str(ctx.job["params"].get("ticker") or "OGDC").strip().upper()
    prices_csv = latest_live_price_snapshot(ctx.runs_root, ticker)
    ctx.log(
        f"Rebuilding forecast pack for active comparison '{cmp_id}' "
        f"(ticker={ticker}, live_snapshot={'yes' if prices_csv else 'bundled'})"
    )

    staged_out = ctx.staging_dir / "forecasts"
    staged_out.mkdir(parents=True, exist_ok=True)
    result = build_selected_model_forecast_pack(
        comparison_run_dir=cmp_dir,
        output_root=staged_out,
        model_training_root=ctx.runs_root / "model_training",
        lstm_experiments_root=ctx.runs_root / "lstm_experiments",
        prices_csv=prices_csv,
    )
    staged_pack = staged_out / result["forecast_id"]
    promoted = promote_verified_pack(
        staged_pack_dir=staged_pack,
        target_root=ctx.runs_root / "forecasts",
        verifier=verify_forecast_pack,
        cancel_check=ctx.is_cancel_requested,
    )
    ctx.log(f"Verified and promoted forecast pack {promoted.name}.")
    return {
        "forecast_id": promoted.name,
        "comparison_run_id": cmp_id,
        "ticker": result["ticker"],
        "latest_data_date": result["latest_data_date"],
    }


def _run_fixed_script(
    ctx: JobContext,
    argv: list[str],
    *,
    extra_env: dict[str, str] | None = None,
) -> None:
    """Execute a fixed Python module/script via ``sys.executable`` (zero shell)."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    for line in (proc.stdout or "").splitlines():
        if line.strip():
            ctx.log(line.strip())
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-1200:]
        raise RuntimeError(
            f"Subprocess exited with code {proc.returncode}: {stderr_tail or 'no stderr'}"
        )


def _fetch_pypsx_csv_bytes(ctx: JobContext, ticker: str) -> bytes:
    """Fetch full daily OHLCV history for ``ticker`` via ``PyPsxApiProvider``."""
    from paisa.providers.pypsx_api_provider import PyPsxApiProvider

    key_id = ctx.secrets.get_secret_for_worker("pypsx_api_key_id") or os.getenv(
        "PYPSX_API_KEY_ID", ""
    )
    secret_key = (
        ctx.secrets.get_secret_for_worker("pypsx_api_secret_key")
        or ctx.secrets.get_secret_for_worker("pypsx_api_key")
        or os.getenv("PYPSX_API_SECRET_KEY", "")
    )
    provider = PyPsxApiProvider(key_id=key_id, secret_key=secret_key)
    df = provider.fetch_daily_history(
        ticker=ticker,
        start_date=date(2020, 1, 1),
        end_date=date.today(),
    )
    if df is None or df.empty:
        raise RuntimeError(f"pypsx returned zero rows for {ticker}.")
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _default_refresh_prices_and_forecast_handler(
    ctx: JobContext,
    *,
    price_fetcher: Callable[[JobContext, str], bytes] | None = None,
    forecast_builder: Callable[[JobContext], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch fresh PSX prices to immutable dated snapshots, then rebuild forecast pack."""
    settings = ctx.store.get_settings()
    explicit_ticker = ctx.job["params"].get("ticker")
    tickers = (
        [str(explicit_ticker).strip().upper()]
        if explicit_ticker
        else list(settings.get("stocks") or ["OGDC"])
    )
    fetcher = price_fetcher or _fetch_pypsx_csv_bytes
    snapshots: list[dict[str, Any]] = []
    for sym in tickers:
        if ctx.is_cancel_requested():
            raise JobCancelledError(f"Job cancelled before fetching prices for {sym}.")
        ctx.log(f"Fetching latest daily prices for {sym}...")
        raw_csv = fetcher(ctx, sym)
        snap = write_dated_price_snapshot(
            runs_root=ctx.runs_root,
            job_id=ctx.job["job_id"],
            ticker=sym,
            raw_csv=raw_csv,
        )
        ctx.log(
            f"Verified and promoted dated price snapshot for {sym} "
            f"(latest_data_date={snap['latest_data_date']}, rows={snap['row_count']})."
        )
        snapshots.append(
            {
                "ticker": snap["ticker"],
                "snapshot_date": snap["snapshot_date"],
                "latest_data_date": snap["latest_data_date"],
                "row_count": snap["row_count"],
                "sha256": snap["sha256"],
            }
        )

    builder = forecast_builder or _default_rebuild_forecast_handler
    forecast_summary = builder(ctx)
    return {"snapshots": snapshots, "forecast": forecast_summary}


def _default_refresh_news_handler(
    ctx: JobContext,
    *,
    runner: Callable[[JobContext, Path, dict[str, bool]], None] | None = None,
) -> dict[str, Any]:
    """Refresh allowed news sources into a staged SQLite DB, verify integrity, atomic swap."""
    news_db_raw = os.getenv("PAISA_NEWS_DB")
    if not news_db_raw:
        news_db_path = ctx.runs_root / "news" / "paisa_news_scored.sqlite3"
    else:
        news_db_path = Path(news_db_raw)
    news_db_path.parent.mkdir(parents=True, exist_ok=True)

    settings = ctx.store.get_settings()
    news_sources = dict(settings.get("news_sources") or {"gdelt": True, "dawn_rss": False})
    staged_db = ctx.staging_dir / "paisa_news_staged.sqlite3"
    if news_db_path.is_file():
        shutil.copy2(news_db_path, staged_db)

    ctx.log(f"Refreshing news database (sources={sorted(k for k, v in news_sources.items() if v)})...")
    if runner is not None:
        runner(ctx, staged_db, news_sources)
    else:
        repo_root = Path(__file__).resolve().parents[3]
        script = repo_root / "scripts" / "run_news_pipeline.py"
        if not script.is_file():
            raise RuntimeError("scripts/run_news_pipeline.py not found.")
        argv = [str(script), "--db-path", str(staged_db)]
        if not news_sources.get("dawn_rss", False):
            argv.append("--skip-dawn")
        _run_fixed_script(ctx, argv)

    if ctx.is_cancel_requested():
        raise JobCancelledError("Job cancelled before promoting staged news database.")
    if not staged_db.is_file():
        raise PackPromotionError("News refresh did not produce a staged SQLite database.")

    # Verify SQLite integrity before atomic swap
    conn = sqlite3.connect(str(staged_db))
    try:
        check = conn.execute("PRAGMA integrity_check;").fetchone()
    finally:
        conn.close()
    if check is None or str(check[0]).lower() != "ok":
        raise PackPromotionError(f"Staged news database failed SQLite integrity_check: {check}")

    os.replace(staged_db, news_db_path)
    ctx.log("Verified and promoted updated news database.")
    return {"news_db": news_db_path.name, "sources": news_sources}


def _verify_staged_comparison_dir(run_dir: Path) -> None:
    from paisa.api.control_router import _verify_comparison_manifest

    _verify_comparison_manifest(run_dir)


def _default_run_comparison_and_shap_handler(
    ctx: JobContext,
    *,
    runner: Callable[[JobContext, Path], Path] | None = None,
) -> dict[str, Any]:
    """Run candidate comparison + SHAP into staging, verify SHA-256, promote as UNPROMOTED candidate."""
    staged_cmp_root = ctx.staging_dir / "model_comparisons"
    staged_cmp_root.mkdir(parents=True, exist_ok=True)
    ctx.log("Running candidate model comparison & SHAP pipeline in staging...")

    if runner is not None:
        staged_cmp_dir = runner(ctx, staged_cmp_root)
    else:
        repo_root = Path(__file__).resolve().parents[3]
        script = repo_root / "scripts" / "build_unified_price_model_comparison.py"
        if not script.is_file():
            raise RuntimeError("scripts/build_unified_price_model_comparison.py not found.")
        _run_fixed_script(
            ctx,
            [
                str(script),
                "--output-root",
                str(staged_cmp_root),
            ],
        )
        candidates = sorted(
            p for p in staged_cmp_root.iterdir() if p.is_dir() and p.name.startswith("CMP-")
        )
        if not candidates:
            raise PackPromotionError("Comparison pipeline did not produce a CMP-* directory.")
        staged_cmp_dir = candidates[-1]

    promoted = promote_verified_pack(
        staged_pack_dir=staged_cmp_dir,
        target_root=ctx.runs_root / "model_comparisons",
        verifier=_verify_staged_comparison_dir,
        cancel_check=ctx.is_cancel_requested,
    )
    ctx.log(
        f"Verified and promoted candidate comparison {promoted.name} "
        "(manual admin promotion required to make active)."
    )
    return {
        "candidate_comparison_run_id": promoted.name,
        "promoted_to_active": False,
    }


def _default_rebuild_experiment_pack_handler(
    ctx: JobContext,
    *,
    builder: Callable[[JobContext, Path], Path] | None = None,
) -> dict[str, Any]:
    """Rebuild offline experiment comparison pack (EXP-*) in staging, verify SHA-256, promote."""
    from paisa.experiments.results_pack import (
        build_experiment_comparison_pack,
        verify_experiment_comparison_pack,
    )

    staged_exp_root = ctx.staging_dir / "experiment_comparisons"
    staged_exp_root.mkdir(parents=True, exist_ok=True)
    ctx.log("Rebuilding offline experiment comparison pack in staging...")

    if builder is not None:
        staged_pack = builder(ctx, staged_exp_root)
    else:
        exp_dir_raw = os.getenv("PAISA_EXPERIMENT_SOURCE_DIR")
        if not exp_dir_raw or not Path(exp_dir_raw).is_dir():
            raise RuntimeError(
                "PAISA_EXPERIMENT_SOURCE_DIR is not configured for offline experiment pack rebuild."
            )
        manifest = build_experiment_comparison_pack(
            experiment_dir=Path(exp_dir_raw),
            output_root=staged_exp_root,
        )
        staged_pack = staged_exp_root / manifest["run_id"]

    promoted = promote_verified_pack(
        staged_pack_dir=staged_pack,
        target_root=ctx.runs_root / "experiment_comparisons",
        verifier=verify_experiment_comparison_pack,
        cancel_check=ctx.is_cancel_requested,
    )
    ctx.log(f"Verified and promoted experiment pack {promoted.name}.")
    return {"experiment_pack_id": promoted.name}


class JobWorker:
    """Single-job worker executing only fixed ``JobType`` handlers."""

    def __init__(
        self,
        *,
        store: ControlStore,
        secrets: EncryptedSecretsStore,
        runs_root: Path,
        handlers: dict[JobType, JobHandler] | None = None,
    ) -> None:
        self.store = store
        self.secrets = secrets
        self.runs_root = Path(runs_root)
        self.handlers: dict[JobType, JobHandler] = {
            JobType.REBUILD_FORECAST_ONLY: _default_rebuild_forecast_handler,
            JobType.REFRESH_PRICES_AND_FORECAST: _default_refresh_prices_and_forecast_handler,
            JobType.REFRESH_NEWS: _default_refresh_news_handler,
            JobType.RUN_COMPARISON_AND_SHAP: _default_run_comparison_and_shap_handler,
            JobType.REBUILD_EXPERIMENT_PACK: _default_rebuild_experiment_pack_handler,
        }
        if handlers:
            self.handlers.update(handlers)

    def recover_stale_jobs(self) -> list[str]:
        """Recover any jobs left in ``running`` state after a worker crash."""
        return self.store.recover_stale_running_jobs()

    def run_once(self) -> dict[str, Any] | None:
        """Claim and run at most one queued job. Returns final job dict or ``None``."""
        job = self.store.claim_next_queued_job()
        if job is None:
            return None

        job_id = job["job_id"]
        staging_dir = self.runs_root / "_staging" / job_id
        staging_dir.mkdir(parents=True, exist_ok=True)
        ctx = JobContext(
            job=job,
            store=self.store,
            secrets=self.secrets,
            runs_root=self.runs_root,
            staging_dir=staging_dir,
        )

        try:
            job_type = JobType(job["job_type"])
            handler = self.handlers[job_type]
            ctx.log(f"Starting job {job_id} ({job_type.value}).")
            if ctx.is_cancel_requested():
                raise JobCancelledError("Job cancelled before handler started.")
            summary = handler(ctx)
            ctx.log(f"Completed job {job_id} successfully.")
            return self.store.complete_job(job_id, status="succeeded", summary=summary)
        except JobCancelledError as exc:
            msg = self.secrets.scrub_secrets(str(exc))
            ctx.log(msg, level="WARNING")
            return self.store.complete_job(job_id, status="cancelled", error_message=msg)
        except Exception as exc:
            err = self.secrets.scrub_secrets(str(exc))
            ctx.log(f"Job failed: {err}", level="ERROR")
            return self.store.complete_job(job_id, status="failed", error_message=err)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def run_forever(self, *, poll_interval_seconds: float = 2.0) -> None:
        from paisa.control.scheduler import PktScheduler

        self.recover_stale_jobs()
        scheduler = PktScheduler(self.store)
        while True:
            scheduler.tick()
            ran = self.run_once()
            if ran is None:
                time.sleep(poll_interval_seconds)


def utc_snapshot_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")
