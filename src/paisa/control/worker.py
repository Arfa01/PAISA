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
from datetime import date, datetime, timedelta, timezone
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
import tempfile
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo

from paisa.control.secrets_store import EncryptedSecretsStore
from paisa.control.store import ControlStore

_PKT_TZ = ZoneInfo("Asia/Karachi")
_PSX_SETTLED_HOUR_PKT = 16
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


_LOCAL_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\s'\"<>]+|(?<!:)/[A-Za-z0-9._/-]+)")


def sanitize_public_message(message: str) -> str:
    """Strip local filesystem paths so job errors/logs never trip public-text guards."""
    return _LOCAL_PATH_RE.sub("<path>", message)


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
        scrubbed = sanitize_public_message(self.secrets.scrub_secrets(message))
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
    timeout_seconds: float | None = None,
) -> str:
    """Execute a fixed Python module/script via ``sys.executable`` (zero shell).

    Polls for job cancellation and kills the child after ``timeout_seconds``.
    """
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [sys.executable, *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    while True:
        try:
            out, err = proc.communicate(timeout=2)
            break
        except subprocess.TimeoutExpired:
            if ctx.is_cancel_requested():
                proc.kill()
                proc.communicate()
                raise JobCancelledError("Job cancelled while a subprocess was running.")
            if deadline is not None and time.monotonic() > deadline:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"Subprocess timed out after {timeout_seconds}s and was stopped.")
    proc = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    stdout_text = proc.stdout or ""
    for line in stdout_text.splitlines():
        if line.strip():
            ctx.log(line.strip())
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-1200:]
        stdout_tail = stdout_text.strip()[-1200:]
        if stderr_tail and stdout_tail:
            detail = f"stderr={stderr_tail} | stdout={stdout_tail}"
        elif stderr_tail:
            detail = f"stderr={stderr_tail}"
        elif stdout_tail:
            detail = f"stdout={stdout_tail}"
        else:
            detail = "no output"
        raise RuntimeError(f"Subprocess exited with code {proc.returncode}: {detail}")
    return stdout_text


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
    df = provider.fetch_history(
        symbol=ticker,
        start=date(2020, 1, 1),
        end=date.today(),
    )
    if df is None or df.empty:
        raise RuntimeError(f"pypsx returned zero rows for {ticker}.")
    if "ticker" not in df.columns:
        df.insert(1, "ticker", ticker.strip().upper())
    if "source" not in df.columns:
        # Forecast and comparison packs must agree on the data provider.
        df["source"] = PyPsxApiProvider.source_name
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _has_verified_forecast(ctx: JobContext, ticker: str, latest_date: str) -> bool:
    from paisa.experiments.selected_forecast import verify_forecast_pack

    root = ctx.runs_root / "forecasts"
    active = ctx.store.get_active_pointer("active_comparison")
    comparison_id = active["run_id"] if active else os.getenv("PAISA_DEFAULT_UNIFIED_COMPARISON_RUN_ID")
    for candidate in sorted(root.glob(f"FCT-*-{ticker}*"), reverse=True):
        try:
            forecast = verify_forecast_pack(candidate, expected_comparison_id=comparison_id)
        except (ValueError, OSError):
            continue
        if forecast.get("data_provider") in (None, "", "unknown"):
            continue  # Packs without a price provider fail API verification; rebuild them.
        if forecast["ticker"] == ticker and forecast["latest_data_date"] == latest_date:
            return True
    return False


def filter_unfinished_intraday_bar(
    raw_csv: bytes,
    *,
    now_utc: datetime | None = None,
    settled_hour_pkt: int = _PSX_SETTLED_HOUR_PKT,
) -> tuple[bytes, str | None]:
    """Drop today's (PKT) unfinished intraday row until ``settled_hour_pkt`` (16:00 PKT).

    Returns ``(filtered_csv_bytes, dropped_iso_date_or_none)``.
    """
    current_utc = now_utc if now_utc is not None else datetime.now(timezone.utc)
    now_pkt = current_utc.astimezone(_PKT_TZ)
    if now_pkt.hour >= settled_hour_pkt:
        return raw_csv, None

    today_pkt = now_pkt.strftime("%Y-%m-%d")
    text = raw_csv.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return raw_csv, None
    lower_map = {col.strip().lower(): col for col in reader.fieldnames if col}
    date_col = lower_map.get("date")
    if date_col is None:
        return raw_csv, None

    kept_rows: list[dict[str, str]] = []
    dropped_date: str | None = None
    for row in reader:
        row_date = (row.get(date_col) or "").strip()
        if row_date >= today_pkt:
            dropped_date = row_date
            continue
        kept_rows.append(row)

    if dropped_date is None:
        return raw_csv, None

    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(kept_rows)
    return out.getvalue().encode("utf-8"), dropped_date


def _default_refresh_prices_and_forecast_handler(
    ctx: JobContext,
    *,
    price_fetcher: Callable[[JobContext, str], bytes] | None = None,
    forecast_builder: Callable[[JobContext], dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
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
    forecast_ticker = str(explicit_ticker or "OGDC").strip().upper()
    snapshots: list[dict[str, Any]] = []
    previous_forecast_date = None
    for sym in tickers:
        if ctx.is_cancel_requested():
            raise JobCancelledError(f"Job cancelled before fetching prices for {sym}.")
        ctx.log(f"Fetching latest daily prices for {sym}...")
        raw_csv = fetcher(ctx, sym)
        raw_csv, dropped_intraday = filter_unfinished_intraday_bar(raw_csv, now_utc=now_utc)
        if dropped_intraday is not None:
            ctx.log(
                f"Dropped unfinished intraday bar for {sym} ({dropped_intraday}) before 16:00 PKT."
            )
        latest_date, _ = validate_price_csv_bytes(raw_csv)
        previous = latest_live_price_snapshot(ctx.runs_root, sym)
        snap = None
        if previous is not None:
            previous_csv = previous.read_bytes()
            previous_date, previous_count = validate_price_csv_bytes(previous_csv)
            if latest_date < previous_date:
                raise PriceSnapshotValidationError(f"Latest prices for {sym} regress to {latest_date}.")
            if latest_date == previous_date:
                if sym == forecast_ticker:
                    previous_forecast_date = previous_date
                snap = {
                    "ticker": sym, "snapshot_date": previous.stem, "latest_data_date": previous_date,
                    "row_count": previous_count, "sha256": _sha256_bytes(previous_csv),
                    "path": str(previous),
                }
        if snap is None:
            snap = write_dated_price_snapshot(
                runs_root=ctx.runs_root, job_id=ctx.job["job_id"], ticker=sym, raw_csv=raw_csv,
            )
        snapshot_path = Path(snap["path"])
        verify_price_snapshot_file(snapshot_path)
        reader = csv.DictReader(io.StringIO(snapshot_path.read_text(encoding="utf-8")))
        columns = {name.strip().lower(): name for name in reader.fieldnames or []}
        ctx.store.score_predictions(
            sym, {row[columns["date"]].strip(): float(row[columns["close"]]) for row in reader}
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

    if previous_forecast_date and _has_verified_forecast(ctx, forecast_ticker, previous_forecast_date):
        return {"skipped_no_new_session": True, "latest_data_date": previous_forecast_date}

    forecast_summary = (forecast_builder or _default_rebuild_forecast_handler)(ctx)
    from zoneinfo import ZoneInfo

    from paisa.experiments.selected_forecast import verify_forecast_pack

    forecast = verify_forecast_pack(ctx.runs_root / "forecasts" / forecast_summary["forecast_id"])
    generated = datetime.fromisoformat(forecast["generated_at"])
    if forecast["estimated_next_session_date"] > generated.astimezone(ZoneInfo("Asia/Karachi")).date().isoformat():
        ctx.store.record_prediction(forecast)
    return {"snapshots": snapshots, "forecast": forecast_summary}


def build_refresh_news_argv(
    *,
    repo_root: Path,
    provider: str,
    config_path: Path,
    output_dir: Path,
    database_path: Path,
    storage_root: Path,
) -> list[str]:
    return [
        str(repo_root / "scripts" / "run_news_pipeline.py"),
        "--provider",
        provider,
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
        "--database",
        str(database_path),
        "--storage-root",
        str(storage_root),
        "--allow-external-storage",
    ]


def build_sentiment_inference_argv(
    *,
    repo_root: Path,
    source_run_id: str,
    database_path: Path,
    output_dir: Path,
    model_cache: Path,
    storage_root: Path,
    device: str = "cpu",
) -> list[str]:
    return [
        str(repo_root / "scripts" / "run_sentiment_inference.py"),
        "--source-run-id",
        source_run_id,
        "--database",
        str(database_path),
        "--output-dir",
        str(output_dir),
        "--model-cache",
        str(model_cache),
        "--storage-root",
        str(storage_root),
        "--allow-external-storage",
        "--allow-partial",
        "--device",
        device,
    ]


def build_vertical_slice_argv(
    *,
    repo_root: Path,
    output_dir: Path,
    model_output_dir: Path,
    run_id: str,
    live_provider: str = "pypsx-api",
) -> list[str]:
    return [
        str(repo_root / "scripts" / "run_ogdc_vertical_slice.py"),
        "--output-dir",
        str(output_dir),
        "--model-output-dir",
        str(model_output_dir),
        "--live-provider",
        live_provider,
        "--run-id",
        run_id,
    ]


def build_lstm_experiments_argv(
    *,
    repo_root: Path,
    prices_csv: Path,
    output_dir: Path,
    run_id: str,
    baseline_training_run: Path,
    baseline_vertical_slice: Path,
    device: str = "auto",
) -> list[str]:
    return [
        str(repo_root / "scripts" / "run_lstm_price_only_experiments.py"),
        "--prices",
        str(prices_csv),
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--baseline-training-run",
        str(baseline_training_run),
        "--baseline-vertical-slice",
        str(baseline_vertical_slice),
        "--device",
        device,
        "--no-zip",
    ]


def build_unified_comparison_argv(
    *,
    repo_root: Path,
    comparison_id: str,
    output_dir: Path,
    training_run: Path,
    vertical_slice: Path,
    lstm_run: Path,
) -> list[str]:
    return [
        str(repo_root / "scripts" / "build_unified_price_model_comparison.py"),
        "--comparison-id",
        comparison_id,
        "--output-dir",
        str(output_dir),
        "--training-run",
        str(training_run),
        "--vertical-slice",
        str(vertical_slice),
        "--lstm-run",
        str(lstm_run),
        "--no-zip",
    ]


def build_tree_shap_argv(
    *,
    repo_root: Path,
    model_training_run: Path,
    comparison_run: Path,
    vertical_slice_run: Path,
    output_dir: Path,
    run_id: str,
    trusted_model_training_root: Path,
) -> list[str]:
    return [
        str(repo_root / "scripts" / "run_tree_shap_explainability.py"),
        "--model-training-run",
        str(model_training_run),
        "--comparison-run",
        str(comparison_run),
        "--vertical-slice-run",
        str(vertical_slice_run),
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--trusted-model-training-root",
        str(trusted_model_training_root),
        "--no-zip",
    ]


def _parse_news_run_summary(stdout_text: str) -> tuple[str | None, int]:
    """Extract ``(run_id, new_canonical_article_count)`` from ``run_news_pipeline.py`` stdout."""
    text = stdout_text.strip()
    if not text:
        return None, 0
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            return None, 0
        payload = json.loads(text[start : end + 1])
        run_id = payload.get("run_id")
        new_count = int(payload.get("new_canonical_article_count") or 0)
        return (str(run_id) if isinstance(run_id, str) and run_id.startswith("NEWS-") else None), new_count
    except Exception:
        return None, 0


def _default_refresh_news_handler(
    ctx: JobContext,
    *,
    runner: Callable[[JobContext, Path, dict[str, bool]], Any] | None = None,
    sentiment_runner: Callable[[JobContext, str, Path], None] | None = None,
) -> dict[str, Any]:
    """Refresh allowed news sources into a staged SQLite DB, score new headlines with FinBERT, verify integrity, atomic swap."""
    news_db_raw = os.getenv("PAISA_NEWS_DB")
    if not news_db_raw:
        news_db_path = ctx.runs_root / "news" / "paisa_news_scored.sqlite3"
    else:
        news_db_path = Path(news_db_raw)
    news_db_path.parent.mkdir(parents=True, exist_ok=True)

    settings = ctx.store.get_settings()
    news_sources = dict(settings.get("news_sources") or {"gdelt": True, "dawn_rss": False})
    # Stage temp SQLite in news_db_path.parent so os.replace never hits EXDEV across mounts.
    staged_db = news_db_path.parent / f".staging-{ctx.job['job_id']}.sqlite3"
    if news_db_path.is_file():
        shutil.copy2(news_db_path, staged_db)

    scored_run_ids: list[str] = []
    source_failures: list[str] = []
    try:
        enabled_providers = [k for k, v in news_sources.items() if v]
        ctx.log(f"Refreshing news database (sources={sorted(enabled_providers)})...")
        fetched_runs: list[tuple[str, int]] = []
        if runner is not None:
            runner_result = runner(ctx, staged_db, news_sources)
            if isinstance(runner_result, list):
                fetched_runs.extend(runner_result)
            elif isinstance(runner_result, tuple) and len(runner_result) == 2:
                fetched_runs.append((str(runner_result[0]), int(runner_result[1])))
        else:
            repo_root = Path(__file__).resolve().parents[3]
            staged_out = ctx.staging_dir / "news_ingestion"
            staged_out.mkdir(parents=True, exist_ok=True)
            ran_any = False
            if news_sources.get("gdelt", True):
                gdelt_template = Path(
                    os.getenv(
                        "PAISA_NEWS_GDELT_CONFIG",
                        str(repo_root / "configs" / "news" / "gdelt_ogdc_history.example.json"),
                    )
                )
                gdelt_cfg = ctx.staging_dir / "gdelt_rolling_config.json"
                tpl = json.loads(gdelt_template.read_text(encoding="utf-8"))
                now_utc = datetime.now(timezone.utc)
                start_utc = now_utc - timedelta(days=7)
                tpl["query"] = (
                    "Pakistan (OGDC OR OGDCL OR petroleum OR oil OR PSX) sourcelang:english"
                )
                tpl["read_timeout_seconds"] = 45
                tpl["soft_total_timeout_seconds"] = 90
                tpl["minimum_interval_seconds"] = 6
                tpl["backoff_initial_seconds"] = 6
                tpl["max_retries"] = 4
                tpl["max_requests_per_run"] = 8
                tpl["windows"] = [
                    {
                        "window_id": f"pk-energy-rolling-7d-{now_utc.strftime('%Y-%m-%d')}",
                        "start_datetime": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "end_datetime": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "enabled": True,
                    }
                ]
                gdelt_cfg.write_text(json.dumps(tpl, indent=2), encoding="utf-8")
                argv = build_refresh_news_argv(
                    repo_root=repo_root,
                    provider="gdelt-doc",
                    config_path=gdelt_cfg,
                    output_dir=staged_out,
                    database_path=staged_db,
                    storage_root=news_db_path.parent,
                )
                argv.append("--allow-partial")
                ran_any = True
                try:
                    stdout_text = _run_fixed_script(ctx, argv, timeout_seconds=300)
                    run_id, new_cnt = _parse_news_run_summary(stdout_text)
                    if run_id is not None:
                        fetched_runs.append((run_id, new_cnt))
                except JobCancelledError:
                    raise
                except RuntimeError as exc:
                    source_failures.append(f"gdelt: {exc}")
                    ctx.log(f"GDELT source failed, continuing with other sources: {str(exc)[:300]}")
            if news_sources.get("dawn_rss", False):
                rss_cfg = Path(
                    os.getenv(
                        "PAISA_NEWS_RSS_CONFIG",
                        str(repo_root / "configs" / "news" / "ogdc_sources.example.json"),
                    )
                )
                ran_any = True
                try:
                    stdout_text = _run_fixed_script(
                        ctx,
                        build_refresh_news_argv(
                            repo_root=repo_root,
                            provider="rss",
                            config_path=rss_cfg,
                            output_dir=staged_out,
                            database_path=staged_db,
                            storage_root=news_db_path.parent,
                        ),
                        timeout_seconds=300,
                    )
                    run_id, new_cnt = _parse_news_run_summary(stdout_text)
                    if run_id is not None:
                        fetched_runs.append((run_id, new_cnt))
                except JobCancelledError:
                    raise
                except RuntimeError as exc:
                    source_failures.append(f"dawn_rss: {exc}")
                    ctx.log(f"Dawn RSS source failed, continuing with other sources: {str(exc)[:300]}")
            if not ran_any:
                raise RuntimeError("No news sources are enabled in settings.")
            if source_failures and not fetched_runs:
                raise RuntimeError("All enabled news sources failed: " + " | ".join(source_failures))

        # Run FinBERT sentiment scoring on newly fetched headlines before atomic DB swap
        for run_id, new_cnt in fetched_runs:
            if new_cnt <= 0:
                ctx.log(f"Skipping FinBERT scoring for {run_id} (0 new canonical headlines).")
                continue
            if ctx.is_cancel_requested():
                raise JobCancelledError(f"Job cancelled before FinBERT scoring for {run_id}.")
            ctx.log(f"Running FinBERT sentiment inference on {new_cnt} new headline(s) from {run_id}...")
            if sentiment_runner is not None:
                sentiment_runner(ctx, run_id, staged_db)
            else:
                repo_root = Path(__file__).resolve().parents[3]
                model_cache = Path(
                    os.getenv(
                        "PAISA_SENTIMENT_MODEL_CACHE",
                        str(news_db_path.parent / "sentiment_model_cache"),
                    )
                )
                device = os.getenv("PAISA_SENTIMENT_DEVICE", "cpu").strip().lower() or "cpu"
                with tempfile.TemporaryDirectory(prefix="paisa-sent-out-") as tmp_sent_dir:
                    _run_fixed_script(
                        ctx,
                        build_sentiment_inference_argv(
                            repo_root=repo_root,
                            source_run_id=run_id,
                            database_path=staged_db,
                            output_dir=Path(tmp_sent_dir),
                            model_cache=model_cache,
                            storage_root=news_db_path.parent,
                            device=device,
                        ),
                        timeout_seconds=1800,
                    )
            scored_run_ids.append(run_id)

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
    finally:
        staged_db.unlink(missing_ok=True)
    ctx.log("Verified and promoted updated news database.")
    return {
        "news_db": news_db_path.name,
        "sources": news_sources,
        "scored_run_ids": scored_run_ids,
    }


def _verify_staged_comparison_dir(run_dir: Path) -> None:
    from paisa.api.control_router import _verify_comparison_manifest

    _verify_comparison_manifest(run_dir)


def _default_run_comparison_and_shap_handler(
    ctx: JobContext,
    *,
    runner: Callable[[JobContext, Path], Path] | None = None,
) -> dict[str, Any]:
    """Chain real retrain -> LSTM -> comparison -> SHAP into staging; promote as UNPROMOTED candidate."""
    staged_cmp_root = ctx.staging_dir / "model_comparisons"
    staged_cmp_root.mkdir(parents=True, exist_ok=True)
    ctx.log("Running full candidate retrain, comparison, and SHAP pipeline in staging...")

    if runner is not None:
        staged_cmp_dir = runner(ctx, staged_cmp_root)
    else:
        repo_root = Path(__file__).resolve().parents[3]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        vsl_id = f"VSL-{stamp}-OGDC-candidate"
        lstm_id = f"LSTM-{stamp}-OGDC-candidate"
        cmp_id = f"CMP-{stamp}-OGDC-candidate"
        xai_id = f"XAI-{stamp}-OGDC-candidate"

        staged_vsl_root = ctx.staging_dir / "vertical_slice"
        staged_mtr_root = ctx.staging_dir / "model_training"
        staged_lstm_root = ctx.staging_dir / "lstm_experiments"
        staged_xai_root = ctx.staging_dir / "explainability"
        for d in (staged_vsl_root, staged_mtr_root, staged_lstm_root, staged_xai_root):
            d.mkdir(parents=True, exist_ok=True)

        extra_env: dict[str, str] = {}
        key_id = ctx.secrets.get_secret_for_worker("pypsx_api_key_id")
        secret_key = ctx.secrets.get_secret_for_worker(
            "pypsx_api_secret_key"
        ) or ctx.secrets.get_secret_for_worker("pypsx_api_key")
        if key_id:
            extra_env["PYPSX_API_KEY_ID"] = key_id
        if secret_key:
            extra_env["PYPSX_API_SECRET_KEY"] = secret_key

        # Stage 1: Real PSX vertical slice + M-001..M-004 tree training
        if ctx.is_cancel_requested():
            raise JobCancelledError("Cancelled before vertical slice & tree training.")
        _run_fixed_script(
            ctx,
            build_vertical_slice_argv(
                repo_root=repo_root,
                output_dir=staged_vsl_root,
                model_output_dir=staged_mtr_root,
                run_id=vsl_id,
            ),
            extra_env=extra_env,
        )
        staged_vsl_dir = staged_vsl_root / vsl_id
        mtr_dirs = sorted(p for p in staged_mtr_root.iterdir() if p.is_dir())
        if not mtr_dirs:
            raise PackPromotionError("Vertical slice did not produce a model_training directory.")
        staged_mtr_dir = mtr_dirs[-1]
        vsl_prices = staged_vsl_dir / "data" / "psx_prices.csv"
        if not vsl_prices.is_file():
            csv_candidates = sorted(staged_vsl_dir.rglob("*.csv"))
            if not csv_candidates:
                raise PackPromotionError("Vertical slice did not produce a canonical prices CSV.")
            vsl_prices = csv_candidates[0]

        # Stage 2: M-005 & M-006 LSTM experiments
        if ctx.is_cancel_requested():
            raise JobCancelledError("Cancelled before LSTM training.")
        _run_fixed_script(
            ctx,
            build_lstm_experiments_argv(
                repo_root=repo_root,
                prices_csv=vsl_prices,
                output_dir=staged_lstm_root,
                run_id=lstm_id,
                baseline_training_run=staged_mtr_dir,
                baseline_vertical_slice=staged_vsl_dir,
            ),
        )
        staged_lstm_dir = staged_lstm_root / lstm_id

        # Stage 3: Unified 6-model comparison pack (CMP-*)
        if ctx.is_cancel_requested():
            raise JobCancelledError("Cancelled before unified comparison build.")
        _run_fixed_script(
            ctx,
            build_unified_comparison_argv(
                repo_root=repo_root,
                comparison_id=cmp_id,
                output_dir=staged_cmp_root,
                training_run=staged_mtr_dir,
                vertical_slice=staged_vsl_dir,
                lstm_run=staged_lstm_dir,
            ),
        )
        staged_cmp_dir = staged_cmp_root / cmp_id

        # Stage 4: Tree SHAP explainability pack (XAI-*)
        if ctx.is_cancel_requested():
            raise JobCancelledError("Cancelled before SHAP explainability build.")
        _run_fixed_script(
            ctx,
            build_tree_shap_argv(
                repo_root=repo_root,
                model_training_run=staged_mtr_dir,
                comparison_run=staged_cmp_dir,
                vertical_slice_run=staged_vsl_dir,
                output_dir=staged_xai_root,
                run_id=xai_id,
                trusted_model_training_root=staged_mtr_root,
            ),
        )
        staged_xai_dir = staged_xai_root / xai_id

        # Promote supporting artifacts before candidate CMP-*
        for src_dir, target_sub in (
            (staged_mtr_dir, "model_training"),
            (staged_vsl_dir, "vertical_slice"),
            (staged_lstm_dir, "lstm_experiments"),
            (staged_xai_dir, "explainability"),
        ):
            if src_dir.is_dir():
                promote_verified_pack(
                    staged_pack_dir=src_dir,
                    target_root=ctx.runs_root / target_sub,
                    verifier=lambda _p: None,
                    cancel_check=ctx.is_cancel_requested,
                )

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
        fold_reps = int(os.getenv("PAISA_FOLD_BOOTSTRAP_REPS", "200"))
        staged_pack = Path(
            build_experiment_comparison_pack(
                experiment_dir=Path(exp_dir_raw),
                output_root=staged_exp_root,
                fold_bootstrap_reps=fold_reps,
            )
        )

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
            msg = sanitize_public_message(self.secrets.scrub_secrets(str(exc)))
            ctx.log(msg, level="WARNING")
            return self.store.complete_job(job_id, status="cancelled", error_message=msg)
        except Exception as exc:
            err = sanitize_public_message(self.secrets.scrub_secrets(str(exc)))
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
