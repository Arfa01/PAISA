"""Walk-forward sentiment vs price-only experiment (Task 1).

Evaluates three feature arms on identical trading dates and model settings:
  - ``price_only``: 19 backward-looking technical features
  - ``price_plus_counts``: 19 technical + 9 news volume/presence/decay features
  - ``price_plus_news``: 19 technical + 15 full news features (counts + FinBERT)

Supports both single-stock (OGDC) and pooled multi-stock (OGDC, PPL, MARI, POL)
expanding walk-forward evaluation across calendar years (2022-2026), with:
  - primary label: ``close_to_close`` (close[D] > close[D-1])
  - secondary label: ``open_to_close`` (close[D] > open[D])
  - all 6 project models: M-001..M-004 (trees) and M-005..M-006 (LSTMs)
  - baselines: majority class, previous-day direction, buy-and-hold
  - paired tests: exact McNemar's test + moving-block bootstrap (by date)

TensorFlow is imported lazily only when LSTM models are requested, keeping the
CPU-only API/test environment TensorFlow-free.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import gzip
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.preprocessing import StandardScaler

from paisa.experiments.experiment_config import (
    RANDOM_SEED,
    RF_CONFIGS,
    XGB_CONFIGS,
)
from paisa.experiments.training_features import TECHNICAL_FEATURE_COLUMNS
from paisa.features import build_features
from paisa.sentiment.gdelt_features import (
    ClassifiedHeadline,
    DEFAULT_CUTOFF_PKT,
    build_daily_news_features,
    join_news_to_price_rows,
    news_feature_columns,
)

ACADEMIC_DISCLAIMER = "Academic simulation; not financial advice."
TREE_MODELS: tuple[str, ...] = ("M-001", "M-002", "M-003", "M-004")
LSTM_MODELS: tuple[str, ...] = ("M-005", "M-006")
ALL_MODELS: tuple[str, ...] = TREE_MODELS + LSTM_MODELS
ARMS: tuple[str, ...] = (
    "price_only",
    "price_plus_counts",
    "price_plus_news",
    "price_plus_macro",
    "price_plus_macro_plus_news",
)
MACRO_FEATURE_COLUMNS: tuple[str, ...] = (
    "brent_ret_1d",
    "brent_ret_5d",
    "usdpkr_ret_1d",
    "usdpkr_ret_5d",
)
LABELS: tuple[str, ...] = ("close_to_close", "open_to_close")
REPEATED_HOLDOUT_START = date(2026, 1, 23)
REPEATED_HOLDOUT_END = date(2026, 12, 11)


def arm_feature_columns(arm: str) -> tuple[str, ...]:
    base = tuple(TECHNICAL_FEATURE_COLUMNS)
    if arm == "price_only":
        return base
    if arm == "price_plus_counts":
        return base + news_feature_columns(include_sentiment=False)
    if arm == "price_plus_news":
        return base + news_feature_columns(include_sentiment=True)
    if arm == "price_plus_macro":
        return base + MACRO_FEATURE_COLUMNS
    if arm == "price_plus_macro_plus_news":
        return base + MACRO_FEATURE_COLUMNS + news_feature_columns(include_sentiment=True)
    raise ValueError(f"Unknown experiment arm: {arm}")


def build_daily_macro_features(
    *,
    trading_days: Sequence[date],
    brent_df: pd.DataFrame,
    usdpkr_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal daily and 5-day changes for Brent crude and USD/PKR.

    For each PSX ``target_date = D``, only macro observations with
    ``macro_date < D`` (strictly before D, normally D-1 close published prior
    to 08:00 PKT on D) are visible.  Holidays are forward-filled; values are
    never backfilled.
    """

    sorted_days = sorted(dict.fromkeys(trading_days))
    if not sorted_days:
        raise ValueError("trading_days must not be empty")
    cal = pd.DataFrame({"target_date_ts": pd.to_datetime(sorted_days)})

    def _align_series(raw: pd.DataFrame, value_col: str, prefix: str) -> pd.DataFrame:
        s = raw[["date", value_col]].copy()
        s["macro_ts"] = pd.to_datetime(s["date"])
        s[value_col] = pd.to_numeric(s[value_col], errors="coerce")
        s = s.dropna(subset=["macro_ts", value_col]).sort_values("macro_ts").drop_duplicates(subset=["macro_ts"])
        # Strict backward as-of join with allow_exact_matches=False -> macro_date < target_date
        aligned = pd.merge_asof(
            cal,
            s[["macro_ts", value_col]],
            left_on="target_date_ts",
            right_on="macro_ts",
            direction="backward",
            allow_exact_matches=False,
        )
        level = aligned[value_col].astype(float)
        # Forward-fill holidays is implicit in merge_asof; NEVER backfill leading NaNs
        ret_1d = level.pct_change(periods=1, fill_method=None)
        ret_5d = level.pct_change(periods=5, fill_method=None)
        return pd.DataFrame(
            {
                f"{prefix}_ret_1d": ret_1d,
                f"{prefix}_ret_5d": ret_5d,
            }
        )

    brent_feats = _align_series(brent_df, "brent_usd", "brent")
    fx_feats = _align_series(usdpkr_df, "usdpkr", "usdpkr")
    out = pd.concat(
        [pd.DataFrame({"target_date": sorted_days}), brent_feats, fx_feats],
        axis=1,
    )
    return out


def load_deduped_headlines(path: Path) -> list[ClassifiedHeadline]:
    """Load pre-cleaned, 3-day deduplicated headlines from JSONL(.gz)."""

    from datetime import datetime

    opener = gzip.open if path.suffix == ".gz" else open
    items: list[ClassifiedHeadline] = []
    with opener(path, "rt", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append(
                ClassifiedHeadline(
                    title_id=str(row["title_id"]),
                    seen_utc=datetime.fromisoformat(str(row["seen_utc"])),
                    url=str(row["url"]),
                    source_domain=str(row["source_domain"]),
                    page_title=str(row["page_title"]),
                    v2_tone_overall=(
                        float(row["v2_tone_overall"])
                        if row.get("v2_tone_overall") is not None
                        else None
                    ),
                    match_ogdc=bool(row["match_ogdc"]),
                    match_ppl=bool(row["match_ppl"]),
                    match_mari=bool(row["match_mari"]),
                    match_pol=bool(row["match_pol"]),
                    match_sector_energy=bool(row["match_sector_energy"]),
                    match_macro_pk=bool(row["match_macro_pk"]),
                )
            )
    return items


def load_finbert_scores(path: Path) -> dict[str, float]:
    """Load FinBERT sentiment scores (prob_positive - prob_negative) keyed by title_id."""

    opener = gzip.open if path.suffix == ".gz" else open
    scores: dict[str, float] = {}
    with opener(path, "rt", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            scores[str(row["title_id"])] = float(row["sentiment_score"])
    return scores


def prepare_stock_experiment_frame(
    *,
    ticker: str,
    price_df: pd.DataFrame,
    headlines: Sequence[ClassifiedHeadline],
    title_scores: Mapping[str, float],
    brent_df: pd.DataFrame | None = None,
    usdpkr_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build leakage-safe feature + label + news frame for one stock.

    Each row has:
      - ``ticker``
      - ``feature_date`` (day D-1: all 19 technical features computed up to D-1)
      - ``target_date`` (day D: next observed trading session)
      - ``label_close_to_close`` = 1 if close[D] > close[D-1] else 0
      - ``label_open_to_close`` = 1 if close[D] > open[D] else 0
      - ``prev_close_to_close`` / ``prev_open_to_close`` (for previous-day baseline)
      - ``ret_close_to_close`` / ``ret_open_to_close`` (for buy-and-hold benchmark)
      - 19 technical features + 15 causal daily news features joined strictly on ``target_date``
    """

    df = price_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    for col in ("open", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "close", "volume"]).reset_index(drop=True)

    feat_in = df[["date", "open", "close", "volume"]].copy()
    feat_in["ticker"] = ticker.upper()
    feat_in["source"] = "pypsx_api"
    tech_df = build_features(feat_in).reset_index(drop=True)
    # build_features drops the last row (no next-day close) and warmup NaNs; align with df by date
    df_by_date = df.set_index("date")
    dates_list = list(df["date"].values)
    next_date_map = {dates_list[i]: dates_list[i + 1] for i in range(len(dates_list) - 1)}

    rows = tech_df.copy()
    rows["feature_date"] = pd.to_datetime(rows["date"]).dt.date
    rows["target_date"] = rows["feature_date"].map(next_date_map)
    rows = rows.dropna(subset=["target_date"]).reset_index(drop=True)

    next_close = rows["target_date"].map(lambda d: float(df_by_date.loc[d, "close"]))
    next_open = rows["target_date"].map(lambda d: float(df_by_date.loc[d, "open"]))
    curr_close = rows["feature_date"].map(lambda d: float(df_by_date.loc[d, "close"]))

    rows["ticker"] = ticker.upper()
    rows["label_close_to_close"] = (next_close > curr_close).astype(int)
    rows["label_open_to_close"] = (next_close > next_open).astype(int)
    rows["ret_close_to_close"] = (next_close / curr_close) - 1.0
    rows["ret_open_to_close"] = (next_close / next_open) - 1.0

    # Previous-day realized direction known at D-1 close (strictly causal)
    rows["prev_close_to_close"] = rows["label_close_to_close"].shift(1)
    rows["prev_open_to_close"] = rows["label_open_to_close"].shift(1)

    rows = rows.dropna(subset=list(TECHNICAL_FEATURE_COLUMNS) + ["prev_close_to_close"]).reset_index(drop=True)
    rows["prev_close_to_close"] = rows["prev_close_to_close"].astype(int)
    rows["prev_open_to_close"] = rows["prev_open_to_close"].astype(int)

    all_trading_days = list(df["date"].values)
    news_df = build_daily_news_features(
        ticker=ticker.upper(),
        trading_days=all_trading_days,
        headlines=headlines,
        title_scores=title_scores,
        cutoff_pkt=DEFAULT_CUTOFF_PKT,
    )
    joined = join_news_to_price_rows(rows, news_df, feature_date_col="feature_date", target_date_col="target_date")
    if brent_df is not None and usdpkr_df is not None:
        macro_df = build_daily_macro_features(
            trading_days=all_trading_days,
            brent_df=brent_df,
            usdpkr_df=usdpkr_df,
        )
        joined = join_news_to_price_rows(
            joined, macro_df, feature_date_col="feature_date", target_date_col="target_date"
        )
    return joined


def build_tree_estimator(model_id: str) -> Any:
    if model_id == "M-001":
        return RandomForestClassifier(**dict(RF_CONFIGS["CFG-A"]))
    if model_id == "M-002":
        return RandomForestClassifier(**dict(RF_CONFIGS["CFG-B"]))
    if model_id == "M-003":
        return RandomForestClassifier(**dict(RF_CONFIGS["CFG-C"]))
    if model_id == "M-004":
        from xgboost import XGBClassifier

        return XGBClassifier(**dict(XGB_CONFIGS["XGB-CPU"]))
    raise ValueError(f"Unsupported tree model_id: {model_id}")


def exact_mcnemar_test(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing model B (news) vs model A (price)."""

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b_only_right = int(np.sum((~correct_a) & correct_b))  # news right, price wrong
    a_only_right = int(np.sum(correct_a & (~correct_b)))  # price right, news wrong
    n = b_only_right + a_only_right
    if n == 0:
        p_value = 1.0
    else:
        k = min(b_only_right, a_only_right)
        # Exact two-sided binomial tail P(X <= k) * 2 under p = 0.5 using log-space
        tail = 0.0
        for i in range(k + 1):
            log_p = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)
            tail += math.exp(log_p)
        p_value = min(1.0, 2.0 * tail)
    return {
        "news_right_price_wrong": b_only_right,
        "price_right_news_wrong": a_only_right,
        "discordant_pairs": n,
        "p_value": float(p_value),
    }


def moving_block_bootstrap_diff(
    *,
    dates: Sequence[date],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_size: int = 10,
    n_boot: int = 2_000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Date-synchronized moving-block bootstrap for balanced accuracy difference (B - A)."""

    df = pd.DataFrame(
        {"d": list(dates), "y": y_true, "a": pred_a, "b": pred_b}
    )
    unique_dates = sorted(df["d"].unique())
    n_dates = len(unique_dates)
    if n_dates < block_size:
        block_size = max(1, n_dates)

    # Group row indices by date so pooled stocks are resampled together on the same days
    date_to_idx: list[np.ndarray] = [
        df.index[df["d"] == d].to_numpy() for d in unique_dates
    ]

    def _bal_acc(y: np.ndarray, p: np.ndarray) -> float:
        if len(np.unique(y)) < 2:
            return float(accuracy_score(y, p))
        return float(balanced_accuracy_score(y, p))

    obs_diff = _bal_acc(y_true, pred_b) - _bal_acc(y_true, pred_a)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n_dates / block_size))
    max_start = max(1, n_dates - block_size + 1)

    diffs = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sampled_date_positions: list[int] = []
        for s in starts:
            sampled_date_positions.extend(range(int(s), min(n_dates, int(s) + block_size)))
        sampled_date_positions = sampled_date_positions[:n_dates]
        row_idx = np.concatenate([date_to_idx[pos] for pos in sampled_date_positions])
        diffs[b_idx] = _bal_acc(y_true[row_idx], pred_b[row_idx]) - _bal_acc(
            y_true[row_idx], pred_a[row_idx]
        )

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value: fraction of bootstrap distribution crossing zero
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "observed_diff_bal_acc": float(obs_diff),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_two_sided,
        "block_size_days": int(block_size),
        "n_boot": int(n_boot),
    }


def classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    bal_acc = (
        float(balanced_accuracy_score(y_true, y_pred))
        if len(np.unique(y_true)) >= 2
        else float(accuracy_score(y_true, y_pred))
    )
    mcc = (
        float(matthews_corrcoef(y_true, y_pred))
        if len(np.unique(y_true)) >= 2 and len(np.unique(y_pred)) >= 2
        else 0.0
    )
    return {
        "rows": int(len(y_true)),
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pred_up_rate": float(np.mean(y_pred)),
        "actual_up_rate": float(np.mean(y_true)),
    }


def walk_forward_years(df: pd.DataFrame, *, first_test_year: int = 2022) -> list[int]:
    years = sorted({d.year for d in df["target_date"]})
    return [y for y in years if y >= first_test_year]


def run_tree_walk_forward(
    df: pd.DataFrame,
    *,
    label_name: str,
    model_id: str,
    arm: str,
    first_test_year: int = 2022,
) -> pd.DataFrame:
    """Run expanding yearly walk-forward for one tree model and one arm."""

    label_col = f"label_{label_name}"
    feature_cols = list(arm_feature_columns(arm))
    test_years = walk_forward_years(df, first_test_year=first_test_year)
    if not test_years:
        raise ValueError("No walk-forward test years available")

    fold_preds: list[pd.DataFrame] = []
    for test_year in test_years:
        train_mask = df["target_date"].map(lambda d: d.year < test_year)
        test_mask = df["target_date"].map(lambda d: d.year == test_year)
        train_df = df.loc[train_mask]
        test_df = df.loc[test_mask]
        if train_df.empty or test_df.empty:
            continue

        # Strict leakage guard: max training target_date < min test target_date
        assert train_df["target_date"].max() < test_df["target_date"].min()

        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(train_df[feature_cols].to_numpy(dtype=float))
        x_test = imputer.transform(test_df[feature_cols].to_numpy(dtype=float))
        y_train = train_df[label_col].to_numpy(dtype=int)

        estimator = build_tree_estimator(model_id)
        estimator.fit(x_train, y_train)
        probs = estimator.predict_proba(x_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        fold_out = pd.DataFrame(
            {
                "ticker": test_df["ticker"].values,
                "feature_date": test_df["feature_date"].values,
                "target_date": test_df["target_date"].values,
                "test_year": test_year,
                "y_true": test_df[label_col].to_numpy(dtype=int),
                "prob_up": probs.astype(float),
                "y_pred": preds.astype(int),
                "majority_pred": int(np.mean(y_train) >= 0.5),
                "prev_dir_pred": test_df[f"prev_{label_name}"].to_numpy(dtype=int),
                "ret": test_df[f"ret_{label_name}"].to_numpy(dtype=float),
            }
        )
        fold_preds.append(fold_out)

    return pd.concat(fold_preds, ignore_index=True)


def _build_per_stock_sequences(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    label_col: str,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build 3D LSTM sequences strictly within each stock (never crossing tickers)."""

    xs: list[np.ndarray] = []
    ys: list[int] = []
    meta_rows: list[dict[str, Any]] = []

    for ticker, grp in df.groupby("ticker", sort=True):
        grp = grp.sort_values("target_date").reset_index(drop=True)
        vals = grp[list(feature_cols)].to_numpy(dtype=np.float32)
        labels = grp[label_col].to_numpy(dtype=int)
        if len(grp) < sequence_length:
            continue
        for end_idx in range(sequence_length - 1, len(grp)):
            xs.append(vals[end_idx - sequence_length + 1 : end_idx + 1])
            ys.append(int(labels[end_idx]))
            row = grp.iloc[end_idx]
            meta_rows.append(
                {
                    "ticker": str(ticker),
                    "feature_date": row["feature_date"],
                    "target_date": row["target_date"],
                    "prev_dir_pred": int(row[f"prev_{label_col.removeprefix('label_')}"]),
                    "ret": float(row[f"ret_{label_col.removeprefix('label_')}"]),
                }
            )
    if not xs:
        raise ValueError("No LSTM sequences could be constructed")
    return np.stack(xs, axis=0), np.asarray(ys, dtype=int), pd.DataFrame(meta_rows)


def run_lstm_walk_forward(
    df: pd.DataFrame,
    *,
    label_name: str,
    model_id: str,
    arm: str,
    first_test_year: int = 2022,
) -> tuple[pd.DataFrame, list[float]]:
    """Run expanding yearly walk-forward for M-005 or M-006 (lazy TensorFlow import)."""

    import time
    import tensorflow as tf
    from paisa.experiments.lstm import build_lstm_model, set_lstm_determinism
    from paisa.experiments.lstm_runner import LSTM_VARIANTS_BY_ID

    variant = LSTM_VARIANTS_BY_ID[model_id]
    cfg = variant.training_config
    seq_len = cfg.sequence_length
    label_col = f"label_{label_name}"
    feature_cols = list(arm_feature_columns(arm))
    test_years = walk_forward_years(df, first_test_year=first_test_year)

    fold_preds: list[pd.DataFrame] = []
    fit_seconds: list[float] = []

    for test_year in test_years:
        train_mask = df["target_date"].map(lambda d: d.year < test_year)
        train_df = df.loc[train_mask].copy()
        test_df_raw = df.loc[df["target_date"].map(lambda d: d.year == test_year)].copy()
        if train_df.empty or test_df_raw.empty:
            continue

        assert train_df["target_date"].max() < test_df_raw["target_date"].min()

        # Fit imputer & scaler STRICTLY on training rows (< test_year)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train_raw = train_df[feature_cols].to_numpy(dtype=float)
        scaler.fit(imputer.fit_transform(x_train_raw))

        # Transform combined <= test_year frame using train-only imputer & scaler
        # so early test-year sequences can look back 19 sessions into late train-year
        upto_test = df.loc[df["target_date"].map(lambda d: d.year <= test_year)].copy()
        upto_test[feature_cols] = scaler.transform(
            imputer.transform(upto_test[feature_cols].to_numpy(dtype=float))
        )

        x_seq, y_seq, meta = _build_per_stock_sequences(
            upto_test,
            feature_cols=feature_cols,
            label_col=label_col,
            sequence_length=seq_len,
        )
        is_train_seq = meta["target_date"].map(lambda d: d.year < test_year).to_numpy()
        is_test_seq = meta["target_date"].map(lambda d: d.year == test_year).to_numpy()

        x_tr_all = x_seq[is_train_seq]
        y_tr_all = y_seq[is_train_seq]
        meta_tr_all = meta.loc[is_train_seq].reset_index(drop=True)
        x_te = x_seq[is_test_seq]
        y_te = y_seq[is_test_seq]
        meta_te = meta.loc[is_test_seq].reset_index(drop=True)

        # Chronological 85/15 inner split of training dates for early stopping
        tr_dates = sorted(meta_tr_all["target_date"].unique())
        val_cut_idx = max(1, int(len(tr_dates) * 0.85))
        val_start_date = tr_dates[min(val_cut_idx, len(tr_dates) - 1)]
        inner_tr_mask = (meta_tr_all["target_date"] < val_start_date).to_numpy()
        inner_va_mask = (meta_tr_all["target_date"] >= val_start_date).to_numpy()

        t0 = time.perf_counter()
        tf.keras.backend.clear_session()
        set_lstm_determinism(cfg.random_seed)
        model = build_lstm_model(cfg, len(feature_cols))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.patience,
                restore_best_weights=True,
            )
        ]
        model.fit(
            x_tr_all[inner_tr_mask],
            y_tr_all[inner_tr_mask],
            validation_data=(x_tr_all[inner_va_mask], y_tr_all[inner_va_mask]),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            shuffle=False,
            verbose=0,
            callbacks=callbacks,
        )
        probs = model.predict(x_te, batch_size=256, verbose=0).reshape(-1)
        fit_seconds.append(time.perf_counter() - t0)

        preds = (probs >= 0.5).astype(int)
        fold_out = pd.DataFrame(
            {
                "ticker": meta_te["ticker"].values,
                "feature_date": meta_te["feature_date"].values,
                "target_date": meta_te["target_date"].values,
                "test_year": test_year,
                "y_true": y_te,
                "prob_up": probs.astype(float),
                "y_pred": preds.astype(int),
                "majority_pred": int(np.mean(y_tr_all) >= 0.5),
                "prev_dir_pred": meta_te["prev_dir_pred"].to_numpy(dtype=int),
                "ret": meta_te["ret"].to_numpy(dtype=float),
            }
        )
        fold_preds.append(fold_out)

    return pd.concat(fold_preds, ignore_index=True), fit_seconds


def evaluate_baselines(pred_df: pd.DataFrame) -> dict[str, Any]:
    y_true = pred_df["y_true"].to_numpy(dtype=int)
    maj = classification_summary(y_true, pred_df["majority_pred"].to_numpy(dtype=int))
    prev = classification_summary(y_true, pred_df["prev_dir_pred"].to_numpy(dtype=int))

    # Buy-and-hold compounded return per ticker (averaged across tickers if pooled)
    bnh_returns: dict[str, float] = {}
    for ticker, grp in pred_df.groupby("ticker", sort=True):
        grp = grp.sort_values("target_date")
        compounded = float(np.prod(1.0 + grp["ret"].to_numpy(dtype=float)) - 1.0)
        bnh_returns[str(ticker)] = compounded
    mean_bnh = float(np.mean(list(bnh_returns.values()))) if bnh_returns else 0.0
    return {
        "majority_class": maj,
        "previous_day_direction": prev,
        "buy_and_hold_total_return_by_ticker": bnh_returns,
        "buy_and_hold_mean_total_return": mean_bnh,
    }
