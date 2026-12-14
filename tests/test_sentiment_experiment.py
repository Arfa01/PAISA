"""Unit tests for walk-forward sentiment experiment mechanics and statistics."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from paisa.experiments.sentiment_experiment import (
    arm_feature_columns,
    build_daily_macro_features,
    exact_mcnemar_test,
    moving_block_bootstrap_diff,
    prepare_stock_experiment_frame,
    run_tree_walk_forward,
)
from paisa.sentiment.gdelt_features import (
    classify_and_deduplicate_rows,
    compute_title_id,
)


def _synthetic_prices(start: date, n_days: int, *, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=n_days))
    opens = closes * (1.0 + rng.normal(0.0, 0.005, size=n_days))
    volumes = rng.integers(100_000, 1_000_000, size=n_days)
    return pd.DataFrame(
        {"date": dates, "open": opens, "close": closes, "volume": volumes}
    )


def test_arm_feature_columns_strict_nesting():
    p = arm_feature_columns("price_only")
    c = arm_feature_columns("price_plus_counts")
    n = arm_feature_columns("price_plus_news")
    m = arm_feature_columns("price_plus_macro")
    mn = arm_feature_columns("price_plus_macro_plus_news")
    assert len(p) == 19
    assert len(c) == 28
    assert len(n) == 34
    assert len(m) == 23
    assert len(mn) == 38
    assert set(p).issubset(set(c))
    assert set(c).issubset(set(n))
    assert set(p).issubset(set(m))
    assert set(m).issubset(set(mn))
    assert set(n).issubset(set(mn))


def test_macro_features_no_same_day_leakage_forward_fill_no_backfill():
    # PSX trading days (Tue Jan 9 through Thu Jan 18)
    trading_days = [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 8),
        date(2024, 1, 9),
        date(2024, 1, 10),  # suppose Jan 9 is a Brent holiday (missing), Jan 10 has a giant jump
        date(2024, 1, 11),
    ]
    brent_base = pd.DataFrame(
        [
            {"date": date(2024, 1, 2), "brent_usd": 80.0},  # first observation starts Jan 2 (Jan 2 target must NOT backfill!)
            {"date": date(2024, 1, 3), "brent_usd": 82.0},
            {"date": date(2024, 1, 4), "brent_usd": 81.0},
            {"date": date(2024, 1, 5), "brent_usd": 83.0},
            {"date": date(2024, 1, 8), "brent_usd": 84.0},
            # Jan 9 missing (holiday -> forward-filled for target Jan 10)
            {"date": date(2024, 1, 10), "brent_usd": 120.0},  # same-day jump on Jan 10 -> MUST NOT leak into target Jan 10!
        ]
    )
    usdpkr_base = pd.DataFrame(
        [
            {"date": date(2024, 1, 1), "usdpkr": 280.0},
            {"date": date(2024, 1, 2), "usdpkr": 281.0},
            {"date": date(2024, 1, 3), "usdpkr": 282.0},
            {"date": date(2024, 1, 4), "usdpkr": 280.0},
            {"date": date(2024, 1, 5), "usdpkr": 279.0},
            {"date": date(2024, 1, 8), "usdpkr": 278.0},
            {"date": date(2024, 1, 9), "usdpkr": 278.5},
            {"date": date(2024, 1, 10), "usdpkr": 350.0},
        ]
    )
    df_base = build_daily_macro_features(
        trading_days=trading_days, brent_df=brent_base, usdpkr_df=usdpkr_base
    )

    # 1. Never backfill: target Jan 2 has no brent observation strictly before Jan 2 -> NaN
    row_jan2 = df_base.loc[df_base["target_date"] == date(2024, 1, 2)].iloc[0]
    assert np.isnan(row_jan2["brent_ret_1d"])

    # 2. Holiday forward-fill: Jan 9 missing -> target Jan 10 forward-fills Jan 8 (84.0), so ret_1d == 0.0
    row_jan10 = df_base.loc[df_base["target_date"] == date(2024, 1, 10)].iloc[0]
    assert row_jan10["brent_ret_1d"] == pytest.approx(0.0)

    # 3. Same-day/future invariance: mutating Jan 10 Brent & USD/PKR MUST NOT change rows <= Jan 10
    brent_mut = brent_base.copy()
    brent_mut.loc[brent_mut["date"] == date(2024, 1, 10), "brent_usd"] = 500.0
    usdpkr_mut = usdpkr_base.copy()
    usdpkr_mut.loc[usdpkr_mut["date"] == date(2024, 1, 10), "usdpkr"] = 999.0
    df_mut = build_daily_macro_features(
        trading_days=trading_days, brent_df=brent_mut, usdpkr_df=usdpkr_mut
    )
    past_base = df_base.loc[df_base["target_date"] <= date(2024, 1, 10)].reset_index(drop=True)
    past_mut = df_mut.loc[df_mut["target_date"] <= date(2024, 1, 10)].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_base, past_mut)

    # 4. Jan 10's jump DOES arrive on target Jan 11 (next day)
    row_jan11 = df_base.loc[df_base["target_date"] == date(2024, 1, 11)].iloc[0]
    assert row_jan11["brent_ret_1d"] == pytest.approx((120.0 / 84.0) - 1.0)


def test_walk_forward_tree_identical_dates_and_no_future_leakage():
    prices = _synthetic_prices(date(2021, 1, 4), 520)  # spans 2021..2022
    rows = [
        {
            "gdelt_date": "20220210020000",
            "url": "https://dawn.com/a",
            "source_domain": "dawn.com",
            "v2_tone": "1.0,1.0,0.0",
            "v2_organizations": "",
            "page_title": "OGDC announces strong quarterly earnings",
        }
    ]
    headlines = classify_and_deduplicate_rows(rows)
    scores = {compute_title_id("OGDC announces strong quarterly earnings"): 0.9}
    frame = prepare_stock_experiment_frame(
        ticker="OGDC", price_df=prices, headlines=headlines, title_scores=scores
    )
    assert (frame["feature_date"] < frame["target_date"]).all()

    p_only = run_tree_walk_forward(
        frame, label_name="close_to_close", model_id="M-001", arm="price_only"
    )
    p_news = run_tree_walk_forward(
        frame, label_name="close_to_close", model_id="M-001", arm="price_plus_news"
    )
    assert list(p_only["target_date"]) == list(p_news["target_date"])
    assert set(p_only["test_year"].unique()) == {2022}


def test_mcnemar_and_block_bootstrap_detect_clear_improvement():
    n = 200
    y = np.array([i % 2 for i in range(n)], dtype=int)
    # Model A gets 50% right; Model B gets 85% right
    pred_a = np.zeros(n, dtype=int)
    pred_b = y.copy()
    pred_b[:30] = 1 - pred_b[:30]

    mc = exact_mcnemar_test(y, pred_a, pred_b)
    assert mc["p_value"] < 1e-6
    assert mc["news_right_price_wrong"] > mc["price_right_news_wrong"]

    dates = [date(2022, 1, 1) + timedelta(days=i) for i in range(n)]
    boot = moving_block_bootstrap_diff(
        dates=dates, y_true=y, pred_a=pred_a, pred_b=pred_b, block_size=5, n_boot=500
    )
    assert boot["observed_diff_bal_acc"] == pytest.approx(0.35, abs=0.01)
    assert boot["ci_95_low"] > 0.0
    assert boot["p_value"] < 0.01
