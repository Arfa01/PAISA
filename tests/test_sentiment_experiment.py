"""Unit tests for walk-forward sentiment experiment mechanics and statistics."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from paisa.experiments.sentiment_experiment import (
    arm_feature_columns,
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
    assert len(p) == 19
    assert len(c) == 28
    assert len(n) == 34
    assert set(p).issubset(set(c))
    assert set(c).issubset(set(n))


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
