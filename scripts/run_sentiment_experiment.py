"""CLI runner for Task 1: walk-forward sentiment vs price-only experiment.

Usage:
  # 1) Run all four tree models (M-001..M-004) in paisa-test:
  python scripts/run_sentiment_experiment.py \
      --prices-dir /prices \
      --headlines /news/pk_energy_macro_2021_2026_deduped.jsonl.gz \
      --scores /news/finbert_title_scores.jsonl.gz \
      --output-dir /out \
      --models trees

  # 2) Time ONE LSTM fit first in paisa-lstm (required by Task 1 brief):
  python scripts/run_sentiment_experiment.py ... --time-one-lstm

  # 3) Run all LSTM models (M-005, M-006) in paisa-lstm:
  python scripts/run_sentiment_experiment.py ... --models lstms

Academic simulation; not financial advice.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from paisa.experiments.sentiment_experiment import (
    ACADEMIC_DISCLAIMER,
    ARMS,
    LABELS,
    LSTM_MODELS,
    REPEATED_HOLDOUT_END,
    REPEATED_HOLDOUT_START,
    TREE_MODELS,
    classification_summary,
    evaluate_baselines,
    exact_mcnemar_test,
    load_deduped_headlines,
    load_finbert_scores,
    moving_block_bootstrap_diff,
    prepare_stock_experiment_frame,
    run_lstm_walk_forward,
    run_tree_walk_forward,
)

SCOPES: dict[str, tuple[str, ...]] = {
    "OGDC": ("OGDC",),
    "POOLED": ("OGDC", "PPL", "MARI", "POL"),
}


def _build_scope_frames(
    *,
    prices_dir: Path,
    headlines_path: Path,
    scores_path: Path,
) -> dict[str, pd.DataFrame]:
    headlines = load_deduped_headlines(headlines_path)
    scores = load_finbert_scores(scores_path)
    per_stock: dict[str, pd.DataFrame] = {}
    for ticker in ("OGDC", "PPL", "MARI", "POL"):
        csv_path = prices_dir / f"{ticker}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing price CSV for {ticker}: {csv_path}")
        price_df = pd.read_csv(csv_path)
        per_stock[ticker] = prepare_stock_experiment_frame(
            ticker=ticker,
            price_df=price_df,
            headlines=headlines,
            title_scores=scores,
        )
    pooled = (
        pd.concat([per_stock[t] for t in ("OGDC", "PPL", "MARI", "POL")], ignore_index=True)
        .sort_values(["target_date", "ticker"])
        .reset_index(drop=True)
    )
    return {"OGDC": per_stock["OGDC"], "POOLED": pooled}


def _summarize_model_arms(
    preds_by_arm: dict[str, pd.DataFrame],
    *,
    scope: str,
    label_name: str,
    model_id: str,
) -> dict[str, Any]:
    ref = preds_by_arm["price_only"]
    y_true = ref["y_true"].to_numpy(dtype=int)
    dates = list(ref["target_date"].values)

    arm_metrics: dict[str, Any] = {}
    for arm in ARMS:
        df_arm = preds_by_arm[arm]
        assert list(df_arm["target_date"].values) == dates
        assert list(df_arm["ticker"].values) == list(ref["ticker"].values)
        arm_metrics[arm] = classification_summary(
            y_true, df_arm["y_pred"].to_numpy(dtype=int)
        )

    pred_price = ref["y_pred"].to_numpy(dtype=int)
    pred_news = preds_by_arm["price_plus_news"]["y_pred"].to_numpy(dtype=int)
    pred_counts = preds_by_arm["price_plus_counts"]["y_pred"].to_numpy(dtype=int)

    tests_news_vs_price = {
        "mcnemar": exact_mcnemar_test(y_true, pred_price, pred_news),
        "block_bootstrap": moving_block_bootstrap_diff(
            dates=dates, y_true=y_true, pred_a=pred_price, pred_b=pred_news
        ),
    }
    tests_counts_vs_price = {
        "mcnemar": exact_mcnemar_test(y_true, pred_price, pred_counts),
        "block_bootstrap": moving_block_bootstrap_diff(
            dates=dates, y_true=y_true, pred_a=pred_price, pred_b=pred_counts
        ),
    }

    # Repeated-evaluation slice on the old 219-day OGDC holdout (2026-01-23..2026-12-11)
    repeated_eval: dict[str, Any] | None = None
    if scope == "OGDC":
        mask = ref["target_date"].map(
            lambda d: REPEATED_HOLDOUT_START <= d <= REPEATED_HOLDOUT_END
        ).to_numpy()
        if int(mask.sum()) > 0:
            y_rep = y_true[mask]
            repeated_eval = {
                "note": "repeated evaluation on previously exposed 219-day OGDC holdout",
                "window": f"{REPEATED_HOLDOUT_START}..{REPEATED_HOLDOUT_END}",
                "arms": {
                    arm: classification_summary(
                        y_rep, preds_by_arm[arm]["y_pred"].to_numpy(dtype=int)[mask]
                    )
                    for arm in ARMS
                },
            }

    return {
        "scope": scope,
        "label": label_name,
        "model_id": model_id,
        "arms": arm_metrics,
        "tests_news_vs_price": tests_news_vs_price,
        "tests_counts_vs_price": tests_counts_vs_price,
        "repeated_evaluation_219d": repeated_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PAISA Task 1 sentiment experiment")
    parser.add_argument("--prices-dir", type=Path, required=True)
    parser.add_argument("--headlines", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        choices=("trees", "lstms", "all"),
        default="trees",
    )
    parser.add_argument(
        "--time-one-lstm",
        action="store_true",
        help="Time one LSTM fit (OGDC close_to_close M-005 price_plus_news, 5 folds) and estimate total runtime.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scope_frames = _build_scope_frames(
        prices_dir=args.prices_dir,
        headlines_path=args.headlines,
        scores_path=args.scores,
    )

    if args.time_one_lstm:
        t0 = time.perf_counter()
        _, fold_secs = run_lstm_walk_forward(
            scope_frames["OGDC"],
            label_name="close_to_close",
            model_id="M-005",
            arm="price_plus_news",
        )
        ogdc_5folds = time.perf_counter() - t0
        # Total LSTM runs: 2 models x 3 arms x 2 labels = 12 runs on OGDC + 12 runs on POOLED (~4x rows)
        est_ogdc_total = ogdc_5folds * 12
        est_pooled_total = ogdc_5folds * 3.5 * 12
        est_all_seconds = est_ogdc_total + est_pooled_total
        timing = {
            "one_fold_seconds": [round(s, 2) for s in fold_secs],
            "ogdc_one_run_5folds_seconds": round(ogdc_5folds, 2),
            "estimated_ogdc_all_12_runs_minutes": round(est_ogdc_total / 60.0, 1),
            "estimated_pooled_all_12_runs_minutes": round(est_pooled_total / 60.0, 1),
            "estimated_total_all_24_runs_minutes": round(est_all_seconds / 60.0, 1),
        }
        print(json.dumps(timing, indent=2))
        (args.output_dir / "lstm_timing_estimate.json").write_text(
            json.dumps(timing, indent=2) + "\n", encoding="utf-8"
        )
        return

    selected_models = (
        TREE_MODELS
        if args.models == "trees"
        else LSTM_MODELS
        if args.models == "lstms"
        else TREE_MODELS + LSTM_MODELS
    )

    results: list[dict[str, Any]] = []
    baselines: dict[str, Any] = {}
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for scope, df in scope_frames.items():
        for label_name in LABELS:
            for model_id in selected_models:
                preds_by_arm: dict[str, pd.DataFrame] = {}
                for arm in ARMS:
                    t0 = time.perf_counter()
                    if model_id in TREE_MODELS:
                        pred_df = run_tree_walk_forward(
                            df, label_name=label_name, model_id=model_id, arm=arm
                        )
                    else:
                        pred_df, _ = run_lstm_walk_forward(
                            df, label_name=label_name, model_id=model_id, arm=arm
                        )
                    dt = time.perf_counter() - t0
                    preds_by_arm[arm] = pred_df
                    pred_df.to_csv(
                        pred_dir / f"{scope}_{label_name}_{model_id}_{arm}.csv.gz",
                        index=False,
                        compression="gzip",
                    )
                    m = classification_summary(
                        pred_df["y_true"].to_numpy(dtype=int),
                        pred_df["y_pred"].to_numpy(dtype=int),
                    )
                    print(
                        f"[{scope} | {label_name} | {model_id} | {arm}] "
                        f"n={m['rows']} bal_acc={m['balanced_accuracy']:.4f} "
                        f"mcc={m['mcc']:+.4f} acc={m['accuracy']:.4f} ({dt:.1f}s)",
                        flush=True,
                    )

                base_key = f"{scope}:{label_name}"
                if base_key not in baselines:
                    baselines[base_key] = evaluate_baselines(preds_by_arm["price_only"])

                entry = _summarize_model_arms(
                    preds_by_arm, scope=scope, label_name=label_name, model_id=model_id
                )
                results.append(entry)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_group": args.models,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "baselines": baselines,
        "results": results,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
    out_file = args.output_dir / f"results_{args.models}.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
