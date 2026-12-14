"""CLI runner for Task 1: walk-forward sentiment & macro vs price-only experiment.

Supports 5 arms on identical dates, models, seeds, and splits:
  - A: ``price_only``
  - B: ``price_plus_counts``
  - C: ``price_plus_news``
  - D: ``price_plus_macro`` (Brent crude + USD/PKR)
  - E: ``price_plus_macro_plus_news`` (Brent + USD/PKR + news)

Reuses existing per-arm prediction CSVs under ``--output-dir/predictions/``
when ``--reuse-predictions`` is passed so Arms D & E can be added cleanly
without recomputing Arms A, B, C.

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


def _build_scope_frames(
    *,
    prices_dir: Path,
    headlines_path: Path,
    scores_path: Path,
    macro_dir: Path | None,
) -> dict[str, pd.DataFrame]:
    headlines = load_deduped_headlines(headlines_path)
    scores = load_finbert_scores(scores_path)
    brent_df = None
    usdpkr_df = None
    if macro_dir is not None:
        brent_df = pd.read_csv(macro_dir / "brent_eia_daily.csv")
        usdpkr_df = pd.read_csv(macro_dir / "usdpkr_currencyfreaks_daily.csv")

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
            brent_df=brent_df,
            usdpkr_df=usdpkr_df,
        )
    pooled = (
        pd.concat([per_stock[t] for t in ("OGDC", "PPL", "MARI", "POL")], ignore_index=True)
        .sort_values(["target_date", "ticker"])
        .reset_index(drop=True)
    )
    return {"OGDC": per_stock["OGDC"], "POOLED": pooled}


def _paired_tests(
    *,
    dates: list[Any],
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_alt: np.ndarray,
) -> dict[str, Any]:
    return {
        "mcnemar": exact_mcnemar_test(y_true, pred_base, pred_alt),
        "block_bootstrap": moving_block_bootstrap_diff(
            dates=dates, y_true=y_true, pred_a=pred_base, pred_b=pred_alt
        ),
    }


def _summarize_model_arms(
    preds_by_arm: dict[str, pd.DataFrame],
    *,
    scope: str,
    label_name: str,
    model_id: str,
) -> dict[str, Any]:
    ref_arm = "price_only" if "price_only" in preds_by_arm else next(iter(preds_by_arm))
    ref = preds_by_arm[ref_arm]
    y_true = ref["y_true"].to_numpy(dtype=int)
    dates = list(pd.to_datetime(ref["target_date"]).dt.date.values)

    arm_metrics: dict[str, Any] = {}
    for arm, df_arm in preds_by_arm.items():
        arm_dates = list(pd.to_datetime(df_arm["target_date"]).dt.date.values)
        assert arm_dates == dates, f"Date mismatch on {scope}/{label_name}/{model_id}/{arm}"
        assert list(df_arm["ticker"].values) == list(ref["ticker"].values)
        arm_metrics[arm] = classification_summary(
            y_true, df_arm["y_pred"].to_numpy(dtype=int)
        )

    out: dict[str, Any] = {
        "scope": scope,
        "label": label_name,
        "model_id": model_id,
        "arms": arm_metrics,
    }

    if "price_only" in preds_by_arm and "price_plus_news" in preds_by_arm:
        out["tests_news_vs_price"] = _paired_tests(
            dates=dates,
            y_true=y_true,
            pred_base=preds_by_arm["price_only"]["y_pred"].to_numpy(dtype=int),
            pred_alt=preds_by_arm["price_plus_news"]["y_pred"].to_numpy(dtype=int),
        )
    if "price_only" in preds_by_arm and "price_plus_counts" in preds_by_arm:
        out["tests_counts_vs_price"] = _paired_tests(
            dates=dates,
            y_true=y_true,
            pred_base=preds_by_arm["price_only"]["y_pred"].to_numpy(dtype=int),
            pred_alt=preds_by_arm["price_plus_counts"]["y_pred"].to_numpy(dtype=int),
        )
    if "price_only" in preds_by_arm and "price_plus_macro" in preds_by_arm:
        out["tests_macro_vs_price"] = _paired_tests(
            dates=dates,
            y_true=y_true,
            pred_base=preds_by_arm["price_only"]["y_pred"].to_numpy(dtype=int),
            pred_alt=preds_by_arm["price_plus_macro"]["y_pred"].to_numpy(dtype=int),
        )
    if "price_plus_macro" in preds_by_arm and "price_plus_macro_plus_news" in preds_by_arm:
        out["tests_macro_news_vs_macro"] = _paired_tests(
            dates=dates,
            y_true=y_true,
            pred_base=preds_by_arm["price_plus_macro"]["y_pred"].to_numpy(dtype=int),
            pred_alt=preds_by_arm["price_plus_macro_plus_news"]["y_pred"].to_numpy(dtype=int),
        )

    # Repeated-evaluation slice on the old 219-day OGDC holdout (2026-01-23..2026-12-11)
    repeated_eval: dict[str, Any] | None = None
    if scope == "OGDC":
        mask = np.asarray(
            [REPEATED_HOLDOUT_START <= d <= REPEATED_HOLDOUT_END for d in dates],
            dtype=bool,
        )
        if int(mask.sum()) > 0:
            y_rep = y_true[mask]
            repeated_eval = {
                "note": "repeated evaluation on previously exposed 219-day OGDC holdout",
                "window": f"{REPEATED_HOLDOUT_START}..{REPEATED_HOLDOUT_END}",
                "arms": {
                    arm: classification_summary(
                        y_rep, df_arm["y_pred"].to_numpy(dtype=int)[mask]
                    )
                    for arm, df_arm in preds_by_arm.items()
                },
            }
    out["repeated_evaluation_219d"] = repeated_eval
    return out


def _load_cached_pred(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["feature_date"] = pd.to_datetime(df["feature_date"]).dt.date
    df["target_date"] = pd.to_datetime(df["target_date"]).dt.date
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="PAISA Task 1 sentiment & macro experiment")
    parser.add_argument("--prices-dir", type=Path, required=True)
    parser.add_argument("--headlines", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--macro-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", choices=("trees", "lstms", "all"), default="trees")
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Comma-separated arms to evaluate (default: all 5 if --macro-dir given, else first 3).",
    )
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="Reuse existing prediction CSVs in --output-dir/predictions/ instead of retraining completed arms.",
    )
    parser.add_argument("--time-one-lstm", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scope_frames = _build_scope_frames(
        prices_dir=args.prices_dir,
        headlines_path=args.headlines,
        scores_path=args.scores,
        macro_dir=args.macro_dir,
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
        timing = {
            "one_fold_seconds": [round(s, 2) for s in fold_secs],
            "ogdc_one_run_5folds_seconds": round(ogdc_5folds, 2),
        }
        print(json.dumps(timing, indent=2))
        return

    if args.arms:
        selected_arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    elif args.macro_dir is not None:
        selected_arms = ARMS
    else:
        selected_arms = ("price_only", "price_plus_counts", "price_plus_news")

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
                for arm in selected_arms:
                    cache_path = pred_dir / f"{scope}_{label_name}_{model_id}_{arm}.csv.gz"
                    if args.reuse_predictions and cache_path.is_file():
                        pred_df = _load_cached_pred(cache_path)
                        dt = 0.0
                        tag = "CACHED"
                    else:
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
                        pred_df.to_csv(cache_path, index=False, compression="gzip")
                        tag = f"{dt:.1f}s"

                    preds_by_arm[arm] = pred_df
                    m = classification_summary(
                        pred_df["y_true"].to_numpy(dtype=int),
                        pred_df["y_pred"].to_numpy(dtype=int),
                    )
                    print(
                        f"[{scope} | {label_name} | {model_id} | {arm}] "
                        f"n={m['rows']} bal_acc={m['balanced_accuracy']:.4f} "
                        f"mcc={m['mcc']:+.4f} acc={m['accuracy']:.4f} ({tag})",
                        flush=True,
                    )

                base_key = f"{scope}:{label_name}"
                if base_key not in baselines:
                    ref_df = (
                        preds_by_arm["price_only"]
                        if "price_only" in preds_by_arm
                        else next(iter(preds_by_arm.values()))
                    )
                    baselines[base_key] = evaluate_baselines(ref_df)

                entry = _summarize_model_arms(
                    preds_by_arm, scope=scope, label_name=label_name, model_id=model_id
                )
                results.append(entry)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_group": args.models,
        "arms": list(selected_arms),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "baselines": baselines,
        "results": results,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
    out_file = args.output_dir / f"results_{args.models}_5arms.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} in {payload['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
