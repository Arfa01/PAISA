"""Immutable, SHA-256-verified experiment comparison pack builder and verifier.

Task 6 (Results Explorer) reads experiment variations (stocks, models, feature
arms, labels, test periods, baselines, date-block bootstrap significance, and
optional portfolio outcomes) from one checksum-verified artifact pack built
offline from completed Task 1 prediction CSVs — never hard-coding run IDs,
model lists, arm lists, or stock lists in the API or dashboard.

Academic simulation; not financial advice.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from paisa.experiments.sentiment_experiment import (
    ACADEMIC_DISCLAIMER,
    ALL_MODELS,
    ARMS,
    LABELS,
    REPEATED_HOLDOUT_END,
    REPEATED_HOLDOUT_START,
    classification_summary,
    evaluate_baselines,
    moving_block_bootstrap_diff,
)

PACK_SCHEMA_VERSION = "1.0"
PACK_ARTIFACT_TYPE = "experiment_comparison_pack"
PACK_RUN_ID_PATTERN = re.compile(r"^EXP-\d{8}-\d{6}-[A-Za-z0-9][A-Za-z0-9._-]{1,64}$")
_EXPECTED_FILES = frozenset(
    {"run_manifest.json", "metrics_table.json", "artifact_manifest.json"}
)

MODEL_DISPLAY: Mapping[str, str] = {
    "M-001": "M-001 · Random Forest (CFG-A)",
    "M-002": "M-002 · Random Forest (CFG-B)",
    "M-003": "M-003 · Random Forest (CFG-C)",
    "M-004": "M-004 · XGBoost (CPU)",
    "M-005": "M-005 · LSTM (baseline)",
    "M-006": "M-006 · LSTM (regularized)",
}
ARM_DISPLAY: Mapping[str, str] = {
    "price_only": "A · Price only (19 technical)",
    "price_plus_counts": "B · Price + article counts",
    "price_plus_news": "C · Price + news (FinBERT)",
    "price_plus_macro": "D · Price + Brent & USD/PKR",
    "price_plus_macro_plus_news": "E · Price + macro + news",
}
LABEL_DISPLAY: Mapping[str, str] = {
    "close_to_close": "Close-to-close (primary)",
    "open_to_close": "Open-to-close (intraday)",
}
STOCK_DISPLAY: Mapping[str, str] = {
    "OGDC": "OGDC (single-stock model)",
    "POOLED": "All 4 pooled (OGDC, PPL, MARI, POL)",
    "PPL": "PPL (sliced from 4-stock pooled model)",
    "MARI": "MARI (sliced from 4-stock pooled model)",
    "POL": "POL (sliced from 4-stock pooled model)",
}


class ExperimentComparisonIntegrityError(RuntimeError):
    """Raised when an experiment comparison pack fails fail-closed verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _assert_finite(value: Any, *, field: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ExperimentComparisonIntegrityError(f"Non-finite float in {field}")
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_finite(v, field=f"{field}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite(item, field=f"{field}[{idx}]")


def _load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["feature_date"] = pd.to_datetime(df["feature_date"]).dt.date
    df["target_date"] = pd.to_datetime(df["target_date"]).dt.date
    return df


def _format_bootstrap(raw: Mapping[str, Any]) -> dict[str, Any]:
    p_val = float(raw["p_value"])
    return {
        "diff_bal_acc": float(raw["observed_diff_bal_acc"]),
        "ci_95_low": float(raw["ci_95_low"]),
        "ci_95_high": float(raw["ci_95_high"]),
        "p_value": p_val,
        "significant_05": bool(p_val < 0.05),
        "block_size_days": int(raw["block_size_days"]),
        "n_boot": int(raw["n_boot"]),
    }


def _load_optional_portfolio_lookup(
    unified_comparison_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Read optional verified 219-day OGDC price-only portfolio outcomes from CMP pack."""

    if unified_comparison_dir is None or not unified_comparison_dir.is_dir():
        return {}
    metrics_csv = unified_comparison_dir / "portfolio_metrics_comparison.csv"
    summary_json = unified_comparison_dir / "comparison_summary.json"
    if not metrics_csv.is_file() or not summary_json.is_file():
        return {}
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    comp_id = str(summary.get("comparison_id") or unified_comparison_dir.name)
    bnh_ret = (
        summary.get("reported_outcomes", {})
        .get("buy_and_hold_result", {})
        .get("total_return")
    )
    df = pd.read_csv(metrics_csv)
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        vid = str(row.get("variant_id") or row.get("model_id") or "").strip()
        if not vid.startswith("M-"):
            continue
        lookup[vid] = {
            "source_comparison_id": comp_id,
            "ending_equity_pkr": float(row["ending_equity"]),
            "total_return": float(row["total_return"]),
            "maximum_drawdown": float(row["maximum_drawdown"]),
            "number_of_trades": int(row["number_of_trades"]),
            "buy_and_hold_total_return": float(bnh_ret) if bnh_ret is not None else None,
        }
    return lookup


def build_experiment_comparison_pack(
    *,
    experiment_dir: Path,
    output_root: Path,
    run_id: str | None = None,
    macro_manifest_path: Path | None = None,
    news_manifest_path: Path | None = None,
    scores_manifest_path: Path | None = None,
    unified_comparison_dir: Path | None = None,
    fold_bootstrap_reps: int = 1_000,
) -> Path:
    """Build an immutable, SHA-256-sealed experiment comparison pack offline.

    Reuses precomputed 2,000-replicate date-block bootstrap statistics from
    ``results_trees_5arms.json`` and ``results_lstms_5arms.json`` on full
    walk-forward scopes so aggregate numbers match the Task 1 report exactly.
    """

    trees_path = experiment_dir / "results_trees_5arms.json"
    lstms_path = experiment_dir / "results_lstms_5arms.json"
    pred_dir = experiment_dir / "predictions"
    for req in (trees_path, lstms_path, pred_dir):
        if not req.exists():
            raise FileNotFoundError(f"Required Task 1 artifact missing: {req}")

    trees_json = json.loads(trees_path.read_text(encoding="utf-8"))
    lstms_json = json.loads(lstms_path.read_text(encoding="utf-8"))
    precomputed: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for entry in list(trees_json["results"]) + list(lstms_json["results"]):
        precomputed[(entry["scope"], entry["label"], entry["model_id"])] = entry

    resolved_run_id = run_id or (
        f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-psx-sentiment-v1"
    )
    if not PACK_RUN_ID_PATTERN.fullmatch(resolved_run_id):
        raise ValueError(f"Invalid pack run_id: {resolved_run_id}")

    output_root.mkdir(parents=True, exist_ok=True)
    pack_dir = output_root / resolved_run_id
    if pack_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing pack directory: {pack_dir}")

    portfolio_lookup = _load_optional_portfolio_lookup(unified_comparison_dir)

    # Stock views derived offline from existing OGDC and POOLED prediction CSVs:
    #   (stock_key, source_scope, ticker_filter)
    stock_views: tuple[tuple[str, str, str | None], ...] = (
        ("OGDC", "OGDC", None),
        ("POOLED", "POOLED", None),
        ("PPL", "POOLED", "PPL"),
        ("MARI", "POOLED", "MARI"),
        ("POL", "POOLED", "POL"),
    )

    records: list[dict[str, Any]] = []
    discovered_periods: dict[str, dict[str, Any]] = {}

    for stock_key, source_scope, ticker_filter in stock_views:
        open_price_verified = stock_key == "OGDC"
        open_price_note = (
            "OGDC open & close matched manual PSX historical portal download (0.0000 max diff across 1,220 sessions 2022-01-03..2026-12-04)."
            if open_price_verified
            else "Open price from pypsx feed was not independently cross-checked against PSX download; read open-to-close with caution."
        )

        for label_name in LABELS:
            for model_id in ALL_MODELS:
                # Load all 5 arms for this (source_scope, label_name, model_id)
                arm_frames: dict[str, pd.DataFrame] = {}
                for arm in ARMS:
                    csv_path = pred_dir / f"{source_scope}_{label_name}_{model_id}_{arm}.csv.gz"
                    if not csv_path.is_file():
                        raise FileNotFoundError(f"Missing prediction CSV: {csv_path}")
                    df = _load_pred_csv(csv_path)
                    if ticker_filter is not None:
                        df = df.loc[df["ticker"] == ticker_filter].reset_index(drop=True)
                    arm_frames[arm] = df

                ref_full = arm_frames["price_only"]
                years = sorted(int(y) for y in ref_full["test_year"].unique())

                # Build period slices dynamically from observed dates
                period_specs: list[tuple[str, str, bool, np.ndarray]] = [
                    (
                        "walk_forward_all",
                        f"All walk-forward ({years[0]}–{years[-1]})",
                        False,
                        np.ones(len(ref_full), dtype=bool),
                    )
                ]
                for yr in years:
                    period_specs.append(
                        (
                            f"fold_{yr}",
                            f"Fold {yr} (train < {yr})",
                            False,
                            (ref_full["test_year"] == yr).to_numpy(),
                        )
                    )
                if stock_key == "OGDC":
                    rep_mask = ref_full["target_date"].map(
                        lambda d: REPEATED_HOLDOUT_START <= d <= REPEATED_HOLDOUT_END
                    ).to_numpy()
                    if int(rep_mask.sum()) > 0:
                        period_specs.append(
                            (
                                "repeated_eval_219d",
                                f"219-day repeated evaluation ({REPEATED_HOLDOUT_START}..{REPEATED_HOLDOUT_END})",
                                True,
                                rep_mask,
                            )
                        )

                for period_id, period_label, is_rep, mask in period_specs:
                    discovered_periods.setdefault(
                        period_id,
                        {
                            "id": period_id,
                            "label": period_label,
                            "is_repeated_evaluation": is_rep,
                        },
                    )
                    sub_frames = {
                        arm: df.loc[mask].reset_index(drop=True)
                        for arm, df in arm_frames.items()
                    }
                    ref = sub_frames["price_only"]
                    if ref.empty:
                        continue
                    y_true = ref["y_true"].to_numpy(dtype=int)
                    dates = list(ref["target_date"].values)
                    pred_price = ref["y_pred"].to_numpy(dtype=int)
                    pred_macro = sub_frames["price_plus_macro"]["y_pred"].to_numpy(dtype=int)

                    base_raw = evaluate_baselines(ref)
                    baselines_obj = {
                        "majority_class_bal_acc": float(base_raw["majority_class"]["balanced_accuracy"]),
                        "majority_class_acc": float(base_raw["majority_class"]["accuracy"]),
                        "prev_dir_bal_acc": float(base_raw["previous_day_direction"]["balanced_accuracy"]),
                        "prev_dir_mcc": float(base_raw["previous_day_direction"]["mcc"]),
                        "prev_dir_acc": float(base_raw["previous_day_direction"]["accuracy"]),
                        "buy_and_hold_return": float(base_raw["buy_and_hold_mean_total_return"]),
                    }

                    pre_entry = (
                        precomputed.get((stock_key, label_name, model_id))
                        if period_id == "walk_forward_all" and ticker_filter is None
                        else None
                    )

                    for arm in ARMS:
                        sub = sub_frames[arm]
                        assert list(sub["target_date"].values) == dates
                        assert list(sub["ticker"].values) == list(ref["ticker"].values)
                        y_pred = sub["y_pred"].to_numpy(dtype=int)
                        metrics = classification_summary(y_true, y_pred)

                        boot_vs_price = None
                        if arm != "price_only":
                            if pre_entry is not None and arm == "price_plus_news":
                                boot_vs_price = _format_bootstrap(
                                    pre_entry["tests_news_vs_price"]["block_bootstrap"]
                                )
                            elif pre_entry is not None and arm == "price_plus_counts":
                                boot_vs_price = _format_bootstrap(
                                    pre_entry["tests_counts_vs_price"]["block_bootstrap"]
                                )
                            elif pre_entry is not None and arm == "price_plus_macro":
                                boot_vs_price = _format_bootstrap(
                                    pre_entry["tests_macro_vs_price"]["block_bootstrap"]
                                )
                            else:
                                boot_vs_price = _format_bootstrap(
                                    moving_block_bootstrap_diff(
                                        dates=dates,
                                        y_true=y_true,
                                        pred_a=pred_price,
                                        pred_b=y_pred,
                                        block_size=10,
                                        n_boot=fold_bootstrap_reps,
                                    )
                                )

                        boot_vs_macro = None
                        if arm == "price_plus_macro_plus_news":
                            if pre_entry is not None:
                                boot_vs_macro = _format_bootstrap(
                                    pre_entry["tests_macro_news_vs_macro"]["block_bootstrap"]
                                )
                            else:
                                boot_vs_macro = _format_bootstrap(
                                    moving_block_bootstrap_diff(
                                        dates=dates,
                                        y_true=y_true,
                                        pred_a=pred_macro,
                                        pred_b=y_pred,
                                        block_size=10,
                                        n_boot=fold_bootstrap_reps,
                                    )
                                )

                        portfolio_res = None
                        if (
                            stock_key == "OGDC"
                            and label_name == "close_to_close"
                            and period_id == "repeated_eval_219d"
                            and arm == "price_only"
                            and model_id in portfolio_lookup
                        ):
                            portfolio_res = portfolio_lookup[model_id]

                        records.append(
                            {
                                "stock": stock_key,
                                "model_id": model_id,
                                "arm": arm,
                                "label": label_name,
                                "test_period": period_id,
                                "is_repeated_evaluation": is_rep,
                                "open_price_verified": open_price_verified,
                                "open_price_note": open_price_note,
                                "rows": int(metrics["rows"]),
                                "date_start": min(dates).isoformat(),
                                "date_end": max(dates).isoformat(),
                                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                                "mcc": float(metrics["mcc"]),
                                "accuracy": float(metrics["accuracy"]),
                                "f1": float(metrics["f1"]),
                                "pred_up_rate": float(metrics["pred_up_rate"]),
                                "actual_up_rate": float(metrics["actual_up_rate"]),
                                "baselines": baselines_obj,
                                "bootstrap_vs_price_only": boot_vs_price,
                                "bootstrap_vs_macro": boot_vs_macro,
                                "portfolio_result": portfolio_res,
                            }
                        )

    provenance: dict[str, Any] = {
        "results_trees_5arms_sha256": _sha256_bytes(trees_path.read_bytes()),
        "results_lstms_5arms_sha256": _sha256_bytes(lstms_path.read_bytes()),
    }
    for key, path in (
        ("macro_manifest_sha256", macro_manifest_path),
        ("news_manifest_sha256", news_manifest_path),
        ("scores_manifest_sha256", scores_manifest_path),
    ):
        if path is not None and path.is_file():
            provenance[key] = _sha256_bytes(path.read_bytes())

    period_order = ["walk_forward_all"] + [
        k for k in sorted(discovered_periods) if k.startswith("fold_")
    ] + (["repeated_eval_219d"] if "repeated_eval_219d" in discovered_periods else [])

    run_manifest = {
        "schema_version": PACK_SCHEMA_VERSION,
        "artifact_type": PACK_ARTIFACT_TYPE,
        "run_id": resolved_run_id,
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "timing_policy": (
            "Expanding yearly walk-forward (2022-2026); prices up to D-1 close, "
            "macro < D (forward-filled holidays, never backfilled), and GDELT news "
            "strictly before 08:00 PKT (03:00 UTC) on D."
        ),
        "significance_policy": (
            "Statistical significance is judged strictly by the date-synchronized "
            "moving-block bootstrap (block = 10 trading days, p < 0.05). Across all 48 "
            "primary walk-forward comparisons (C-A and E-D across 6 models, 2 labels, "
            "2 scopes), 4 of 48 have p < 0.05 (~2.4 expected by chance at alpha = 0.05)."
        ),
        "dimensions": {
            "stocks": [
                {
                    "id": s,
                    "label": STOCK_DISPLAY.get(s, s),
                    "open_price_verified": s == "OGDC",
                }
                for s, _, _ in stock_views
            ],
            "models": [
                {"id": m, "label": MODEL_DISPLAY.get(m, m)}
                for m in ALL_MODELS
            ],
            "arms": [
                {"id": a, "label": ARM_DISPLAY.get(a, a)}
                for a in ARMS
            ],
            "labels": [
                {"id": l, "label": LABEL_DISPLAY.get(l, l)}
                for l in LABELS
            ],
            "test_periods": [discovered_periods[pid] for pid in period_order],
        },
        "source_provenance": provenance,
        "limitations": [
            "No arm clearly beats the simple previous-day direction baseline (51.45% pooled / 51.36% OGDC).",
            "Significance is judged by date-block bootstrap only (4/48 comparisons p < 0.05 vs ~2.4 expected by chance).",
            "The 219-day OGDC slice (2026-01-23 to 2026-12-11) is a repeated evaluation on previously exposed dates, where Arm C is worse than Arm A in 4/6 models.",
            "OGDC open prices matched PSX historical portal downloads (0.0000 max diff across 1,220 sessions); PPL, MARI, and POL open prices from pypsx were not independently cross-checked.",
            "GDELT UTC seen time is trusted as public availability time (experiment setting agreed 2026-12-13; frozen October evidence rules unchanged).",
            ACADEMIC_DISCLAIMER,
        ],
        "disclaimer": ACADEMIC_DISCLAIMER,
    }

    metrics_payload = {
        "schema_version": PACK_SCHEMA_VERSION,
        "run_id": resolved_run_id,
        "records": records,
    }

    _assert_finite(run_manifest, field="run_manifest")
    _assert_finite(metrics_payload, field="metrics_table")

    # Write atomically into pack_dir
    pack_dir.mkdir(parents=True, exist_ok=False)
    manifest_bytes = (json.dumps(run_manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    metrics_bytes = (json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (pack_dir / "run_manifest.json").write_bytes(manifest_bytes)
    (pack_dir / "metrics_table.json").write_bytes(metrics_bytes)

    artifact_manifest = {
        "schema_version": PACK_SCHEMA_VERSION,
        "artifact_type": PACK_ARTIFACT_TYPE,
        "run_id": resolved_run_id,
        "status": "PASS",
        "inventory": {
            "algorithm": "sha256",
            "root": ".",
            "excludes": ["artifact_manifest.json"],
            "files": [
                {"path": "metrics_table.json", "sha256": _sha256_bytes(metrics_bytes)},
                {"path": "run_manifest.json", "sha256": _sha256_bytes(manifest_bytes)},
            ],
        },
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
    (pack_dir / "artifact_manifest.json").write_bytes(
        (json.dumps(artifact_manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )

    # Self-verify before returning
    verify_experiment_comparison_pack(pack_dir)
    return pack_dir


def verify_experiment_comparison_pack(pack_dir: Path) -> dict[str, Any]:
    """Fail-closed cryptographic and schema verification of an experiment pack."""

    if not pack_dir.exists() or not pack_dir.is_dir() or pack_dir.is_symlink():
        raise ExperimentComparisonIntegrityError(f"Pack directory unavailable or symlink: {pack_dir.name}")
    if not PACK_RUN_ID_PATTERN.fullmatch(pack_dir.name):
        raise ExperimentComparisonIntegrityError(f"Invalid pack run_id directory name: {pack_dir.name}")

    entries = list(pack_dir.iterdir())
    names = set()
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise ExperimentComparisonIntegrityError(f"Unexpected symlink or subdirectory in pack: {entry.name}")
        names.add(entry.name)
    if names != _EXPECTED_FILES:
        raise ExperimentComparisonIntegrityError(
            f"Unexpected pack file set: expected {sorted(_EXPECTED_FILES)}, found {sorted(names)}"
        )

    art_manifest_bytes = (pack_dir / "artifact_manifest.json").read_bytes()
    try:
        art_manifest = json.loads(art_manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentComparisonIntegrityError("Corrupt artifact_manifest.json") from exc

    if art_manifest.get("schema_version") != PACK_SCHEMA_VERSION:
        raise ExperimentComparisonIntegrityError("Unsupported artifact_manifest schema_version")
    if art_manifest.get("artifact_type") != PACK_ARTIFACT_TYPE:
        raise ExperimentComparisonIntegrityError("Unexpected artifact_type")
    if art_manifest.get("run_id") != pack_dir.name:
        raise ExperimentComparisonIntegrityError("artifact_manifest run_id disagrees with directory name")
    if art_manifest.get("status") != "PASS":
        raise ExperimentComparisonIntegrityError("Pack status is not PASS")

    inventory = art_manifest.get("inventory")
    if not isinstance(inventory, dict) or inventory.get("algorithm") != "sha256":
        raise ExperimentComparisonIntegrityError("Invalid inventory header in artifact_manifest.json")
    inv_files = inventory.get("files")
    if not isinstance(inv_files, list) or len(inv_files) != 2:
        raise ExperimentComparisonIntegrityError("Invalid inventory file list")

    verified_bytes: dict[str, bytes] = {}
    for item in inv_files:
        if not isinstance(item, dict):
            raise ExperimentComparisonIntegrityError("Invalid inventory file record")
        rel = str(item.get("path") or "")
        expected_sha = str(item.get("sha256") or "")
        if rel not in {"run_manifest.json", "metrics_table.json"}:
            raise ExperimentComparisonIntegrityError(f"Unexpected inventory path: {rel}")
        actual_bytes = (pack_dir / rel).read_bytes()
        actual_sha = _sha256_bytes(actual_bytes)
        if actual_sha != expected_sha:
            raise ExperimentComparisonIntegrityError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
        verified_bytes[rel] = actual_bytes

    if set(verified_bytes.keys()) != {"run_manifest.json", "metrics_table.json"}:
        raise ExperimentComparisonIntegrityError("Missing required files in inventory")

    try:
        run_manifest = json.loads(verified_bytes["run_manifest.json"].decode("utf-8"))
        metrics_table = json.loads(verified_bytes["metrics_table.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentComparisonIntegrityError("Corrupt JSON payload in verified pack") from exc

    if run_manifest.get("run_id") != pack_dir.name or metrics_table.get("run_id") != pack_dir.name:
        raise ExperimentComparisonIntegrityError("Internal run_id mismatch")
    if run_manifest.get("status") != "PASS":
        raise ExperimentComparisonIntegrityError("run_manifest status is not PASS")
    records = metrics_table.get("records")
    if not isinstance(records, list) or not records:
        raise ExperimentComparisonIntegrityError("metrics_table contains no records")
    if run_manifest.get("record_count") != len(records):
        raise ExperimentComparisonIntegrityError("record_count disagrees with metrics_table length")

    _assert_finite(run_manifest, field="run_manifest")
    _assert_finite(metrics_table, field="metrics_table")

    return {
        "run_id": pack_dir.name,
        "manifest_sha256": _sha256_bytes(art_manifest_bytes),
        "run_manifest": run_manifest,
        "records": records,
    }
