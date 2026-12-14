"""Build a SHA-256-verified next-session forecast pack for the validation-selected model.

Usage (inside paisa-lstm for LSTM winners, or paisa-shap / paisa-test for tree winners):
    python scripts/build_selected_model_forecast.py \
        --comparison-dir /runs/model_comparisons/CMP-... \
        --model-training-root /runs/model_training \
        --lstm-experiments-root /runs/lstm_experiments \
        --output-root /runs/forecasts

Academic simulation; not financial advice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paisa.experiments.selected_forecast import build_selected_model_forecast_pack


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a verified next-session forecast pack for the validation-selected model."
    )
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-training-root", type=Path, default=None)
    parser.add_argument("--lstm-experiments-root", type=Path, default=None)
    parser.add_argument("--prices-csv", type=Path, default=None)
    parser.add_argument("--forecast-id", type=str, default=None)
    args = parser.parse_args()

    result = build_selected_model_forecast_pack(
        comparison_run_dir=args.comparison_dir,
        output_root=args.output_root,
        model_training_root=args.model_training_root,
        lstm_experiments_root=args.lstm_experiments_root,
        prices_csv=args.prices_csv,
        forecast_id=args.forecast_id,
    )
    print(
        json.dumps(
            {
                "forecast_id": result["forecast_id"],
                "ticker": result["ticker"],
                "variant_id": result["selected_model"]["variant_id"],
                "algorithm": result["selected_model"]["algorithm"],
                "latest_data_date": result["latest_data_date"],
                "estimated_next_session_date": result["estimated_next_session_date"],
                "probability_up": result["prediction"]["class_probabilities"]["up"],
                "predicted_direction": result["prediction"]["predicted_direction"],
                "parity_max_abs_diff": result["parity_check"]["max_abs_diff"],
                "additivity_error": result["local_explanation"]["additivity_error"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
