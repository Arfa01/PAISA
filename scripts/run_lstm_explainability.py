"""Build and verify an immutable Expected Gradients explanation pack for M-005 & M-006."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paisa.explainability.lstm_shap import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    DEFAULT_BACKGROUND_COUNT,
    DEFAULT_INTEGRATION_STEPS,
    build_lstm_explainability_pack,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a verified Expected Gradients explanation pack for PAISA LSTM models."
    )
    parser.add_argument("--lstm-run", type=Path, required=True)
    parser.add_argument("--comparison-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--background-count", type=int, default=DEFAULT_BACKGROUND_COUNT)
    parser.add_argument("--integration-steps", type=int, default=DEFAULT_INTEGRATION_STEPS)
    parser.add_argument(
        "--additivity-tolerance", type=float, default=DEFAULT_ADDITIVITY_TOLERANCE
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_lstm_explainability_pack(
        lstm_run_dir=args.lstm_run,
        comparison_run_dir=args.comparison_run,
        output_root=args.output_dir,
        run_id=args.run_id,
        background_count=args.background_count,
        integration_steps=args.integration_steps,
        additivity_tolerance=args.additivity_tolerance,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
