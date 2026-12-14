"""Build an immutable, SHA-256-verified Task 1 experiment comparison pack offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from paisa.experiments.results_pack import build_experiment_comparison_pack


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a verified Task 1 experiment comparison pack from saved prediction CSVs."
    )
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--macro-manifest", type=Path, default=None)
    parser.add_argument("--news-manifest", type=Path, default=None)
    parser.add_argument("--scores-manifest", type=Path, default=None)
    parser.add_argument("--unified-comparison-dir", type=Path, default=None)
    parser.add_argument("--fold-bootstrap-reps", type=int, default=1_000)
    args = parser.parse_args()

    pack_dir = build_experiment_comparison_pack(
        experiment_dir=args.experiment_dir,
        output_root=args.output_root,
        run_id=args.run_id,
        macro_manifest_path=args.macro_manifest,
        news_manifest_path=args.news_manifest,
        scores_manifest_path=args.scores_manifest,
        unified_comparison_dir=args.unified_comparison_dir,
        fold_bootstrap_reps=args.fold_bootstrap_reps,
    )
    print(f"Built & verified experiment comparison pack: {pack_dir}")


if __name__ == "__main__":
    main()
