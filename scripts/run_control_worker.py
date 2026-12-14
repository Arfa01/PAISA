"""Run the PAISA single-concurrency control worker (polls SQLite WAL queue).

Usage:
    python scripts/run_control_worker.py --runs-root /runs --poll-seconds 2

Academic simulation; not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paisa.control import get_control_db_path, get_secrets_file_path
from paisa.control.secrets_store import EncryptedSecretsStore
from paisa.control.store import ControlStore
from paisa.control.worker import JobWorker


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PAISA control-plane job worker.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="Run at most one queued job and exit.")
    args = parser.parse_args()

    worker = JobWorker(
        store=ControlStore(get_control_db_path()),
        secrets=EncryptedSecretsStore(get_secrets_file_path()),
        runs_root=args.runs_root,
    )
    if args.once:
        worker.recover_stale_jobs()
        worker.run_once()
    else:
        worker.run_forever(poll_interval_seconds=args.poll_seconds)


if __name__ == "__main__":
    main()
