"""Read-only API over SHA-256-verified Task 1 experiment comparison packs.

Discovers available ``EXP-...`` packs dynamically under
``PAISA_EXPERIMENT_COMPARISONS_ROOT`` (defaulting to
``artifacts/experiment_comparisons``), re-verifies every file against its
SHA-256 inventory before serving, and fails closed with HTTP 409 on any
tampering or schema violation.

Academic simulation; not financial advice.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

from fastapi import APIRouter, HTTPException

from paisa.experiments.results_pack import (
    ExperimentComparisonIntegrityError,
    PACK_RUN_ID_PATTERN,
    verify_experiment_comparison_pack,
)
from paisa.experiments.sentiment_experiment import ACADEMIC_DISCLAIMER

router = APIRouter(prefix="/api/v1", tags=["experiment-comparisons-v1"])

_lock = threading.Lock()
_cache: dict[str, tuple[tuple[tuple[str, int, int], ...], dict[str, Any]]] = {}


def _root() -> Path:
    configured = os.getenv("PAISA_EXPERIMENT_COMPARISONS_ROOT")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[3] / "artifacts" / "experiment_comparisons"


def _dir_signature(pack_dir: Path) -> tuple[tuple[str, int, int], ...]:
    items: list[tuple[str, int, int]] = []
    for child in sorted(pack_dir.iterdir(), key=lambda p: p.name):
        st = child.lstat()
        items.append((child.name, int(st.st_size), int(st.st_mtime_ns)))
    return tuple(items)


def _discover_run_ids() -> list[str]:
    root = _root()
    if not root.is_dir():
        return []
    ids: list[str] = []
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        if PACK_RUN_ID_PATTERN.fullmatch(child.name):
            ids.append(child.name)
    return sorted(ids)


def _default_run_id() -> str | None:
    configured = os.getenv("PAISA_DEFAULT_EXPERIMENT_COMPARISON_RUN_ID")
    runs = _discover_run_ids()
    if configured:
        return configured if configured in runs else None
    return runs[-1] if runs else None


def _load_verified_pack(run_id: str) -> dict[str, Any]:
    if not PACK_RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid experiment comparison run identifier.")
    pack_dir = _root() / run_id
    if not pack_dir.exists():
        raise HTTPException(status_code=404, detail=f"Experiment comparison run '{run_id}' not found.")

    with _lock:
        try:
            sig = _dir_signature(pack_dir)
        except OSError as exc:
            raise HTTPException(status_code=409, detail=f"Experiment comparison pack unreadable: {exc}") from exc

        cached = _cache.get(run_id)
        if cached is not None and cached[0] == sig:
            return cached[1]

        try:
            verified = verify_experiment_comparison_pack(pack_dir)
        except ExperimentComparisonIntegrityError as exc:
            _cache.pop(run_id, None)
            raise HTTPException(status_code=409, detail=f"Experiment comparison pack failed verification: {exc}") from exc

        manifest = verified["run_manifest"]
        response = {
            "schema_version": manifest["schema_version"],
            "run_id": verified["run_id"],
            "status": manifest["status"],
            "created_at_utc": manifest["created_at_utc"],
            "manifest_sha256": verified["manifest_sha256"],
            "verification_status": "PASS",
            "record_count": manifest["record_count"],
            "timing_policy": manifest["timing_policy"],
            "significance_policy": manifest["significance_policy"],
            "dimensions": manifest["dimensions"],
            "source_provenance": manifest["source_provenance"],
            "limitations": manifest["limitations"],
            "disclaimer": manifest.get("disclaimer", ACADEMIC_DISCLAIMER),
            "records": verified["records"],
        }
        _cache[run_id] = (sig, response)
        return response


@router.get("/experiment-comparisons")
def list_experiment_comparisons() -> dict[str, Any]:
    runs = _discover_run_ids()
    default_id = _default_run_id()
    return {
        "runs": runs,
        "default_run_id": default_id,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.get("/experiment-comparisons/default")
def get_default_experiment_comparison() -> dict[str, Any]:
    default_id = _default_run_id()
    if default_id is None:
        raise HTTPException(status_code=404, detail="No verified experiment comparison pack is available.")
    return _load_verified_pack(default_id)


@router.get("/experiment-comparisons/{run_id}")
def get_experiment_comparison(run_id: str) -> dict[str, Any]:
    return _load_verified_pack(run_id)
