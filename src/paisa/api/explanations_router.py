"""Read-only API over verified Tree SHAP explanation packs (M-001 to M-004).

Every pack is fully re-verified before it is served, and every file the API
returns is re-hashed against the verified artifact inventory, so a pack that
changes on disk after verification is refused rather than served.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException

from paisa.explainability.tree_shap import (
    ACADEMIC_DISCLAIMER,
    MODEL_ORDER,
    verify_explainability_pack,
)

router = APIRouter(prefix="/api/v1", tags=["explanations-v1"])

_RUN_ID = re.compile(r"XAI-\d{8}-\d{6}-OGDC-tree-v1(?:-[a-z0-9][a-z0-9-]*)?")
_MODEL_ID = re.compile(r"M-00[1-4]")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INTERPRETATION_POLICY = (
    "SHAP values show how much each input pushed this fitted model's "
    "probability of an up day above or below its average output. They describe "
    "model behaviour on past data, not economic causes or future performance."
)
_SERVED_FILES = (
    "source_run_references.json",
    "run_manifest.json",
    "final_summary.json",
    "explainer_contract.json",
    "feature_matrix_contract.json",
    "additivity_report.json",
    "global_feature_importance.csv",
    "cross_model_feature_rankings.csv",
    *(f"local_explanations/{model_id}.csv" for model_id in MODEL_ORDER),
)


class ExplanationsUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class _Pack:
    run_id: str
    manifest_sha256: str
    verification: dict[str, Any]
    files: dict[str, bytes]
    local: dict[str, pd.DataFrame]


_cache: dict[str, _Pack] = {}
_lock = threading.Lock()


def _root() -> Path:
    configured = os.getenv("PAISA_EXPLAINABILITY_ROOT")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[3] / "artifacts" / "explainability"


def _run_ids() -> list[str]:
    root = _root()
    if not root.is_dir():
        return []
    return sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and not child.is_symlink() and _RUN_ID.fullmatch(child.name)
    )


def _default_run_id() -> str | None:
    configured = os.getenv("PAISA_DEFAULT_EXPLAINABILITY_RUN_ID")
    runs = _run_ids()
    if configured:
        return configured if configured in runs else None
    return runs[-1] if runs else None


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load(run_id: str) -> _Pack:
    if not _RUN_ID.fullmatch(run_id) or run_id not in _run_ids():
        raise HTTPException(status_code=404, detail="Explanation run not found")
    pack_dir = _root() / run_id
    manifest_bytes = (pack_dir / "artifact_manifest.json").read_bytes()
    manifest_sha256 = _sha256(manifest_bytes)
    with _lock:
        cached = _cache.get(run_id)
        if cached is not None and cached.manifest_sha256 == manifest_sha256:
            return cached
        try:
            verification = verify_explainability_pack(pack_dir)
        except Exception as exc:  # never serve an unverified pack
            raise HTTPException(
                status_code=409, detail=f"Explanation pack failed verification: {exc}"
            ) from exc
        if verification["artifact_manifest_sha256"] != manifest_sha256:
            raise HTTPException(status_code=409, detail="Explanation pack changed")
        inventory = {
            entry["path"]: entry["sha256"]
            for entry in json.loads(manifest_bytes)["inventory"]["files"]
        }
        files: dict[str, bytes] = {}
        for relative in _SERVED_FILES:
            payload = (pack_dir / relative).read_bytes()
            if _sha256(payload) != inventory.get(relative):
                raise HTTPException(status_code=409, detail="Explanation pack changed")
            files[relative] = payload
        local = {
            model_id: pd.read_csv(
                io.BytesIO(files[f"local_explanations/{model_id}.csv"]),
                keep_default_na=False,
                float_precision="round_trip",
            )
            for model_id in MODEL_ORDER
        }
        pack = _Pack(run_id, manifest_sha256, verification, files, local)
        _cache[run_id] = pack
        return pack


def _json(pack: _Pack, relative: str) -> dict[str, Any]:
    return json.loads(pack.files[relative])


def _csv(pack: _Pack, relative: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(pack.files[relative]), float_precision="round_trip")


@router.get("/explanations")
def list_explanation_runs() -> dict[str, Any]:
    return {
        "runs": [{"run_id": run_id} for run_id in reversed(_run_ids())],
        "default_run_id": _default_run_id(),
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.get("/explanations/default")
def get_default_explanations() -> dict[str, Any]:
    run_id = _default_run_id()
    if run_id is None:
        raise HTTPException(status_code=404, detail="No explanation run is available")
    return get_explanations(run_id)


@router.get("/explanations/{run_id}")
def get_explanations(run_id: str) -> dict[str, Any]:
    pack = _load(run_id)
    sources = {
        record["role"]: record["run_id"]
        for record in _json(pack, "source_run_references.json")["sources"]
    }
    features = _json(pack, "feature_matrix_contract.json")
    summary = _json(pack, "final_summary.json")
    explainers = {
        record["model_id"]: record
        for record in _json(pack, "explainer_contract.json")["models"]
    }
    additivity = {
        record["model_id"]: record
        for record in _json(pack, "additivity_report.json")["models"]
    }
    global_frame = _csv(pack, "global_feature_importance.csv")
    models = []
    for model_id in MODEL_ORDER:
        rows = global_frame.loc[global_frame["model_id"] == model_id].sort_values(
            "feature_rank", kind="stable"
        )
        explainer = explainers[model_id]
        models.append(
            {
                "model_id": model_id,
                "registered_model_id": explainer["registered_model_id"],
                "algorithm": explainer["algorithm"],
                "expected_value": float(explainer["expected_value"]),
                "maximum_absolute_additivity_error": float(
                    additivity[model_id]["maximum_absolute_error"]
                ),
                "additivity_tolerance": float(explainer["additivity_tolerance"]),
                "features": [
                    {
                        "feature_name": str(row.feature_name),
                        "rank": int(row.feature_rank),
                        "mean_absolute_shap_value": float(row.mean_absolute_shap_value),
                        "signed_mean_shap_value": float(row.signed_mean_shap_value),
                        "share_of_total_absolute_attribution": float(
                            row.share_of_total_absolute_attribution
                        ),
                        "positive_contribution_count": int(
                            row.positive_contribution_count
                        ),
                        "negative_contribution_count": int(
                            row.negative_contribution_count
                        ),
                    }
                    for row in rows.itertuples()
                ],
            }
        )
    cross = _csv(pack, "cross_model_feature_rankings.csv")
    rank_columns = {model_id: f"{model_id.replace('-', '_')}_rank" for model_id in MODEL_ORDER}
    cross_rows = [
        {
            "feature_name": str(row["feature_name"]),
            "ranks": {model_id: int(row[column]) for model_id, column in rank_columns.items()},
            "rank_range": int(row["all_model_rank_range"]),
        }
        for _, row in cross.iterrows()
    ]
    cross_rows.sort(
        key=lambda item: (sum(item["ranks"].values()), item["feature_name"])
    )
    target_dates = list(features["target_dates"])
    return {
        "run_id": pack.run_id,
        "status": pack.verification["status"],
        "integrity_status": pack.verification["integrity_status"],
        "authentication_status": pack.verification["authentication_status"],
        "artifact_manifest_sha256": pack.manifest_sha256,
        "created_at": _json(pack, "run_manifest.json")["created_at"],
        "shap_version": summary["shap_version"],
        "ticker": summary["ticker"],
        "holdout_terminology": summary["holdout_terminology"],
        "sources": {
            "model_training": sources["model_training"],
            "unified_comparison": sources["unified_comparison"],
            "vertical_slice": sources["vertical_slice"],
        },
        "row_count": int(features["row_count"]),
        "target_dates": target_dates,
        "models": models,
        "cross_model": cross_rows,
        "limitations": list(summary["limitations"]),
        "interpretation_policy": _INTERPRETATION_POLICY,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.get("/explanations/{run_id}/local/{model_id}/{target_date}")
def get_local_explanation(run_id: str, model_id: str, target_date: str) -> dict[str, Any]:
    if not _MODEL_ID.fullmatch(model_id) or not _DATE.fullmatch(target_date):
        raise HTTPException(status_code=404, detail="Explanation not found")
    pack = _load(run_id)
    frame = pack.local[model_id]
    rows = frame.loc[frame["target_date"].astype(str) == target_date]
    if rows.empty:
        raise HTTPException(status_code=404, detail="No explanation for that date")
    rows = rows.sort_values("absolute_contribution_rank", kind="stable")
    first = rows.iloc[0]
    return {
        "run_id": pack.run_id,
        "model_id": model_id,
        "registered_model_id": str(first["registered_model_id"]),
        "algorithm": str(first["algorithm"]),
        "feature_date": str(first["feature_date"]),
        "target_date": target_date,
        "expected_value": float(first["expected_value"]),
        "probability_up": float(first["probability_up"]),
        "predicted_class": int(first["predicted_class"]),
        "actual_class": int(first["actual_class"]),
        "additivity_error": float(first["additivity_error"]),
        "contributions": [
            {
                "feature_name": str(row.feature_name),
                "feature_value": float(row.feature_value),
                "shap_value": float(row.shap_value),
                "rank": int(row.absolute_contribution_rank),
            }
            for row in rows.itertuples()
        ],
        "interpretation_policy": _INTERPRETATION_POLICY,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
