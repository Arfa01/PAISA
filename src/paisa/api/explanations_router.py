"""Read-only API over verified SHAP / Expected Gradients explanation packs.

Supports both Tree SHAP packs (M-001 to M-004) and LSTM Expected Gradients
packs (M-005, M-006).  When a verified Tree SHAP pack and a verified LSTM pack
bind the exact same unified comparison and target dates, the tree pack endpoint
merges all six models into one consistent response while preserving exact
per-file SHA-256 verification on every pack.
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

from paisa.explainability.lstm_shap import (
    EXPLAINER_METHOD_LABEL as LSTM_METHOD_LABEL,
    LSTM_MODEL_ORDER,
    LSTM_RUN_ID_PATTERN,
    verify_lstm_explainability_pack,
)
from paisa.explainability.tree_shap import (
    ACADEMIC_DISCLAIMER,
    MODEL_ORDER as TREE_MODEL_ORDER,
    verify_explainability_pack,
)

router = APIRouter(prefix="/api/v1", tags=["explanations-v1"])

_TREE_RUN_ID = re.compile(r"XAI-\d{8}-\d{6}-OGDC-tree-v1(?:-[a-z0-9][a-z0-9-]*)?")
_LSTM_RUN_ID = LSTM_RUN_ID_PATTERN
_MODEL_ID = re.compile(r"M-00[1-6]")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TREE_METHOD_LABEL = "Tree SHAP"
_INTERPRETATION_POLICY = (
    "Feature attributions show how much each input pushed this fitted model's "
    "probability of an up day above or below its average output (Tree SHAP for "
    "tree models; Expected Gradients summed across the 20-session window for "
    "LSTMs). They describe model behaviour on past data, not economic causes "
    "or future performance."
)
_COMMON_SERVED_FILES = (
    "source_run_references.json",
    "run_manifest.json",
    "final_summary.json",
    "explainer_contract.json",
    "feature_matrix_contract.json",
    "additivity_report.json",
    "global_feature_importance.csv",
    "cross_model_feature_rankings.csv",
)


class ExplanationsUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class _Pack:
    run_id: str
    kind: str  # "tree" or "lstm"
    model_order: tuple[str, ...]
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


def _pack_kind(run_id: str) -> str | None:
    if _TREE_RUN_ID.fullmatch(run_id):
        return "tree"
    if _LSTM_RUN_ID.fullmatch(run_id):
        return "lstm"
    return None


def _run_ids(*, kind: str | None = None) -> list[str]:
    root = _root()
    if not root.is_dir():
        return []
    result: list[str] = []
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        detected = _pack_kind(child.name)
        if detected is None:
            continue
        if kind is None or detected == kind:
            result.append(child.name)
    return sorted(result)


def _default_run_id() -> str | None:
    configured = os.getenv("PAISA_DEFAULT_EXPLAINABILITY_RUN_ID")
    all_runs = _run_ids()
    if configured:
        return configured if configured in all_runs else None
    tree_runs = _run_ids(kind="tree")
    if tree_runs:
        return tree_runs[-1]
    return all_runs[-1] if all_runs else None


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load(run_id: str) -> _Pack:
    kind = _pack_kind(run_id)
    if kind is None or run_id not in _run_ids():
        raise HTTPException(status_code=404, detail="Explanation run not found")
    pack_dir = _root() / run_id
    manifest_path = pack_dir / "artifact_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise HTTPException(status_code=409, detail="Explanation pack manifest missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = _sha256(manifest_bytes)
    model_order = TREE_MODEL_ORDER if kind == "tree" else LSTM_MODEL_ORDER
    served_files = (
        *_COMMON_SERVED_FILES,
        *(f"local_explanations/{model_id}.csv" for model_id in model_order),
    )
    with _lock:
        cached = _cache.get(run_id)
        if cached is not None and cached.manifest_sha256 == manifest_sha256:
            return cached
        try:
            verification = (
                verify_explainability_pack(pack_dir)
                if kind == "tree"
                else verify_lstm_explainability_pack(pack_dir)
            )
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
        for relative in served_files:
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
            for model_id in model_order
        }
        pack = _Pack(run_id, kind, model_order, manifest_sha256, verification, files, local)
        _cache[run_id] = pack
        return pack


def _json(pack: _Pack, relative: str) -> dict[str, Any]:
    return json.loads(pack.files[relative])


def _csv(pack: _Pack, relative: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(pack.files[relative]), float_precision="round_trip")


def _sources_by_role(pack: _Pack) -> dict[str, str]:
    return {
        record["role"]: record["run_id"]
        for record in _json(pack, "source_run_references.json")["sources"]
    }


def _find_companion_lstm_pack(tree_pack: _Pack) -> _Pack | None:
    """Find the newest verified LSTM pack sharing the exact same comparison & dates."""

    if tree_pack.kind != "tree":
        return None
    tree_cmp = _sources_by_role(tree_pack).get("unified_comparison")
    tree_dates = list(_json(tree_pack, "feature_matrix_contract.json")["target_dates"])
    if not tree_cmp or not tree_dates:
        return None
    for candidate_id in reversed(_run_ids(kind="lstm")):
        try:
            lstm_pack = _load(candidate_id)
        except HTTPException:
            continue
        lstm_cmp = _sources_by_role(lstm_pack).get("unified_comparison")
        lstm_dates = list(
            _json(lstm_pack, "feature_matrix_contract.json")["target_dates"]
        )
        if lstm_cmp == tree_cmp and lstm_dates == tree_dates:
            return lstm_pack
    return None


def _pack_models_payload(pack: _Pack) -> list[dict[str, Any]]:
    explainers = {
        record["model_id"]: record
        for record in _json(pack, "explainer_contract.json")["models"]
    }
    additivity = {
        record["model_id"]: record
        for record in _json(pack, "additivity_report.json")["models"]
    }
    global_frame = _csv(pack, "global_feature_importance.csv")
    method_label = _TREE_METHOD_LABEL if pack.kind == "tree" else LSTM_METHOD_LABEL
    models: list[dict[str, Any]] = []
    for model_id in pack.model_order:
        rows = global_frame.loc[global_frame["model_id"] == model_id].sort_values(
            "feature_rank", kind="stable"
        )
        explainer = explainers[model_id]
        models.append(
            {
                "model_id": model_id,
                "registered_model_id": explainer["registered_model_id"],
                "algorithm": explainer["algorithm"],
                "explainer_method": str(
                    explainer.get("explainer_method_label", method_label)
                ),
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
    return models


def _build_cross_model_rows(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_feature: dict[str, dict[str, int]] = {}
    for model in models:
        mid = str(model["model_id"])
        for feat in model["features"]:
            fname = str(feat["feature_name"])
            by_feature.setdefault(fname, {})[mid] = int(feat["rank"])
    cross_rows = [
        {
            "feature_name": fname,
            "ranks": ranks,
            "rank_range": (max(ranks.values()) - min(ranks.values())) if ranks else 0,
        }
        for fname, ranks in by_feature.items()
    ]
    cross_rows.sort(
        key=lambda item: (sum(item["ranks"].values()), item["feature_name"])
    )
    return cross_rows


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
    companion = _find_companion_lstm_pack(pack) if pack.kind == "tree" else None
    sources = _sources_by_role(pack)
    features = _json(pack, "feature_matrix_contract.json")
    summary = _json(pack, "final_summary.json")

    models = _pack_models_payload(pack)
    limitations = list(summary["limitations"])
    companion_run_id: str | None = None
    lstm_experiment_run_id = sources.get("lstm_experiment")

    if companion is not None:
        companion_run_id = companion.run_id
        companion_sources = _sources_by_role(companion)
        lstm_experiment_run_id = companion_sources.get("lstm_experiment")
        models.extend(_pack_models_payload(companion))
        for item in _json(companion, "final_summary.json")["limitations"]:
            if item not in limitations:
                limitations.append(item)

    cross_rows = _build_cross_model_rows(models)
    target_dates = list(features["target_dates"])
    response_sources: dict[str, Any] = {
        "model_training": sources["model_training"],
        "unified_comparison": sources["unified_comparison"],
        "vertical_slice": sources["vertical_slice"],
    }
    if lstm_experiment_run_id:
        response_sources["lstm_experiment"] = lstm_experiment_run_id

    return {
        "run_id": pack.run_id,
        "companion_lstm_run_id": companion_run_id,
        "status": pack.verification["status"],
        "integrity_status": pack.verification["integrity_status"],
        "authentication_status": pack.verification["authentication_status"],
        "artifact_manifest_sha256": pack.manifest_sha256,
        "created_at": _json(pack, "run_manifest.json")["created_at"],
        "shap_version": summary["shap_version"],
        "ticker": summary["ticker"],
        "holdout_terminology": summary["holdout_terminology"],
        "sources": response_sources,
        "row_count": int(features["row_count"]),
        "target_dates": target_dates,
        "models": models,
        "cross_model": cross_rows,
        "limitations": limitations,
        "interpretation_policy": _INTERPRETATION_POLICY,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }


@router.get("/explanations/{run_id}/local/{model_id}/{target_date}")
def get_local_explanation(run_id: str, model_id: str, target_date: str) -> dict[str, Any]:
    if not _MODEL_ID.fullmatch(model_id) or not _DATE.fullmatch(target_date):
        raise HTTPException(status_code=404, detail="Explanation not found")
    pack = _load(run_id)
    source_pack: _Pack | None = pack if model_id in pack.local else None
    if source_pack is None and pack.kind == "tree":
        companion = _find_companion_lstm_pack(pack)
        if companion is not None and model_id in companion.local:
            source_pack = companion
    if source_pack is None:
        raise HTTPException(status_code=404, detail="Explanation model not found in run")

    frame = source_pack.local[model_id]
    rows = frame.loc[frame["target_date"].astype(str) == target_date]
    if rows.empty:
        raise HTTPException(status_code=404, detail="No explanation for that date")
    rows = rows.sort_values("absolute_contribution_rank", kind="stable")
    first = rows.iloc[0]
    method_label = _TREE_METHOD_LABEL if source_pack.kind == "tree" else LSTM_METHOD_LABEL
    return {
        "run_id": pack.run_id,
        "source_pack_run_id": source_pack.run_id,
        "model_id": model_id,
        "registered_model_id": str(first["registered_model_id"]),
        "algorithm": str(first["algorithm"]),
        "explainer_method": method_label,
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
