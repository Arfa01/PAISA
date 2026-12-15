"""Contract tests for PAISA auto-deploy workflow, compose override, and Windows updater."""

from __future__ import annotations

from pathlib import Path
import re

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_publish_images_workflow_security_and_triggers() -> None:
    path = REPO_ROOT / ".github" / "workflows" / "publish-images.yml"
    text = path.read_text(encoding="utf-8")
    doc = yaml.load(text, Loader=yaml.BaseLoader)
    assert isinstance(doc, dict)

    # Triggered after CI completes on main (+ manual dispatch)
    triggers = doc["on"]
    assert "workflow_run" in triggers
    wf_run = triggers["workflow_run"]
    assert wf_run["workflows"] == ["CI"]
    assert wf_run["types"] == ["completed"]
    assert wf_run["branches"] == ["main"]

    # Least privilege: top-level read-only, job adds only packages: write
    assert doc["permissions"] == {"contents": "read"}
    publish = doc["jobs"]["publish"]
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert "conclusion == 'success'" in publish["if"]

    # Every GitHub Action must be pinned to a 40-char commit SHA
    uses_refs = [step["uses"] for step in publish["steps"] if "uses" in step]
    assert uses_refs, "Expected at least one pinned action (checkout)"
    for ref in uses_refs:
        assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", ref), f"Action not SHA-pinned: {ref}"

    # Builds all three images (api, worker, web) and tags sha + latest
    assert 'build_and_audit "api" "deploy/Dockerfile.api"' in text
    assert 'build_and_audit "worker" "deploy/Dockerfile.worker"' in text
    assert 'build_and_audit "web" "deploy/Dockerfile.frontend"' in text
    assert "--tag \"${image_base}:${sha}\"" in text
    assert "--tag \"${image_base}:latest\"" in text
    assert "org.opencontainers.image.revision=${sha}" in text
    assert "--password-stdin" in text


def test_dockerignore_excludes_secrets_data_and_models() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_excludes = {
        ".env",
        ".env.*",
        "data",
        "models",
        "runs",
        "artifacts",
        "state",
        "*.enc",
        "*.sqlite3",
        "*.joblib",
        "*.keras",
        "*.h5",
    }
    missing = required_excludes - lines
    assert not missing, f".dockerignore missing required exclusions: {sorted(missing)}"


def test_ghcr_compose_override_defines_all_three_services() -> None:
    doc = yaml.safe_load((REPO_ROOT / "deploy" / "docker-compose.ghcr.yml").read_text(encoding="utf-8"))
    services = doc["services"]
    assert set(services) == {"paisa-api", "paisa-worker", "paisa-web"}
    for svc in ("paisa-api", "paisa-worker", "paisa-web"):
        img = services[svc]["image"]
        assert "ghcr.io" in img
        assert svc in img
        assert "PAISA_IMAGE_TAG" in img


def test_windows_updater_safety_invariants() -> None:
    script = (REPO_ROOT / "deploy" / "update-paisa.ps1").read_text(encoding="utf-8")
    assert r"C:\Projects\PAISA-Deploy" in script
    assert "--no-build" in script
    assert "Rolling back PAISA services" in script
    assert "deployed_image_tag.txt" in script
    assert "/health" in script

    # Strict forbidden operations: no prune, no Docker/WSL restart, no touching other containers
    lower = script.lower()
    for forbidden in (
        "docker system prune",
        "docker image prune",
        "docker volume prune",
        "docker container prune",
        "restart-service",
        "stop-service",
        "wsl --shutdown",
        "--remove-orphans",
        "docker rm",
    ):
        assert forbidden not in lower, f"Forbidden operation found in update-paisa.ps1: {forbidden}"
