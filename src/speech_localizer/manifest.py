"""Filesystem-backed job manifests."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_ALLOWED_STAGES = {"asr", "translation"}
_ALLOWED_STATUSES = {"pending", "running", "complete", "failed"}


def read_manifest(job_dir: Path) -> dict[str, Any]:
    """Read and decode a job manifest."""
    path = job_dir / "manifest.json"
    with path.open(encoding="utf-8") as manifest_file:
        value = json.load(manifest_file)
    if not isinstance(value, dict):
        raise TypeError(f"manifest must contain an object: {path}")
    return cast("dict[str, Any]", value)


def write_manifest(job_dir: Path, manifest: Mapping[str, object]) -> None:
    """Atomically replace a job manifest with JSON content."""
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "manifest.json"
    temporary_path = job_dir / "manifest.json.tmp"
    try:
        with temporary_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2, sort_keys=True)
            manifest_file.write("\n")
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def update_stage(
    job_dir: Path,
    stage: str,
    status: str,
    artifact: str | None = None,
    error: str | None = None,
) -> None:
    """Update one stage in a manifest without changing the other stages."""
    if stage not in _ALLOWED_STAGES:
        raise ValueError(f"unknown stage: {stage}")
    if status not in _ALLOWED_STATUSES:
        raise ValueError(f"unknown status: {status}")

    manifest = read_manifest(job_dir)
    stages = manifest.get("stages")
    if not isinstance(stages, dict) or stage not in stages:
        raise ValueError(f"manifest has no stage: {stage}")
    stages[stage] = {"status": status, "artifact": artifact, "error": error}
    write_manifest(job_dir, manifest)
