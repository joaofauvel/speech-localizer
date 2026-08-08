"""Creation and lookup helpers for local jobs."""

from __future__ import annotations

import hashlib
import re
import shutil
from typing import TYPE_CHECKING, Any

from .manifest import read_manifest, write_manifest

if TYPE_CHECKING:
    from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_stem(stem: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return safe or "job"


def create_job(jobs_dir: Path, source: Path, model_ids: dict[str, str]) -> Path:
    """Create a resumable job directory and copy its source file."""
    if not source.is_file():
        raise FileNotFoundError(source)

    source_hash = _sha256(source)
    job_id = f"{_safe_stem(source.stem)}-{source_hash[:8]}"
    job_dir = jobs_dir / job_id
    source_dir = job_dir / "source"
    for directory in (source_dir, job_dir / "asr", job_dir / "translation", job_dir / "logs"):
        directory.mkdir(parents=True, exist_ok=True)

    destination = source_dir / source.name
    if not destination.exists():
        shutil.copy2(source, destination)

    manifest: dict[str, Any] = {
        "job_id": job_id,
        "source": {"name": source.name, "sha256": source_hash},
        "models": dict(model_ids),
        "stages": {
            "asr": {"status": "pending", "artifact": None, "error": None},
            "translation": {"status": "pending", "artifact": None, "error": None},
        },
    }
    if not (job_dir / "manifest.json").exists():
        write_manifest(job_dir, manifest)
    return job_dir


def job_source(job_dir: Path) -> Path:
    """Return the source file recorded in a job manifest."""
    manifest = read_manifest(job_dir)
    source = manifest.get("source")
    source_name = source.get("name") if isinstance(source, dict) else None
    if not isinstance(source_name, str):
        raise TypeError(f"manifest has no source name: {job_dir}")
    path = job_dir / "source" / source_name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
