"""Shared test fixtures and job factories."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from speech_localizer.jobs import create_job
from speech_localizer.manifest import update_stage

if TYPE_CHECKING:
    from pathlib import Path


def make_job(tmp_path: Path, filename: str) -> Path:
    """Create a test job containing a small source placeholder."""
    source = tmp_path / filename
    source.write_bytes(b"audio")
    return create_job(
        tmp_path / "jobs",
        source,
        {"asr": "fake-asr", "translation": "fake-translation"},
    )


def make_job_with_asr_artifact(tmp_path: Path) -> Path:
    """Create a test job with an already-completed ASR artifact."""
    job_dir = make_job(tmp_path, "episode.mp3")
    artifact = job_dir / "asr" / "transcript.json"
    artifact.write_text(
        json.dumps(
            [
                {
                    "id": 0,
                    "start_seconds": 0.0,
                    "end_seconds": 60.0,
                    "text": "Existing source text.",
                }
            ]
        ),
        encoding="utf-8",
    )
    update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    return job_dir
