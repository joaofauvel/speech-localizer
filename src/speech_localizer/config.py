"""Configuration loading for local and RunPod execution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Config:
    """Runtime configuration loaded from environment variables."""

    repo_dir: Path
    jobs_dir: Path
    state_dir: Path
    runpod_image: str
    runpod_gpu_id: str
    runpod_container_disk_gb: int
    runpod_pod_name: str
    remote_jobs_dir: str
    ssh_user: str
    chunk_seconds: int
    asr_model_id: str
    translation_model_id: str
    huggingface_token: str | None = None


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def load_config(
    environ: Mapping[str, str] | None = None,
    *,
    require_runpod: bool = True,
) -> Config:
    """Load local and RunPod settings without persisting credentials."""
    env = os.environ if environ is None else environ
    repo_dir = Path(env.get("SL_REPO_DIR", Path.cwd())).expanduser().resolve()
    jobs_dir = Path(env.get("SL_JOBS_DIR", repo_dir / "jobs")).expanduser()
    state_dir = Path(env.get("SL_STATE_DIR", repo_dir / ".state")).expanduser()
    runpod_image = (
        _required(env, "SL_RUNPOD_IMAGE")
        if require_runpod
        else env.get("SL_RUNPOD_IMAGE", "worker")
    )
    runpod_gpu_id = (
        _required(env, "SL_RUNPOD_GPU_ID")
        if require_runpod
        else env.get("SL_RUNPOD_GPU_ID", "worker")
    )
    return Config(
        repo_dir=repo_dir,
        jobs_dir=jobs_dir,
        state_dir=state_dir,
        runpod_image=runpod_image,
        runpod_gpu_id=runpod_gpu_id,
        runpod_container_disk_gb=_positive_int(env, "SL_RUNPOD_CONTAINER_DISK_GB", 60),
        runpod_pod_name=env.get("SL_RUNPOD_POD_NAME", "speech-localizer"),
        remote_jobs_dir=env.get("SL_REMOTE_JOBS_DIR", "/workspace/jobs"),
        ssh_user=env.get("SL_SSH_USER", "root"),
        chunk_seconds=_positive_int(env, "SL_CHUNK_SECONDS", 60),
        asr_model_id=env.get("SL_ASR_MODEL_ID", "ibm-granite/granite-speech-4.1-2b"),
        translation_model_id=env.get(
            "SL_TRANSLATION_MODEL_ID", "google/translategemma-12b-it"
        ),
        huggingface_token=env.get("HF_TOKEN") or None,
    )
