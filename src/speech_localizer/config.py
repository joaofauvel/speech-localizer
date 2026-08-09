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
    granite_gguf: Path
    llama_server_bin: str
    llama_host: str
    llama_port: int
    llama_startup_timeout: int
    ollama_url: str
    ollama_translation_model: str
    granite_mmproj: Path | None = None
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
    require_local: bool = False,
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
    granite_gguf = Path(
        _required(env, "SL_GRANITE_GGUF")
        if require_local
        else env.get("SL_GRANITE_GGUF", "granite.gguf")
    ).expanduser()
    granite_mmproj_raw = env.get("SL_GRANITE_MMPROJ", "").strip()
    granite_mmproj = Path(granite_mmproj_raw).expanduser() if granite_mmproj_raw else None
    ollama_translation_model = (
        _required(env, "SL_OLLAMA_TRANSLATION_MODEL")
        if require_local
        else env.get("SL_OLLAMA_TRANSLATION_MODEL", "")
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
        granite_gguf=granite_gguf,
        granite_mmproj=granite_mmproj,
        llama_server_bin=env.get("SL_LLAMA_SERVER_BIN", "llama-server"),
        llama_host=env.get("SL_LLAMA_HOST", "127.0.0.1"),
        llama_port=_positive_int(env, "SL_LLAMA_PORT", 9797),
        llama_startup_timeout=_positive_int(env, "SL_LLAMA_STARTUP_TIMEOUT", 60),
        ollama_url=env.get("SL_OLLAMA_URL", "http://127.0.0.1:11434"),
        ollama_translation_model=ollama_translation_model,
        huggingface_token=env.get("HF_TOKEN") or None,
    )
