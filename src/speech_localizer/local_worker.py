"""Separate local ASR and translation stage orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from speech_localizer import worker as worker_module
from speech_localizer.local_runtime import LlamaServer, LlamaServerConfig, UrllibTransport
from speech_localizer.models.granite_local import GraniteLlamaBackend
from speech_localizer.models.ollama import OllamaTranslationBackend
from speech_localizer.worker import WorkerConfig

if TYPE_CHECKING:
    from pathlib import Path

    from speech_localizer.config import Config

LocalStage = Literal["all", "asr", "translation"]


def _worker_config(config: Config) -> WorkerConfig:
    return WorkerConfig(
        chunk_seconds=config.chunk_seconds,
        asr_model_id=config.asr_model_id,
        translation_model_id=config.translation_model_id,
    )


def _run_local_asr(job_dir: Path, config: Config, worker_config: WorkerConfig) -> None:
    if worker_module.stage_artifact_exists(job_dir, "asr"):
        return

    server = LlamaServer(
        LlamaServerConfig(
            binary=config.llama_server_bin,
            model_path=config.granite_gguf,
            mmproj_path=config.granite_mmproj,
            host=config.llama_host,
            port=config.llama_port,
            startup_timeout=config.llama_startup_timeout,
        )
    )
    transport = UrllibTransport()
    try:
        def asr_factory(model_id: str) -> GraniteLlamaBackend:
            server.start()
            return GraniteLlamaBackend(model_id, server, transport)

        worker_module.run_job(
            job_dir,
            worker_config,
            asr_factory=asr_factory,
            stage="asr",
        )
    finally:
        server.close()


def _run_local_translation(job_dir: Path, config: Config, worker_config: WorkerConfig) -> None:
    if worker_module.stage_artifact_exists(job_dir, "translation"):
        return

    transport = UrllibTransport()

    def translation_factory(_model_id: str) -> OllamaTranslationBackend:
        return OllamaTranslationBackend(
            config.ollama_translation_model,
            config.ollama_url,
            transport,
        )

    worker_module.run_job(
        job_dir,
        worker_config,
        translation_factory=translation_factory,
        stage="translation",
    )


def run_local_job(job_dir: Path, config: Config, stage: LocalStage = "all") -> None:
    """Run local ASR and translation as independent runtime stages."""
    if stage not in {"all", "asr", "translation"}:
        raise ValueError(f"unknown local stage: {stage}")

    worker_config = _worker_config(config)
    if stage in {"all", "asr"}:
        _run_local_asr(job_dir, config, worker_config)
    if stage in {"all", "translation"}:
        _run_local_translation(job_dir, config, worker_config)
