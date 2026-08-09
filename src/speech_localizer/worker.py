"""Resumable ASR and translation worker."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, TypeAlias, cast

from speech_localizer.audio import AudioChunk, split_audio
from speech_localizer.config import load_config
from speech_localizer.jobs import job_source
from speech_localizer.manifest import read_manifest, update_stage
from speech_localizer.models.granite import GraniteSpeechBackend
from speech_localizer.models.translategemma import TranslateGemmaBackend
from speech_localizer.segments import (
    Segment,
    TranslatedSegment,
    render_translation_text,
    validate_translations,
)


class ASRBackendProtocol(Protocol):
    """Protocol for an injectable ASR backend."""

    def transcribe(self, chunk: AudioChunk) -> str:
        """Transcribe one audio chunk."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...


class TranslationBackendProtocol(Protocol):
    """Protocol for an injectable translation backend."""

    def translate(
        self,
        text: str,
        source_lang_code: str = "en",
        target_lang_code: str = "es",
    ) -> str:
        """Translate one source segment."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...


ASRFactory: TypeAlias = Callable[[str], ASRBackendProtocol]
TranslationFactory: TypeAlias = Callable[[str], TranslationBackendProtocol]


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Configuration needed by the remote worker stages."""

    chunk_seconds: int
    asr_model_id: str
    translation_model_id: str


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _segment_from_object(value: object) -> Segment:
    if not isinstance(value, Mapping):
        raise TypeError("segment must be an object")
    segment_id = value.get("id")
    start_seconds = value.get("start_seconds")
    end_seconds = value.get("end_seconds")
    text = value.get("text")
    if not isinstance(segment_id, int) or not isinstance(text, str):
        raise TypeError("segment has invalid id or text")
    if not isinstance(start_seconds, (int, float)) or not isinstance(end_seconds, (int, float)):
        raise TypeError("segment has invalid timing")
    return Segment(
        id=segment_id,
        start_seconds=float(start_seconds),
        end_seconds=float(end_seconds),
        text=text,
    )


def _read_segments(path: Path) -> list[Segment]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, list):
        raise TypeError(f"segment artifact must contain a list: {path}")
    return [_segment_from_object(item) for item in cast("list[object]", value)]


def _run_asr(
    job_dir: Path,
    config: WorkerConfig,
    factory: ASRFactory,
) -> None:
    update_stage(job_dir, "asr", "running")
    backend: ASRBackendProtocol | None = None
    try:
        source = job_source(job_dir)
        chunks_dir = job_dir / "asr" / "chunks"
        chunks = split_audio(source, chunks_dir, config.chunk_seconds)
        backend = factory(config.asr_model_id)
        segments = [
            Segment(
                id=chunk.index,
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                text=backend.transcribe(chunk),
            )
            for chunk in chunks
        ]
        _write_json(job_dir / "asr" / "transcript.json", [asdict(segment) for segment in segments])
        update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    except Exception as exc:
        update_stage(job_dir, "asr", "failed", error=str(exc))
        raise
    finally:
        if backend is not None:
            backend.close()


def _run_translation(
    job_dir: Path,
    config: WorkerConfig,
    factory: TranslationFactory,
) -> None:
    update_stage(job_dir, "translation", "running")
    backend: TranslationBackendProtocol | None = None
    try:
        source_segments = _read_segments(job_dir / "asr" / "transcript.json")
        backend = factory(config.translation_model_id)
        translated = [
            TranslatedSegment(
                id=segment.id,
                start_seconds=segment.start_seconds,
                end_seconds=segment.end_seconds,
                source_text=segment.text,
                target_text=backend.translate(segment.text),
            )
            for segment in source_segments
        ]
        validate_translations(source_segments, translated)
        _write_json(
            job_dir / "translation" / "segments.es.json",
            [asdict(segment) for segment in translated],
        )
        text_path = job_dir / "translation" / "text.es.txt"
        text_path.write_text(render_translation_text(translated), encoding="utf-8")
        update_stage(job_dir, "translation", "complete", "translation/segments.es.json")
    except Exception as exc:
        update_stage(job_dir, "translation", "failed", error=str(exc))
        raise
    finally:
        if backend is not None:
            backend.close()


def stage_artifact_exists(job_dir: Path, stage: str) -> bool:
    """Return whether a manifest stage is complete and its artifact exists."""
    manifest = read_manifest(job_dir)
    stages = manifest.get("stages")
    if not isinstance(stages, Mapping):
        raise TypeError("manifest has invalid stages")
    stage_value = stages.get(stage)
    if not isinstance(stage_value, Mapping):
        raise TypeError(f"manifest has invalid {stage} stage")
    if stage_value.get("status") != "complete":
        return False
    artifact = stage_value.get("artifact")
    return isinstance(artifact, str) and (job_dir / artifact).is_file()


def run_job(
    job_dir: Path,
    config: WorkerConfig,
    asr_factory: ASRFactory | None = None,
    translation_factory: TranslationFactory | None = None,
    stage: str = "all",
) -> None:
    """Run selected worker stages, reusing complete artifacts."""
    if stage not in {"all", "asr", "translation"}:
        raise ValueError(f"unknown worker stage: {stage}")
    manifest = read_manifest(job_dir)
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        raise TypeError("manifest has invalid stages")

    asr_complete = stage_artifact_exists(job_dir, "asr")
    translation_complete = stage_artifact_exists(job_dir, "translation")
    asr = asr_factory or GraniteSpeechBackend
    translator = translation_factory or TranslateGemmaBackend

    if stage in {"all", "asr"} and not asr_complete:
        _run_asr(job_dir, config, asr)
        asr_complete = True
    if stage in {"all", "translation"} and not translation_complete:
        if not asr_complete:
            raise ValueError("translation requires a completed ASR stage")
        _run_translation(job_dir, config, translator)


def build_parser() -> argparse.ArgumentParser:
    """Build the worker command-line parser."""
    parser = argparse.ArgumentParser(prog="speech-localizer-worker")
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "asr", "translation"), default="all")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the worker CLI and map failures to stable exit codes."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(require_runpod=False)
        run_job(
            args.job_dir,
            WorkerConfig(
                chunk_seconds=config.chunk_seconds,
                asr_model_id=config.asr_model_id,
                translation_model_id=config.translation_model_id,
            ),
            stage=args.stage,
        )
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"{exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
