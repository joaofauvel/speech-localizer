import pytest

from speech_localizer import local_worker
from speech_localizer.audio import AudioChunk
from speech_localizer.config import load_config
from speech_localizer.manifest import read_manifest
from tests.conftest import make_job, make_job_with_asr_artifact


class FakeServer:
    def __init__(self, _config, events):
        self.events = events
        self.base_url = "http://127.0.0.1:9797"

    def start(self):
        self.events.append("asr-start")

    def close(self):
        self.events.append("asr-server-close")


class FakeGranite:
    def __init__(self, _model_id, _server, _transport, events):
        self.events = events

    def transcribe(self, _chunk):
        return "Source text."

    def close(self):
        self.events.append("asr-close")


class FakeOllama:
    def __init__(self, _model_id, _base_url, _transport, events, failures=0):
        self.events = events
        self.failures = failures
        self.events.append("translation-start")

    def translate(self, _text, source_lang_code="en", target_lang_code="es"):
        assert source_lang_code == "en"
        assert target_lang_code == "es"
        if self.failures:
            self.failures -= 1
            raise RuntimeError("translation failed")
        return "Texto traducido."

    def close(self):
        self.events.append("translation-close")


def local_config(tmp_path):
    model_path = tmp_path / "granite.gguf"
    model_path.write_bytes(b"model")
    return load_config(
        {
            "SL_RUNPOD_IMAGE": "image",
            "SL_RUNPOD_GPU_ID": "gpu",
            "SL_GRANITE_GGUF": str(model_path),
            "SL_OLLAMA_TRANSLATION_MODEL": "translategemma",
        }
    )


def fake_split_audio(_source, output_dir, chunk_seconds):
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk = output_dir / "chunk-00000.wav"
    chunk.write_bytes(b"wav")
    return [AudioChunk(0, chunk, 0.0, float(chunk_seconds))]


def test_run_local_job_separates_asr_and_translation_runtime_lifecycles(tmp_path, monkeypatch):
    job_dir = make_job(tmp_path, "episode.mp3")
    config = local_config(tmp_path)
    events = []
    monkeypatch.setattr(local_worker.worker_module, "split_audio", fake_split_audio)
    monkeypatch.setattr(
        local_worker,
        "LlamaServer",
        lambda _config: FakeServer(_config, events),
    )
    monkeypatch.setattr(
        local_worker,
        "GraniteLlamaBackend",
        lambda model_id, server, transport: FakeGranite(model_id, server, transport, events),
    )
    monkeypatch.setattr(
        local_worker,
        "OllamaTranslationBackend",
        lambda model_id, base_url, transport: FakeOllama(model_id, base_url, transport, events),
    )

    local_worker.run_local_job(job_dir, config, "all")

    assert events == [
        "asr-start",
        "asr-close",
        "asr-server-close",
        "translation-start",
        "translation-close",
    ]
    assert read_manifest(job_dir)["stages"]["translation"]["status"] == "complete"


def test_translation_only_does_not_start_asr_runtime(tmp_path, monkeypatch):
    job_dir = make_job_with_asr_artifact(tmp_path)
    config = local_config(tmp_path)
    events = []
    monkeypatch.setattr(
        local_worker,
        "LlamaServer",
        lambda _config: pytest.fail("ASR runtime must not start"),
    )
    monkeypatch.setattr(
        local_worker,
        "OllamaTranslationBackend",
        lambda model_id, base_url, transport: FakeOllama(model_id, base_url, transport, events),
    )

    local_worker.run_local_job(job_dir, config, "translation")

    assert events == ["translation-start", "translation-close"]


def test_failed_translation_can_be_retried_without_asr(tmp_path, monkeypatch):
    job_dir = make_job_with_asr_artifact(tmp_path)
    config = local_config(tmp_path)
    events = []
    failures = [1]
    monkeypatch.setattr(
        local_worker,
        "LlamaServer",
        lambda _config: pytest.fail("ASR runtime must not start"),
    )

    def make_translator(model_id, base_url, transport):
        return FakeOllama(model_id, base_url, transport, events, failures.pop() if failures else 0)

    monkeypatch.setattr(local_worker, "OllamaTranslationBackend", make_translator)

    with pytest.raises(RuntimeError, match="translation failed"):
        local_worker.run_local_job(job_dir, config, "translation")
    assert read_manifest(job_dir)["stages"]["translation"]["status"] == "failed"

    local_worker.run_local_job(job_dir, config, "translation")

    assert read_manifest(job_dir)["stages"]["translation"]["status"] == "complete"
    assert (job_dir / "translation/text.es.txt").read_text() == "Texto traducido.\n"


def test_translation_requires_asr_artifact_before_starting_ollama(tmp_path, monkeypatch):
    job_dir = make_job(tmp_path, "episode.mp3")
    config = local_config(tmp_path)
    monkeypatch.setattr(
        local_worker,
        "OllamaTranslationBackend",
        lambda *_args: pytest.fail("Ollama must not start without ASR"),
    )

    with pytest.raises(ValueError, match="translation requires a completed ASR stage"):
        local_worker.run_local_job(job_dir, config, "translation")

    assert not (job_dir / "translation/text.es.txt").exists()
