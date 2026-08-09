import json

from speech_localizer import worker as worker_module
from speech_localizer.audio import AudioChunk
from speech_localizer.manifest import read_manifest, update_stage
from speech_localizer.worker import WorkerConfig, run_job
from tests.conftest import make_job, make_job_with_asr_artifact


class FakeASR:
    def __init__(self):
        self.called = False

    def transcribe(self, _chunk):
        self.called = True
        return "Test source text."

    def close(self):
        return None


class ExplodingASR:
    def __init__(self):
        self.called = False

    def transcribe(self, _chunk):
        self.called = True
        raise AssertionError("ASR should not run for a completed stage")

    def close(self):
        return None


class FakeTranslator:
    def translate(self, _text, source_lang_code="en", target_lang_code="es"):
        assert source_lang_code == "en"
        assert target_lang_code == "es"
        return "Texto de prueba."

    def close(self):
        return None


def fake_split_audio(_source, output_dir, chunk_seconds):
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk = output_dir / "chunk-00000.wav"
    chunk.write_bytes(b"wav")
    return [AudioChunk(0, chunk, 0.0, float(chunk_seconds))]


def test_worker_writes_asr_and_translation_artifacts(tmp_path, monkeypatch):
    job_dir = make_job(tmp_path, "episode.mp3")
    monkeypatch.setattr(worker_module, "split_audio", fake_split_audio)

    run_job(
        job_dir,
        WorkerConfig(60, "fake-asr", "fake-translation"),
        asr_factory=lambda _: FakeASR(),
        translation_factory=lambda _: FakeTranslator(),
    )

    assert (job_dir / "asr/transcript.json").exists()
    assert (job_dir / "translation/segments.es.json").exists()
    assert (job_dir / "translation/text.es.txt").read_text() == "Texto de prueba.\n"
    assert read_manifest(job_dir)["stages"]["translation"]["status"] == "complete"


def test_worker_rebuilds_missing_artifacts_from_complete_manifest(tmp_path, monkeypatch):
    job_dir = make_job(tmp_path, "episode.mp3")
    update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    update_stage(job_dir, "translation", "complete", "translation/segments.es.json")
    monkeypatch.setattr(worker_module, "split_audio", fake_split_audio)
    asr = FakeASR()

    run_job(
        job_dir,
        WorkerConfig(60, "fake-asr", "fake-translation"),
        asr_factory=lambda _: asr,
        translation_factory=lambda _: FakeTranslator(),
    )

    assert asr.called is True
    assert (job_dir / "asr/transcript.json").exists()
    assert (job_dir / "translation/text.es.txt").read_text() == "Texto de prueba.\n"


def test_worker_skips_completed_asr_on_translation_retry(tmp_path):
    job_dir = make_job_with_asr_artifact(tmp_path)
    exploding_asr = ExplodingASR()

    run_job(
        job_dir,
        WorkerConfig(60, "fake-asr", "fake-translation"),
        asr_factory=lambda _: exploding_asr,
        translation_factory=lambda _: FakeTranslator(),
    )

    assert exploding_asr.called is False
    transcript = json.loads((job_dir / "asr/transcript.json").read_text())
    assert transcript[0]["text"] == "Existing source text."
