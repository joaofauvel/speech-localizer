import os
from unittest.mock import patch

import pytest

from speech_localizer.cli import main
from speech_localizer.config import load_config
from speech_localizer.manifest import update_stage
from tests.conftest import make_job


def run_cli(argv, repo_dir=None, client=None):
    environment = {
        "SL_RUNPOD_IMAGE": "ghcr.io/example/speech-localizer:main",
        "SL_RUNPOD_GPU_ID": "NVIDIA GeForce RTX 4090",
    }
    with patch.dict(os.environ, environment):
        return main(argv, repo_dir=repo_dir, client=client)


def test_load_config_uses_safe_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    environment = {
        "SL_RUNPOD_IMAGE": "ghcr.io/example/speech-localizer:main",
        "SL_RUNPOD_GPU_ID": "NVIDIA GeForce RTX 4090",
        "HF_TOKEN": "hf-test-token",
    }
    config = load_config(environment)
    assert config.jobs_dir == tmp_path / "jobs"
    assert config.state_dir == tmp_path / ".state"
    assert config.chunk_seconds == 60
    assert config.asr_model_id == "ibm-granite/granite-speech-4.1-2b"
    assert config.translation_model_id == "google/translategemma-12b-it"
    assert config.huggingface_token == environment["HF_TOKEN"]


def test_load_config_requires_runpod_image_and_gpu():
    with pytest.raises(ValueError, match="SL_RUNPOD_IMAGE"):
        load_config({})


class FakeClient:
    def __init__(self):
        self.downloaded = []

    def download(self, _pod_id, remote_path, local_path):
        self.downloaded.append((remote_path, str(local_path)))


def test_job_pull_downloads_only_generated_artifacts(tmp_path):
    client = FakeClient()
    job_dir = tmp_path / "jobs" / "episode-abc"
    job_dir.mkdir(parents=True)

    with patch("speech_localizer.cli.read_pod_id", return_value="pod-123"):
        result = run_cli(["job", "pull", "episode-abc"], repo_dir=tmp_path, client=client)

    assert result == 0
    assert client.downloaded == [
        ("/workspace/jobs/episode-abc/asr", str(job_dir / "asr")),
        ("/workspace/jobs/episode-abc/translation", str(job_dir / "translation")),
        ("/workspace/jobs/episode-abc/manifest.json", str(job_dir / "manifest.json")),
        ("/workspace/jobs/episode-abc/logs", str(job_dir / "logs")),
    ]


def test_local_synth_prepares_abogen_input(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    translation = job_dir / "translation" / "text.es.txt"
    translation.write_text("Texto de prueba.\n", encoding="utf-8")
    update_stage(job_dir, "translation", "complete", "translation/segments.es.json")

    result = run_cli(["local", "synth", job_dir.name], repo_dir=tmp_path)

    assert result == 0
    assert (job_dir / "local/source.txt").read_text(encoding="utf-8") == "Texto de prueba.\n"
