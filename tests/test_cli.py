import os
import shlex
from unittest.mock import patch

import pytest

from speech_localizer import cli as cli_module
from speech_localizer.cli import main
from speech_localizer.config import load_config
from speech_localizer.feed import Episode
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


def test_load_config_worker_mode_uses_safe_runpod_defaults():
    config = load_config({}, require_runpod=False)

    assert config.runpod_image == "worker"
    assert config.runpod_gpu_id == "worker"


class FakeClient:
    def __init__(self):
        self.downloaded = []
        self.uploaded = []
        self.remote_commands = []

    def download(self, _pod_id, remote_path, local_path):
        self.downloaded.append((remote_path, str(local_path)))

    def upload(self, _pod_id, local_path, remote_path):
        self.uploaded.append((str(local_path), remote_path))

    def run_remote(self, _pod_id, command):
        self.remote_commands.append(command)


def test_job_submit_uploads_existing_generated_artifacts(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    (job_dir / "asr/transcript.json").write_text("[]", encoding="utf-8")
    (job_dir / "translation/segments.es.json").write_text("[]", encoding="utf-8")
    (job_dir / "translation/text.es.txt").write_text("Texto de prueba.\n", encoding="utf-8")
    update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    update_stage(job_dir, "translation", "complete", "translation/segments.es.json")
    client = FakeClient()

    with patch("speech_localizer.cli.read_pod_id", return_value="pod-123"):
        result = run_cli(["job", "submit", job_dir.name], repo_dir=tmp_path, client=client)

    assert result == 0
    remote_dir = f"/workspace/jobs/{job_dir.name}"
    assert client.uploaded == [
        (str(job_dir / "source"), f"{remote_dir}/source"),
        (str(job_dir / "asr"), f"{remote_dir}/asr"),
        (str(job_dir / "translation"), f"{remote_dir}/translation"),
        (str(job_dir / "manifest.json"), f"{remote_dir}/manifest.json"),
    ]


def test_job_run_uses_worker_virtualenv(tmp_path):
    client = FakeClient()

    with patch("speech_localizer.cli.read_pod_id", return_value="pod-123"):
        result = run_cli(
            ["job", "run", "episode-abc", "--stage", "all"],
            repo_dir=tmp_path,
            client=client,
        )

    assert result == 0
    worker_script = shlex.join(
        [
            "env",
            "SL_RUNPOD_IMAGE=ghcr.io/example/speech-localizer:main",
            "SL_RUNPOD_GPU_ID=NVIDIA GeForce RTX 4090",
            "SL_CHUNK_SECONDS=60",
            "SL_ASR_MODEL_ID=ibm-granite/granite-speech-4.1-2b",
            "SL_TRANSLATION_MODEL_ID=google/translategemma-12b-it",
            "PYTHONPATH=/usr/local/lib/python3.12/dist-packages",
            "/app/.venv/bin/python",
            "-m",
            "speech_localizer.worker",
            "--job-dir",
            "/workspace/jobs/episode-abc",
            "--stage",
            "all",
        ]
    )
    assert client.remote_commands == [["sh", "-c", shlex.quote(worker_script)]]


def test_job_pull_downloads_only_generated_artifacts(tmp_path):
    client = FakeClient()
    job_dir = tmp_path / "jobs" / "episode-abc"
    job_dir.mkdir(parents=True)

    with patch("speech_localizer.cli.read_pod_id", return_value="pod-123"):
        result = run_cli(["job", "pull", "episode-abc"], repo_dir=tmp_path, client=client)

    assert result == 0
    assert client.downloaded == [
        ("/workspace/jobs/episode-abc/asr/.", str(job_dir / "asr")),
        ("/workspace/jobs/episode-abc/translation/.", str(job_dir / "translation")),
        ("/workspace/jobs/episode-abc/manifest.json", str(job_dir / "manifest.json")),
    ]


def test_feed_download_does_not_require_runpod_configuration(tmp_path):
    episode = Episode(
        guid="episode-1",
        title="Episode 1",
        published="2026-01-01",
        enclosure_url="https://example.test/episode.mp3",
        filename="episode.mp3",
    )
    source = tmp_path / "downloaded.mp3"
    source.write_bytes(b"audio")
    job_dir = tmp_path / "jobs" / "episode-1"

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b"<rss />"

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("speech_localizer.cli.urllib.request.urlopen", return_value=FakeResponse()),
        patch("speech_localizer.cli.parse_feed", return_value=[episode]),
        patch("speech_localizer.cli.download_episode", return_value=source),
        patch("speech_localizer.cli.create_job", return_value=job_dir),
        patch(
            "speech_localizer.cli._client",
            side_effect=AssertionError("feed built a RunPod client"),
        ),
    ):
        result = main(["feed", "download", "https://example.test/rss"], repo_dir=tmp_path)

    assert result == 0


def test_local_run_dispatches_without_runpod_configuration(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    environment = {
        "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
        "SL_OLLAMA_TRANSLATION_MODEL": "translategemma-local",
    }

    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(cli_module, "run_local_job") as run_local_job,
    ):
        result = main(["local", "run", job_dir.name, "--stage", "translation"], repo_dir=tmp_path)

    assert result == 0
    run_local_job.assert_called_once()
    called_job, called_config = run_local_job.call_args.args[:2]
    assert called_job == job_dir
    assert called_config.granite_gguf == tmp_path / "granite.gguf"
    assert called_config.ollama_translation_model == "translategemma-local"
    assert run_local_job.call_args.kwargs == {"stage": "translation"}


def test_local_run_requires_local_configuration(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")

    with patch.dict(os.environ, {}, clear=True):
        result = main(["local", "run", job_dir.name], repo_dir=tmp_path)

    assert result == 1


@pytest.mark.parametrize("argv", [["pod", "status"], ["job", "run", "episode-abc"]])
def test_runpod_commands_require_runpod_configuration(tmp_path, argv, capsys):
    with patch.dict(os.environ, {}, clear=True):
        result = main(argv, repo_dir=tmp_path)

    assert result == 1
    assert "SL_RUNPOD_IMAGE is required" in capsys.readouterr().err


def test_local_synth_does_not_require_configuration(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    translation = job_dir / "translation" / "text.es.txt"
    translation.write_text("Texto de prueba.\n", encoding="utf-8")
    update_stage(job_dir, "translation", "complete", "translation/segments.es.json")

    with patch.dict(os.environ, {}, clear=True):
        result = main(["local", "synth", job_dir.name], repo_dir=tmp_path)

    assert result == 0
    assert (job_dir / "local/source.txt").read_text(encoding="utf-8") == "Texto de prueba.\n"


def test_local_synth_prepares_abogen_input(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    translation = job_dir / "translation" / "text.es.txt"
    translation.write_text("Texto de prueba.\n", encoding="utf-8")
    update_stage(job_dir, "translation", "complete", "translation/segments.es.json")

    result = run_cli(["local", "synth", job_dir.name], repo_dir=tmp_path)

    assert result == 0
    assert (job_dir / "local/source.txt").read_text(encoding="utf-8") == "Texto de prueba.\n"
