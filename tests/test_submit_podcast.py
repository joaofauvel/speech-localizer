import os
from pathlib import Path
from unittest.mock import patch

from scripts import submit_podcast
from scripts.submit_podcast import job_id_from_output, job_ids_from_output


def test_job_id_from_feed_output_uses_last_nonempty_line():
    assert job_id_from_output("Downloading...\nEpisode title\njob-123\n") == "job-123"


def test_job_ids_from_feed_output_returns_all_nonempty_lines():
    assert job_ids_from_output("job-123\n\njob-456\n") == ["job-123", "job-456"]


def test_local_backend_is_default_and_runs_without_runpod(tmp_path):
    calls = []

    def fake_run_sl(arguments, _environment, *, capture=False):
        calls.append((arguments, capture))
        if arguments[:2] == ["feed", "download"]:
            return "job-123\n"
        return ""

    environment = {
        "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
        "SL_OLLAMA_TRANSLATION_MODEL": "translategemma-local",
    }
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(submit_podcast, "_run_sl", side_effect=fake_run_sl),
    ):
        result = submit_podcast.main(["https://example.test/rss"])

    assert result == 0
    assert calls == [
        (["feed", "download", "https://example.test/rss"], True),
        (["local", "run", "job-123", "--stage", "all"], False),
        (["local", "synth", "job-123"], False),
    ]


def test_local_backend_processes_all_downloaded_jobs_and_honors_limit(tmp_path):
    calls = []

    def fake_run_sl(arguments, _environment, *, capture=False):
        calls.append((arguments, capture))
        if arguments[:2] == ["feed", "download"]:
            return "job-123\njob-456\n"
        return ""

    environment = {
        "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
        "SL_OLLAMA_TRANSLATION_MODEL": "translategemma-local",
    }
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(submit_podcast, "_run_sl", side_effect=fake_run_sl),
    ):
        result = submit_podcast.main(["--limit", "2", "https://example.test/rss"])

    assert result == 0
    assert calls == [
        (["feed", "download", "https://example.test/rss", "--limit", "2"], True),
        (["local", "run", "job-123", "--stage", "all"], False),
        (["local", "synth", "job-123"], False),
        (["local", "run", "job-456", "--stage", "all"], False),
        (["local", "synth", "job-456"], False),
    ]


def test_local_backend_rejects_keep_pod(tmp_path, capsys):
    environment = {
        "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
        "SL_OLLAMA_TRANSLATION_MODEL": "translategemma-local",
    }
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(submit_podcast, "_run_sl") as run_sl,
    ):
        result = submit_podcast.main(["--keep-pod", "https://example.test/rss"])

    assert result == 1
    assert "--keep-pod is only valid with --backend runpod" in capsys.readouterr().err
    run_sl.assert_not_called()


def test_local_backend_requires_model_configuration():
    with patch.dict(os.environ, {}, clear=True):
        result = submit_podcast.main(["https://example.test/rss"])

    assert result == 1


def test_runpod_backend_preserves_pod_workflow(tmp_path):
    calls = []

    def fake_run_sl(arguments, _environment, *, capture=False):
        calls.append((arguments, capture))
        if arguments[:2] == ["feed", "download"]:
            return "job-123\njob-456\n"
        return ""

    state = tmp_path / ".state"
    state.mkdir()
    (state / "pod-id").write_text("pod-123\n", encoding="utf-8")
    environment = {
        "SL_RUNPOD_IMAGE": "ghcr.io/example/speech-localizer:main",
        "SL_RUNPOD_GPU_ID": "NVIDIA GeForce RTX 4090",
        "HF_TOKEN": "hf-test-token",
    }
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(submit_podcast, "_run_sl", side_effect=fake_run_sl),
        patch.object(submit_podcast, "wait_for_ssh"),
        patch.object(Path, "cwd", return_value=tmp_path),
    ):
        result = submit_podcast.main(["--backend", "runpod", "https://example.test/rss"])

    assert result == 0
    assert calls == [
        (["pod", "start"], False),
        (["feed", "download", "https://example.test/rss"], True),
        (["job", "submit", "job-123"], False),
        (["job", "run", "job-123", "--stage", "all"], False),
        (["job", "pull", "job-123"], False),
        (["local", "synth", "job-123"], False),
        (["job", "submit", "job-456"], False),
        (["job", "run", "job-456", "--stage", "all"], False),
        (["job", "pull", "job-456"], False),
        (["local", "synth", "job-456"], False),
        (["pod", "stop"], False),
    ]
