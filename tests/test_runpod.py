import json
from pathlib import Path
from subprocess import CompletedProcess

from speech_localizer.config import Config
from speech_localizer.runpod import RunPodClient


class FakeRunner:
    def __init__(self):
        self.calls = []

    def run(self, args, *, _capture_output=True):
        call = list(args)
        self.calls.append(call)
        if call[:3] == ["runpodctl", "pod", "create"]:
            payload = {"id": "pod-123"}
        elif call[:3] == ["runpodctl", "ssh", "info"]:
            payload = {
                "ip": "1.2.3.4",
                "port": 22222,
                "ssh_key": {
                    "path": "/home/julia/.runpod/ssh/runpodctl-ssh-key",
                },
            }
        else:
            payload = {"id": "pod-123", "desiredStatus": "RUNNING"}
        return CompletedProcess(call, 0, json.dumps(payload), "")


def make_config(tmp_path: Path, huggingface_token: str | None = None) -> Config:
    return Config(
        repo_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        state_dir=tmp_path / ".state",
        runpod_image="ghcr.io/example/speech-localizer:main",
        runpod_gpu_id="NVIDIA GeForce RTX 4090",
        runpod_container_disk_gb=60,
        runpod_pod_name="speech-localizer",
        remote_jobs_dir="/workspace/jobs",
        ssh_user="root",
        chunk_seconds=60,
        asr_model_id="fake-asr",
        translation_model_id="fake-translation",
        granite_gguf=tmp_path / "granite.gguf",
        llama_server_bin="llama-server",
        llama_host="127.0.0.1",
        llama_port=9797,
        llama_startup_timeout=60,
        ollama_url="http://127.0.0.1:11434",
        ollama_translation_model="fake-translation-local",
        huggingface_token=huggingface_token,
    )


def test_create_uses_current_runpodctl_flags(tmp_path):
    runner = FakeRunner()
    client = RunPodClient(make_config(tmp_path), runner)

    assert client.create() == "pod-123"
    assert runner.calls[0][:4] == ["runpodctl", "pod", "create", "--name"]
    gpu_index = runner.calls[0].index("--gpu-id")
    assert runner.calls[0][gpu_index : gpu_index + 2] == [
        "--gpu-id",
        "NVIDIA GeForce RTX 4090",
    ]
    ports_index = runner.calls[0].index("--ports")
    assert runner.calls[0][ports_index : ports_index + 2] == [
        "--ports",
        "22/tcp",
    ]


def test_create_forwards_huggingface_token_to_pod(tmp_path):
    runner = FakeRunner()
    RunPodClient(make_config(tmp_path, "hf-test-token"), runner).create()

    env_index = runner.calls[0].index("--env")
    assert json.loads(runner.calls[0][env_index + 1]) == {
        "HF_TOKEN": "hf-test-token",
    }


def test_ssh_info_maps_json_host_and_port(tmp_path):
    runner = FakeRunner()
    info = RunPodClient(make_config(tmp_path), runner).ssh_info("pod-123")

    assert info.host == "1.2.3.4"
    assert info.port == 22222
    assert info.user == "root"
    assert info.key_path == "/home/julia/.runpod/ssh/runpodctl-ssh-key"


def test_upload_creates_remote_directory_for_directory_sources(tmp_path):
    runner = FakeRunner()
    source = tmp_path / "source"
    source.mkdir()
    (source / "audio.wav").write_bytes(b"audio")

    RunPodClient(make_config(tmp_path), runner).upload(
        "pod-123",
        source,
        "/workspace/jobs/episode/source",
    )

    assert runner.calls[1][-3:] == [
        "mkdir",
        "-p",
        "/workspace/jobs/episode/source",
    ]


def test_remote_commands_use_runpod_key(tmp_path):
    runner = FakeRunner()
    RunPodClient(make_config(tmp_path), runner).run_remote(
        "pod-123",
        ["true"],
    )

    assert runner.calls[-1] == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-i",
        "/home/julia/.runpod/ssh/runpodctl-ssh-key",
        "-p",
        "22222",
        "root@1.2.3.4",
        "true",
    ]
