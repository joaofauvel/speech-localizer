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
            payload = {"host": "1.2.3.4", "port": 22222}
        else:
            payload = {"id": "pod-123", "desiredStatus": "RUNNING"}
        return CompletedProcess(call, 0, json.dumps(payload), "")


def make_config(tmp_path: Path) -> Config:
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


def test_ssh_info_maps_json_host_and_port(tmp_path):
    runner = FakeRunner()
    info = RunPodClient(make_config(tmp_path), runner).ssh_info("pod-123")

    assert info.host == "1.2.3.4"
    assert info.port == 22222
    assert info.user == "root"
