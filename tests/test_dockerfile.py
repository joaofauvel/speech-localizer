from pathlib import Path


def test_runpod_image_starts_ssh_and_keeps_worker_alive():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    entrypoint = Path("docker/entrypoint.sh").read_text(encoding="utf-8")

    assert "openssh-server" in dockerfile
    assert 'ENTRYPOINT ["/usr/local/bin/speech-localizer-entrypoint"]' in dockerfile
    assert 'CMD ["sleep", "infinity"]' in dockerfile
    assert "/usr/sbin/sshd" in entrypoint
    assert 'exec /opt/nvidia/nvidia_entrypoint.sh "$@"' in entrypoint


def test_local_dockerfile_builds_cuda_llama_server_and_packages_pipeline():
    dockerfile = Path("docker/local.Dockerfile").read_text(encoding="utf-8")

    assert "nvidia/cuda:13.3.1-devel-ubuntu24.04" in dockerfile
    assert "nvidia/cuda:13.3.1-runtime-ubuntu24.04" in dockerfile
    assert "GGML_CUDA=ON" in dockerfile
    assert "libcuda.so.1" in dockerfile
    assert "rpath-link" in dockerfile
    assert "llama-server" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "COPY scripts ./scripts" in dockerfile


def test_compose_orchestrates_ollama_and_one_shot_pipeline():
    compose = Path("compose.yaml").read_text(encoding="utf-8")

    assert "ollama/ollama" in compose
    assert "translategemma:4b-it-q4_K_M" in compose
    assert "ollama-init" in compose
    assert "service_completed_successfully" in compose
    assert "SL_OLLAMA_URL: http://ollama:11434" in compose
    assert "SL_GRANITE_MMPROJ: /models/mmproj-model-f16.gguf" in compose
    assert compose.count("runtime: nvidia") == 2
    assert compose.count("NVIDIA_VISIBLE_DEVICES: all") == 2
    assert compose.count("NVIDIA_DRIVER_CAPABILITIES: compute,utility") == 2
    assert "gpus: all" not in compose
    assert "${JOBS_DIR:-./jobs}:/app/jobs" in compose


def test_submit_script_uses_dotenv_without_requiring_direnv():
    script = Path("scripts/submit-podcast").read_text(encoding="utf-8")

    assert "--env-file .env" in script
    assert "direnv" not in script
