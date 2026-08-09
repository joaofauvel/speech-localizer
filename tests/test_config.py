from pathlib import Path

import pytest
import tomllib

from speech_localizer.config import load_config


def test_local_config_requires_both_model_settings():
    with pytest.raises(ValueError, match="SL_GRANITE_GGUF"):
        load_config({}, require_runpod=False, require_local=True)

    with pytest.raises(ValueError, match="SL_OLLAMA_TRANSLATION_MODEL"):
        load_config(
            {"SL_GRANITE_GGUF": "/models/granite.gguf"},
            require_runpod=False,
            require_local=True,
        )


def test_local_config_accepts_model_and_runtime_settings(tmp_path):
    config = load_config(
        {
            "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
            "SL_GRANITE_MMPROJ": str(tmp_path / "mmproj-model-f16.gguf"),
            "SL_OLLAMA_TRANSLATION_MODEL": "translategemma:4b-q4",
            "SL_LLAMA_SERVER_BIN": "/usr/local/bin/llama-server",
            "SL_LLAMA_HOST": "127.0.0.2",
            "SL_LLAMA_PORT": "9876",
            "SL_LLAMA_STARTUP_TIMEOUT": "90",
            "SL_OLLAMA_URL": "http://127.0.0.2:11434",
        },
        require_runpod=False,
        require_local=True,
    )

    assert config.granite_gguf == tmp_path / "granite.gguf"
    assert config.granite_mmproj == tmp_path / "mmproj-model-f16.gguf"
    assert config.llama_server_bin == "/usr/local/bin/llama-server"
    assert config.llama_host == "127.0.0.2"
    assert config.llama_port == 9876
    assert config.llama_startup_timeout == 90
    assert config.ollama_url == "http://127.0.0.2:11434"
    assert config.ollama_translation_model == "translategemma:4b-q4"


def test_worker_config_mode_keeps_safe_defaults():
    config = load_config({}, require_runpod=False)

    assert config.runpod_image == "worker"
    assert config.runpod_gpu_id == "worker"


def test_coverage_report_requires_eighty_percent():
    with (Path(__file__).parents[1] / "pyproject.toml").open("rb") as file:
        pyproject = tomllib.load(file)

    assert pyproject["tool"]["coverage"]["report"]["fail_under"] == 80
