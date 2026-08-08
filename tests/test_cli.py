import pytest

from speech_localizer.config import load_config


def test_load_config_uses_safe_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_config(
        {
            "SL_RUNPOD_IMAGE": "ghcr.io/example/speech-localizer:main",
            "SL_RUNPOD_GPU_ID": "NVIDIA GeForce RTX 4090",
        }
    )
    assert config.jobs_dir == tmp_path / "jobs"
    assert config.state_dir == tmp_path / ".state"
    assert config.chunk_seconds == 60
    assert config.asr_model_id == "ibm-granite/granite-3.2-8b-speech"
    assert config.translation_model_id == "google/translategemma-4b-it"


def test_load_config_requires_runpod_image_and_gpu():
    with pytest.raises(ValueError, match="SL_RUNPOD_IMAGE"):
        load_config({})
