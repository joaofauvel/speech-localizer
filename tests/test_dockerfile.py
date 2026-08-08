from pathlib import Path


def test_runpod_image_keeps_base_entrypoint_for_ssh():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["python", "-m", "speech_localizer.worker"]' in dockerfile
    assert 'ENTRYPOINT ["python", "-m", "speech_localizer.worker"]' not in dockerfile
