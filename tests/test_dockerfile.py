from pathlib import Path


def test_runpod_image_starts_ssh_and_keeps_worker_alive():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    entrypoint = Path("docker/entrypoint.sh").read_text(encoding="utf-8")

    assert "openssh-server" in dockerfile
    assert 'ENTRYPOINT ["/usr/local/bin/speech-localizer-entrypoint"]' in dockerfile
    assert 'CMD ["sleep", "infinity"]' in dockerfile
    assert "/usr/sbin/sshd" in entrypoint
    assert 'exec /opt/nvidia/nvidia_entrypoint.sh "$@"' in entrypoint
