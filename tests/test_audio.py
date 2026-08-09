import subprocess

import pytest

from speech_localizer.audio import build_ffmpeg_command, split_audio


def test_build_ffmpeg_command_normalizes_and_segments(tmp_path):
    command = build_ffmpeg_command(tmp_path / "input.mp3", tmp_path / "chunks", 60)
    assert command[:2] == ["ffmpeg", "-y"]
    assert "-ac" in command
    assert command[command.index("-ac") + 1] == "1"
    assert "-ar" in command
    assert command[command.index("-ar") + 1] == "16000"
    assert command[-1].endswith("chunk-%05d.wav")


def test_split_audio_runs_ffmpeg_and_returns_ordered_chunks(tmp_path):
    output_dir = tmp_path / "chunks"
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        (output_dir / "chunk-00001.wav").write_bytes(b"one")
        (output_dir / "chunk-00000.wav").write_bytes(b"zero")
        return subprocess.CompletedProcess(command, 0, "", "")

    chunks = split_audio(tmp_path / "episode.mp3", output_dir, 60, runner=runner)

    assert [chunk.index for chunk in chunks] == [0, 1]
    assert [chunk.start_seconds for chunk in chunks] == [0, 60]
    assert [chunk.end_seconds for chunk in chunks] == [60, 120]
    assert calls[0][1] == {"check": True, "capture_output": True, "text": True}


def test_split_audio_reports_ffmpeg_failure(tmp_path):
    def runner(command, **_kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="bad audio")

    with pytest.raises(RuntimeError, match="ffmpeg failed: bad audio"):
        split_audio(tmp_path / "episode.mp3", tmp_path / "chunks", runner=runner)


def test_split_audio_rejects_empty_ffmpeg_output(tmp_path):
    def runner(command, **_kwargs):
        return subprocess.CompletedProcess(command, 0, "", "")

    with pytest.raises(RuntimeError, match="ffmpeg produced no chunks"):
        split_audio(tmp_path / "episode.mp3", tmp_path / "chunks", runner=runner)
