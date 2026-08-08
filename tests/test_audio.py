from speech_localizer.audio import build_ffmpeg_command


def test_build_ffmpeg_command_normalizes_and_segments(tmp_path):
    command = build_ffmpeg_command(tmp_path / "input.mp3", tmp_path / "chunks", 60)
    assert command[:2] == ["ffmpeg", "-y"]
    assert "-ac" in command
    assert command[command.index("-ac") + 1] == "1"
    assert "-ar" in command
    assert command[command.index("-ar") + 1] == "16000"
    assert command[-1].endswith("chunk-%05d.wav")
