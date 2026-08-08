"""Audio normalization and fixed-duration chunking."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A normalized WAV chunk and its approximate source offset."""

    index: int
    path: Path
    start_seconds: float
    end_seconds: float


def build_ffmpeg_command(source: Path, output_dir: Path, chunk_seconds: int) -> list[str]:
    """Build an FFmpeg command for mono 16 kHz PCM WAV chunks."""
    if chunk_seconds <= 0:
        message = "chunk_seconds must be positive"
        raise ValueError(message)
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-c:a",
        "pcm_s16le",
        str(output_dir / "chunk-%05d.wav"),
    ]


def split_audio(
    source: Path,
    output_dir: Path,
    chunk_seconds: int = 60,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[AudioChunk]:
    """Normalize and split source audio, returning ordered chunk metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_ffmpeg_command(source, output_dir, chunk_seconds)
    try:
        runner(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr or str(exc)
        raise RuntimeError(f"ffmpeg failed: {detail}") from exc

    paths = sorted(output_dir.glob("chunk-*.wav"))
    if not paths:
        raise RuntimeError(f"ffmpeg produced no chunks in {output_dir}")
    return [
        AudioChunk(
            index=index,
            path=path,
            start_seconds=index * chunk_seconds,
            end_seconds=(index + 1) * chunk_seconds,
        )
        for index, path in enumerate(paths)
    ]
