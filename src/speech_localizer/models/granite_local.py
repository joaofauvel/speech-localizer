"""Granite Speech adapter backed by a local llama-server."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from speech_localizer.local_runtime import HttpTransport, LlamaServer, encode_multipart

if TYPE_CHECKING:
    from speech_localizer.audio import AudioChunk


_TRANSCRIPTION_PROMPT = "transcribe the speech with proper punctuation and capitalization."
_SUCCESS_STATUS = 200


class GraniteLlamaBackend:
    """Transcribe WAV chunks through llama-server's audio endpoint."""

    def __init__(
        self,
        model_id: str,
        server: LlamaServer,
        transport: HttpTransport,
    ) -> None:
        """Create a backend for one running llama-server."""
        self._model_id = model_id
        self._server = server
        self._transport = transport

    def transcribe(self, chunk: AudioChunk) -> str:
        """Transcribe one normalized WAV chunk."""
        body, content_type = encode_multipart(
            {"model": self._model_id, "prompt": _TRANSCRIPTION_PROMPT},
            "file",
            chunk.path.name,
            "audio/wav",
            chunk.path.read_bytes(),
        )
        status, response_body = self._transport.request(
            "POST",
            f"{self._server.base_url}/v1/audio/transcriptions",
            body,
            {"Accept": "application/json", "Content-Type": content_type},
        )
        if status != _SUCCESS_STATUS:
            detail = response_body.decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"llama-server transcription failed ({status}){suffix}")
        try:
            value = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise ValueError("llama-server returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise TypeError("llama-server response must be an object")
        text = value.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("llama-server response has no transcription text")
        return text.strip()

    def close(self) -> None:
        """Release backend resources; the runner owns server shutdown."""
        return
