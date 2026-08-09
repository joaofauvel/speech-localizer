"""TranslateGemma adapter backed by a local Ollama server."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from speech_localizer.local_runtime import HttpTransport


_SUCCESS_STATUS = 200


class OllamaTranslationBackend:
    """Translate text through Ollama's chat API."""

    def __init__(self, model_id: str, base_url: str, transport: HttpTransport) -> None:
        """Create a backend for one configured Ollama model."""
        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._closed = False

    def translate(
        self,
        text: str,
        source_lang_code: str = "en",
        target_lang_code: str = "es",
    ) -> str:
        """Translate one source segment and return only generated text."""
        if not text.strip():
            raise ValueError("translation input must not be empty")
        source_language = {"en": "English"}.get(source_lang_code, source_lang_code)
        target_language = {"es": "Spanish"}.get(target_lang_code, target_lang_code)
        language_prompt = (
            f"Translate the following {source_language} text to {target_language}. "
            f"Return only the translation.\n\n{text}"
        )
        request = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": language_prompt}],
            "stream": False,
        }
        status, response_body = self._request("/api/chat", request)
        if status != _SUCCESS_STATUS:
            detail = response_body.decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"Ollama translation failed ({status}){suffix}")
        value = self._decode_object(response_body)
        message = value.get("message")
        if not isinstance(message, dict):
            raise TypeError("Ollama response has no message object")
        result = message.get("content")
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Ollama response has no translation text")
        return result.strip()

    def close(self) -> None:
        """Ask Ollama to unload the configured model."""
        if self._closed:
            return
        self._closed = True
        try:
            self._request("/api/generate", {"model": self._model_id, "keep_alive": 0})
        except RuntimeError:
            return

    def _request(self, path: str, payload: dict[str, object]) -> tuple[int, bytes]:
        body = json.dumps(payload).encode("utf-8")
        return self._transport.request(
            "POST",
            f"{self._base_url}{path}",
            body,
            {"Accept": "application/json", "Content-Type": "application/json"},
        )

    @staticmethod
    def _decode_object(response_body: bytes) -> dict[str, Any]:
        try:
            value = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise ValueError("Ollama returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise TypeError("Ollama response must be an object")
        return value
