import json
from pathlib import Path

import pytest

from speech_localizer.audio import AudioChunk
from speech_localizer.local_runtime import LlamaServer, LlamaServerConfig
from speech_localizer.models.granite_local import GraniteLlamaBackend
from speech_localizer.models.ollama import OllamaTranslationBackend


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def request(self, method, url, body, headers, timeout=None):
        self.requests.append((method, url, body, dict(headers), timeout))
        return self.responses.pop(0)


def granite_server(tmp_path: Path) -> LlamaServer:
    return LlamaServer(
        LlamaServerConfig(
            binary="llama-server",
            model_path=tmp_path / "granite.gguf",
            host="127.0.0.1",
            port=9797,
            startup_timeout=1,
        )
    )


def test_granite_transcribes_chunk_with_multipart_audio(tmp_path):
    transport = FakeTransport([(200, b'{"text":"Hello, world."}')])
    backend = GraniteLlamaBackend("granite", granite_server(tmp_path), transport)
    chunk_path = tmp_path / "chunk-00000.wav"
    chunk_path.write_bytes(b"RIFF test wav")

    result = backend.transcribe(AudioChunk(0, chunk_path, 0.0, 60.0))

    assert result == "Hello, world."
    method, url, body, headers, _timeout = transport.requests[0]
    assert method == "POST"
    assert url == "http://127.0.0.1:9797/v1/audio/transcriptions"
    assert transport.requests[0][4] is None
    assert headers["Content-Type"].startswith("multipart/form-data; boundary=")
    assert b'name="model"' in body
    assert b'filename="chunk-00000.wav"' in body
    assert b"transcribe the speech with proper punctuation and capitalization." in body
    assert b"RIFF test wav" in body


def test_granite_rejects_http_and_empty_responses(tmp_path):
    chunk_path = tmp_path / "chunk.wav"
    chunk_path.write_bytes(b"wav")

    responses = [(500, b'{"error":"bad"}'), (200, b"{}"), (200, b'{"text":""}')]
    for response in responses:
        backend = GraniteLlamaBackend(
            "granite", granite_server(tmp_path), FakeTransport([response])
        )
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            backend.transcribe(AudioChunk(0, chunk_path, 0.0, 1.0))


def test_ollama_translates_and_unloads_model():
    response = (200, b'{"message":{"content":"Hola, mundo."}}')
    transport = FakeTransport([response, (200, b"{}")])
    backend = OllamaTranslationBackend(
        "translategemma:4b-q4",
        "http://127.0.0.1:11434",
        transport,
    )

    result = backend.translate("Hello, world.")
    backend.close()

    assert result == "Hola, mundo."
    translate_request = json.loads(transport.requests[0][2])
    assert transport.requests[0][0] == "POST"
    assert transport.requests[0][1] == "http://127.0.0.1:11434/api/chat"
    assert translate_request["model"] == "translategemma:4b-q4"
    assert translate_request["stream"] is False
    assert translate_request["messages"] == [
        {
            "role": "user",
            "content": (
                "Translate the following English text to Spanish. Return only the translation.\n\n"
                "Hello, world."
            ),
        }
    ]

    unload_request = json.loads(transport.requests[1][2])
    assert unload_request == {"model": "translategemma:4b-q4", "keep_alive": 0}


def test_ollama_rejects_empty_input_and_malformed_responses():
    backend = OllamaTranslationBackend("translation", "http://ollama", FakeTransport([]))
    with pytest.raises(ValueError, match="must not be empty"):
        backend.translate("  ")

    responses = [
        (500, b"bad"),
        (200, b"{}"),
        (200, b'{"message":{}}'),
        (200, b'{"message":{"content":""}}'),
    ]
    for response in responses:
        backend = OllamaTranslationBackend(
            "translation", "http://ollama", FakeTransport([response])
        )
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            backend.translate("Hello")
