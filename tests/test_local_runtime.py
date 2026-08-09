import io
import subprocess
from email import policy
from email.parser import BytesParser
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import pytest

from speech_localizer.local_runtime import (
    LlamaServer,
    LlamaServerConfig,
    UrllibTransport,
    encode_multipart,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeProcess:
    def __init__(self, returncode=None, stderr="", wait_errors=0):
        self.returncode = returncode
        self.stderr = io.StringIO(stderr)
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        self.wait_errors = wait_errors
        self.wait_timeout = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_timeout = timeout
        self.wait_calls += 1
        if self.wait_calls <= self.wait_errors:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return self.returncode


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def request(self, method, url, body, headers, timeout=None):
        self.requests.append((method, url, body, headers, timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def server_config(timeout=1, mmproj_path=None):
    return LlamaServerConfig(
        binary="llama-server",
        model_path=Path("/models/granite.gguf"),
        mmproj_path=mmproj_path,
        host="127.0.0.1",
        port=9797,
        startup_timeout=timeout,
    )


def test_server_starts_with_expected_arguments_and_polls_health():
    process = FakeProcess()
    transport = FakeTransport([(503, b"loading"), (200, b"ok")])
    clock = FakeClock()

    server = LlamaServer(
        server_config(),
        process_factory=lambda *_args, **_kwargs: process,
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )

    server.start()

    assert server.base_url == "http://127.0.0.1:9797"
    assert transport.requests == [
        ("GET", "http://127.0.0.1:9797/health", None, {}, 1.0),
        ("GET", "http://127.0.0.1:9797/health", None, {}, 1.0),
    ]
    assert process.terminated is False


def test_server_passes_model_host_and_port_to_process_factory():
    process = FakeProcess()
    calls = []

    def process_factory(args, **kwargs):
        calls.append((args, kwargs))
        return process

    transport = FakeTransport([(200, b"ok")])
    server = LlamaServer(
        server_config(mmproj_path=Path("/models/mmproj-model-f16.gguf")),
        process_factory=process_factory,
        transport=transport,
    )

    server.start()

    assert calls == [
        (
            [
                "llama-server",
                "--model",
                "/models/granite.gguf",
                "--mmproj",
                "/models/mmproj-model-f16.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "9797",
            ],
            {"stdout": -3, "stderr": -1, "text": True},
        )
    ]


def test_server_timeout_closes_child_and_reports_readiness_failure():
    process = FakeProcess()
    transport = FakeTransport([RuntimeError("connection refused")] * 5)
    clock = FakeClock()
    server = LlamaServer(
        server_config(timeout=0.2),
        process_factory=lambda *_args, **_kwargs: process,
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )

    with pytest.raises(RuntimeError, match="did not become ready"):
        server.start()

    assert process.terminated is True
    assert process.wait_calls >= 1


def test_server_reports_child_exit_and_reaps_process():
    process = FakeProcess(returncode=2, stderr="bad model")
    server = LlamaServer(
        server_config(),
        process_factory=lambda *_args, **_kwargs: process,
        transport=FakeTransport([]),
    )

    with pytest.raises(RuntimeError, match="bad model"):
        server.start()

    assert process.wait_calls == 1
    assert process.terminated is False


def test_server_drains_bounded_stderr_before_reporting_child_exit():
    lines = "\n".join(f"stderr-{index}" for index in range(250))
    process = FakeProcess(returncode=2, stderr=lines)
    server = LlamaServer(
        server_config(),
        process_factory=lambda *_args, **_kwargs: process,
        transport=FakeTransport([]),
    )

    with pytest.raises(RuntimeError) as error:
        server.start()

    detail = str(error.value)
    assert "stderr-0" not in detail
    assert "stderr-50" in detail
    assert "stderr-249" in detail
    assert process.wait_calls == 1


def test_server_close_kills_process_when_graceful_wait_times_out():
    process = FakeProcess(wait_errors=1)
    server = LlamaServer(
        server_config(),
        process_factory=lambda *_args, **_kwargs: process,
        transport=FakeTransport([(200, b"ok")]),
    )
    server.start()

    server.close()

    assert process.terminated is True
    assert process.killed is True
    assert process.wait_calls == 2


def test_urllib_transport_returns_status_and_body():
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b"response"

    with patch(
        "speech_localizer.local_runtime.urllib.request.urlopen",
        return_value=Response(),
    ) as urlopen:
        result = UrllibTransport().request(
            "POST",
            "http://127.0.0.1:11434/api/chat",
            b"request",
            {"Content-Type": "application/json"},
        )

    assert result == (200, b"response")
    assert urlopen.call_args.kwargs == {"timeout": None}


def test_urllib_transport_accepts_explicit_short_timeout_for_health_checks():
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b"ok"

    with patch(
        "speech_localizer.local_runtime.urllib.request.urlopen",
        return_value=Response(),
    ) as urlopen:
        result = UrllibTransport().request(
            "GET",
            "http://127.0.0.1:9797/health",
            None,
            {},
            timeout=1.0,
        )

    assert result == (200, b"ok")
    assert urlopen.call_args.kwargs == {"timeout": 1.0}


def test_urllib_transport_maps_connection_errors_to_actionable_runtime_error():
    with patch(
        "speech_localizer.local_runtime.urllib.request.urlopen",
        side_effect=URLError("connection refused"),
    ), pytest.raises(RuntimeError, match="start the local runtime"):
        UrllibTransport().request("GET", "http://127.0.0.1:9797/health", None, {})


def test_encode_multipart_contains_fields_and_audio_payload():
    body, content_type = encode_multipart(
        {"model": "granite", "prompt": "transcribe"},
        "file",
        "chunk.wav",
        "audio/wav",
        b"wav-bytes",
    )

    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    )
    parts = list(message.iter_parts())

    assert [part.get_param("name", header="content-disposition") for part in parts] == [
        "model",
        "prompt",
        "file",
    ]
    assert parts[0].get_content() == "granite"
    assert parts[1].get_content() == "transcribe"
    assert parts[2].get_filename() == "chunk.wav"
    assert parts[2].get_content_type() == "audio/wav"
    assert parts[2].get_payload(decode=True) == b"wav-bytes"
