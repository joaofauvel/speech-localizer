"""Local llama-server lifecycle and HTTP helpers."""

from __future__ import annotations

import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Thread
from typing import IO, TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path


class HttpTransport(Protocol):
    """Minimal HTTP transport used by local model adapters and tests."""

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        """Send one HTTP request and return status code and response bytes."""
        ...


class _Process(Protocol):
    stderr: IO[str] | None

    def poll(self) -> int | None:
        """Return the exit code when the process has exited."""
        ...

    def terminate(self) -> None:
        """Request graceful process termination."""
        ...

    def kill(self) -> None:
        """Force process termination."""
        ...

    def wait(self, timeout: float | None = None) -> int | None:
        """Wait for process exit."""
        ...


ProcessFactory = Callable[..., _Process]
Clock = Callable[[], float]
Sleeper = Callable[[float], None]
_HEALTHY_STATUS = 200


@dataclass(frozen=True, slots=True)
class LlamaServerConfig:
    """Settings needed to start a local llama-server process."""

    binary: str
    model_path: Path
    host: str
    port: int
    startup_timeout: int
    mmproj_path: Path | None = None


class UrllibTransport:
    """HTTP transport implemented with Python's standard library."""

    def request(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        """Send an HTTP request and map connection failures to clear errors."""
        request = urllib.request.Request(  # noqa: S310
            url,
            data=body,
            headers=dict(headers),
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            raise RuntimeError(
                f"could not reach {url}; start the local runtime and verify its address: {exc}"
            ) from exc


def encode_multipart(
    fields: Mapping[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    payload: bytes,
) -> tuple[bytes, str]:
    """Encode text fields and one binary file as a multipart request body."""
    boundary = f"speech-localizer-{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value.encode())
        body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    )
    body.extend(f"Content-Type: {content_type}\r\n\r\n".encode())
    body.extend(payload)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


class LlamaServer:
    """Manage one llama-server process and wait for its HTTP health endpoint."""

    _POLL_INTERVAL_SECONDS = 0.1
    _HEALTH_REQUEST_TIMEOUT_SECONDS = 1.0
    _CLOSE_TIMEOUT_SECONDS = 5.0
    _STDERR_BUFFER_LINES = 200
    _STDERR_DRAIN_TIMEOUT_SECONDS = 1.0

    def __init__(
        self,
        config: LlamaServerConfig,
        *,
        process_factory: ProcessFactory | None = None,
        transport: HttpTransport | None = None,
        monotonic: Clock = time.monotonic,
        sleep: Sleeper = time.sleep,
    ) -> None:
        """Create a server manager with injectable process, HTTP, and clock seams."""
        self._config = config
        self._process_factory = process_factory or subprocess.Popen
        self._transport = transport or UrllibTransport()
        self._monotonic = monotonic
        self._sleep = sleep
        self._process: _Process | None = None
        self._stderr_lines: deque[str] = deque(maxlen=self._STDERR_BUFFER_LINES)
        self._stderr_stream: IO[str] | None = None
        self._stderr_thread: Thread | None = None

    @property
    def base_url(self) -> str:
        """Return the server's HTTP base URL."""
        return f"http://{self._config.host}:{self._config.port}"

    def __enter__(self) -> LlamaServer:  # noqa: PYI034
        """Start the server when entering a context manager."""
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        """Clean up the child process when leaving the context."""
        self.close()

    def start(self) -> None:
        """Start llama-server and wait until its health endpoint returns 200."""
        if self._process is not None:
            if self._process.poll() is None:
                return
            self.close()

        command = [
            self._config.binary,
            "--model",
            str(self._config.model_path),
        ]
        if self._config.mmproj_path is not None:
            command.extend(["--mmproj", str(self._config.mmproj_path)])
        command.extend(
            [
                "--host",
                self._config.host,
                "--port",
                str(self._config.port),
            ]
        )
        try:
            self._stderr_lines.clear()
            self._process = self._process_factory(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            self._start_stderr_drain(self._process)
            self._wait_until_ready()
        except OSError as exc:
            raise RuntimeError(
                f"could not start {self._config.binary}; install llama.cpp and verify PATH: {exc}"
            ) from exc
        except RuntimeError:
            self.close()
            raise

    def _wait_until_ready(self) -> None:
        deadline = self._monotonic() + self._config.startup_timeout
        last_error: str | None = None
        while self._monotonic() < deadline:
            process = self._process
            if process is None:
                raise RuntimeError("llama-server process was not started")
            returncode = process.poll()
            if returncode is not None:
                detail = self._stderr_detail()
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"llama-server exited before becoming ready (code {returncode}){suffix}"
                )
            try:
                status, _ = self._transport.request(
                    "GET",
                    f"{self.base_url}/health",
                    None,
                    {},
                    timeout=self._HEALTH_REQUEST_TIMEOUT_SECONDS,
                )
            except RuntimeError as exc:
                last_error = str(exc)
            else:
                if status == _HEALTHY_STATUS:
                    return

            remaining = deadline - self._monotonic()
            if remaining > 0:
                self._sleep(min(self._POLL_INTERVAL_SECONDS, remaining))

        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(
            f"llama-server did not become ready at {self.base_url} "
            f"within {self._config.startup_timeout} seconds{detail}"
        )

    def close(self) -> None:
        """Terminate and reap the child process, escalating to kill if needed."""
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=self._CLOSE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=self._CLOSE_TIMEOUT_SECONDS)
        finally:
            self._finish_stderr_drain()

    def _start_stderr_drain(self, process: _Process) -> None:
        stream = process.stderr
        if stream is None:
            return
        self._stderr_stream = stream
        self._stderr_thread = Thread(
            target=self._drain_stderr,
            args=(stream,),
            name="speech-localizer-llama-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

    def _drain_stderr(self, stream: IO[str]) -> None:
        for line in iter(stream.readline, ""):
            self._stderr_lines.append(line.rstrip("\r\n"))

    def _finish_stderr_drain(self) -> None:
        thread = self._stderr_thread
        stream = self._stderr_stream
        if thread is not None:
            thread.join(timeout=self._STDERR_DRAIN_TIMEOUT_SECONDS)
            if thread.is_alive() and stream is not None:
                stream.close()
                thread.join(timeout=self._STDERR_DRAIN_TIMEOUT_SECONDS)
        if stream is not None and not stream.closed:
            stream.close()
        self._stderr_thread = None
        self._stderr_stream = None

    def _stderr_detail(self) -> str:
        thread = self._stderr_thread
        if thread is not None:
            thread.join(timeout=self._STDERR_DRAIN_TIMEOUT_SECONDS)
        return "\n".join(self._stderr_lines).strip()


__all__ = [
    "HttpTransport",
    "LlamaServer",
    "LlamaServerConfig",
    "UrllibTransport",
    "encode_multipart",
]
