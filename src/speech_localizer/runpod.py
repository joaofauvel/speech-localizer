"""RunPod lifecycle and SSH/SCP integration."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path
    from subprocess import CompletedProcess

    from speech_localizer.config import Config


class CommandRunner(Protocol):
    """Subprocess interface used by the RunPod client."""

    def run(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
    ) -> CompletedProcess[str]:
        """Execute one command and return its completed process."""
        ...


class _SubprocessRunner:
    def run(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            args,
            check=False,
            capture_output=capture_output,
            text=True,
        )


@dataclass(frozen=True, slots=True)
class SSHInfo:
    """Connection details returned by `runpodctl ssh info`."""

    host: str
    port: int
    user: str
    key_path: str | None = None


def _json_object(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise TypeError("RunPod command did not return a JSON object")
    return cast("dict[str, Any]", value)


def _string_field(payload: Mapping[str, Any], names: Sequence[str]) -> str:
    for name in names:
        value = payload.get(name)
        if isinstance(value, str) and value:
            return value
    raise ValueError(f"RunPod response is missing fields: {', '.join(names)}")


class RunPodClient:
    """Small wrapper around runpodctl and standard SSH/SCP."""

    def __init__(self, config: Config, runner: CommandRunner | None = None) -> None:
        """Create a client with configuration and an optional command runner."""
        self._config = config
        self._runner = runner or _SubprocessRunner()

    def _run(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        result = self._runner.run(args)
        if result.returncode != 0:
            detail = result.stderr or result.stdout
            raise RuntimeError(f"command failed ({result.returncode}): {detail}")
        return result

    def _run_json(self, args: Sequence[str]) -> dict[str, Any]:
        return _json_object(self._run(args))

    def create(self) -> str:
        """Create a GPU pod from the configured public image."""
        args = [
            "runpodctl",
            "pod",
            "create",
            "--name",
            self._config.runpod_pod_name,
            "--image",
            self._config.runpod_image,
            "--gpu-id",
            self._config.runpod_gpu_id,
            "--gpu-count",
            "1",
            "--container-disk-in-gb",
            str(self._config.runpod_container_disk_gb),
            "--ssh",
            "--ports",
            "22/tcp",
        ]
        if self._config.huggingface_token:
            args.extend(
                [
                    "--env",
                    json.dumps({"HF_TOKEN": self._config.huggingface_token}),
                ]
            )
        args.extend(["--output", "json"])
        payload = self._run_json(args)
        return _string_field(payload, ("id", "podId", "pod_id"))

    def start(self, pod_id: str) -> None:
        """Start a stopped pod."""
        self._run(["runpodctl", "pod", "start", pod_id])

    def stop(self, pod_id: str) -> None:
        """Stop a running pod without deleting it."""
        self._run(["runpodctl", "pod", "stop", pod_id])

    def get(self, pod_id: str) -> dict[str, Any]:
        """Return JSON details for a pod."""
        return self._run_json(["runpodctl", "pod", "get", pod_id, "--output", "json"])

    def ssh_info(self, pod_id: str) -> SSHInfo:
        """Return SSH connection details for a pod."""
        payload = self._run_json(["runpodctl", "ssh", "info", pod_id, "--output", "json"])
        host = _string_field(payload, ("host", "ip", "publicIp"))
        raw_port = payload.get("port", payload.get("sshPort", payload.get("ssh_port")))
        if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
            raise TypeError("RunPod SSH response has an invalid port")
        try:
            port = int(raw_port)
        except (TypeError, ValueError) as exc:
            raise ValueError("RunPod SSH response has an invalid port") from exc
        user = payload.get("user", self._config.ssh_user)
        if not isinstance(user, str) or not user:
            user = self._config.ssh_user
        raw_key = payload.get("ssh_key")
        key_path = raw_key.get("path") if isinstance(raw_key, dict) else None
        if key_path is not None and not isinstance(key_path, str):
            raise TypeError("RunPod SSH response has an invalid key path")
        return SSHInfo(host=host, port=port, user=user, key_path=key_path)

    @staticmethod
    def _target(info: SSHInfo) -> str:
        return f"{info.user}@{info.host}"

    @staticmethod
    def _ssh_options(info: SSHInfo, port_flag: str) -> list[str]:
        options = ["-o", "BatchMode=yes"]
        if info.key_path:
            options.extend(["-i", info.key_path])
        options.extend([port_flag, str(info.port)])
        return options

    def run_remote(self, pod_id: str, command: Sequence[str]) -> None:
        """Run a command through the pod's SSH endpoint."""
        info = self.ssh_info(pod_id)
        self._run(
            [
                "ssh",
                *self._ssh_options(info, "-p"),
                self._target(info),
                *command,
            ]
        )

    def upload(self, pod_id: str, local_path: Path, remote_path: str) -> None:
        """Upload a file or directory to a pod with SCP."""
        remote_parent = (
            remote_path
            if local_path.is_dir()
            else remote_path.rsplit("/", maxsplit=1)[0] or "/"
        )
        self.run_remote(pod_id, ["mkdir", "-p", remote_parent])
        info = self.ssh_info(pod_id)
        args = ["scp", *self._ssh_options(info, "-P")]
        source = str(local_path)
        target = f"{self._target(info)}:{remote_path}"
        if local_path.is_dir():
            args.append("-r")
            source = f"{source}/."
            target = f"{target}/"
        args.extend([source, target])
        self._run(args)

    def download(self, pod_id: str, remote_path: str, local_path: Path) -> None:
        """Download a file or directory from a pod with SCP."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        info = self.ssh_info(pod_id)
        self._run(
            [
                "scp",
                *self._ssh_options(info, "-P"),
                "-r",
                f"{self._target(info)}:{remote_path}",
                str(local_path),
            ]
        )


def pod_state_path(state_dir: Path) -> Path:
    """Return the ignored active-pod state path."""
    return state_dir / "pod-id"


def read_pod_id(state_dir: Path) -> str | None:
    """Read the active pod ID, if one is stored."""
    path = pod_state_path(state_dir)
    if not path.is_file():
        return None
    value = path.read_text(encoding="utf-8").strip()
    return value or None


def write_pod_id(state_dir: Path, pod_id: str) -> None:
    """Atomically store an active pod ID."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = pod_state_path(state_dir)
    temporary_path = state_dir / "pod-id.tmp"
    temporary_path.write_text(f"{pod_id}\n", encoding="utf-8")
    temporary_path.replace(path)


def clear_pod_id(state_dir: Path) -> None:
    """Remove the active pod ID without touching job data."""
    pod_state_path(state_dir).unlink(missing_ok=True)
