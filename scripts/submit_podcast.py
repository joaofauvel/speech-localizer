"""Submit one RSS episode through the local Speech Localizer workflow."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_READY_TIMEOUT = 30 * 60
DEFAULT_POLL_INTERVAL = 5


def job_id_from_output(output: str) -> str:
    """Extract the final non-empty line emitted by `sl feed download`."""
    for line in reversed(output.splitlines()):
        value = line.strip()
        if value:
            return value
    raise RuntimeError("feed download did not return a job ID")


def _executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"required executable not found: {name}")
    return path


def _run_sl(arguments: list[str], env: dict[str, str], *, capture: bool = False) -> str:
    command = [_executable("uv"), "run", "sl", *arguments]
    result = subprocess.run(  # noqa: S603
        command,
        check=False,
        capture_output=capture,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(arguments)}"
            + (f"\n{detail}" if detail else "")
        )
    return result.stdout if capture else ""


def _parse_ssh_details(payload: object) -> tuple[str, int, str, str]:
    if not isinstance(payload, dict):
        raise TypeError("RunPod SSH response is not an object")
    host = payload.get("ip") or payload.get("host") or payload.get("publicIp")
    raw_port = payload.get("port") or payload.get("sshPort")
    raw_key = payload.get("ssh_key")
    key_path = raw_key.get("path") if isinstance(raw_key, dict) else None
    user = payload.get("user") or "root"
    if not isinstance(host, str) or not host:
        raise ValueError("RunPod SSH response has no host")
    if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
        raise TypeError("RunPod SSH response has no port")
    if not isinstance(key_path, str) or not key_path:
        raise ValueError("RunPod SSH response has no key")
    if not isinstance(user, str) or not user:
        raise ValueError("RunPod SSH response has no user")
    return host, int(raw_port), user, key_path


def _ssh_details(pod_id: str) -> tuple[str, int, str, str] | None:
    try:
        result = subprocess.run(  # noqa: S603
            [
                _executable("runpodctl"),
                "ssh",
                "info",
                pod_id,
                "--output",
                "json",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return _parse_ssh_details(json.loads(result.stdout))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def wait_for_ssh(pod_id: str, timeout: int, poll_interval: int) -> None:
    """Wait until RunPod's image is pulled and the SSH command succeeds."""
    deadline = time.monotonic() + timeout
    sys.stderr.write("Waiting for the RunPod image and SSH...\n")
    sys.stderr.flush()
    while time.monotonic() < deadline:
        details = _ssh_details(pod_id)
        if details is not None:
            host, port, user, key_path = details
            result = subprocess.run(  # noqa: S603
                [
                    _executable("ssh"),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "-i",
                    key_path,
                    "-p",
                    str(port),
                    f"{user}@{host}",
                    "true",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                sys.stderr.write("RunPod SSH is ready.\n")
                return
        sys.stderr.write(".")
        sys.stderr.flush()
        time.sleep(poll_interval)
    sys.stderr.write("\n")
    raise TimeoutError(f"RunPod SSH was not ready after {timeout} seconds")


def _environment(repo_dir: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment.setdefault("SL_REPO_DIR", str(repo_dir))
    return environment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, translate, and prepare one podcast episode.",
    )
    parser.add_argument("rss_url", help="RSS or Atom feed URL")
    parser.add_argument(
        "--backend",
        choices=("local", "runpod"),
        default="local",
        help="inference backend (default: local)",
    )
    parser.add_argument(
        "--keep-pod",
        action="store_true",
        help="leave the RunPod pod running for inspection",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_READY_TIMEOUT,
        help=f"SSH readiness timeout in seconds (default: {DEFAULT_READY_TIMEOUT})",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL,
        help=f"seconds between readiness checks (default: {DEFAULT_POLL_INTERVAL})",
    )
    return parser


def _download_job(rss_url: str, environment: dict[str, str]) -> str:
    output = _run_sl(
        ["feed", "download", rss_url, "--limit", "1"],
        environment,
        capture=True,
    )
    sys.stdout.write(output)
    job_id = job_id_from_output(output)
    sys.stdout.write(f"Job: {job_id}\n")
    return job_id


def _run_local_backend(
    args: argparse.Namespace,
    environment: dict[str, str],
    repo_dir: Path,
) -> None:
    if args.keep_pod:
        raise ValueError("--keep-pod is only valid with --backend runpod")
    for name in ("SL_GRANITE_GGUF", "SL_OLLAMA_TRANSLATION_MODEL"):
        if not environment.get(name):
            raise ValueError(f"{name} is required; run this wrapper with `direnv exec .`")
    job_id = _download_job(args.rss_url, environment)
    _run_sl(["local", "run", job_id, "--stage", "all"], environment)
    _run_sl(["local", "synth", job_id], environment)
    sys.stdout.write(
        f"Ready for Kokoro/Abogen: {repo_dir / 'jobs' / job_id / 'local/source.txt'}\n"
    )


def _run_runpod_backend(
    args: argparse.Namespace,
    environment: dict[str, str],
    repo_dir: Path,
) -> None:
    for name in ("SL_RUNPOD_IMAGE", "SL_RUNPOD_GPU_ID", "HF_TOKEN"):
        if not environment.get(name):
            raise ValueError(f"{name} is required; run this wrapper with `direnv exec .`")

    pod_started = False
    try:
        _run_sl(["pod", "start"], environment)
        pod_started = True
        pod_id_path = repo_dir / ".state" / "pod-id"
        pod_id = pod_id_path.read_text(encoding="utf-8").strip()
        wait_for_ssh(pod_id, args.timeout, args.poll_interval)
        job_id = _download_job(args.rss_url, environment)
        _run_sl(["job", "submit", job_id], environment)
        _run_sl(["job", "run", job_id, "--stage", "all"], environment)
        _run_sl(["job", "pull", job_id], environment)
        _run_sl(["local", "synth", job_id], environment)
        sys.stdout.write(
            f"Ready for Kokoro/Abogen: {repo_dir / 'jobs' / job_id / 'local/source.txt'}\n"
        )
    finally:
        if pod_started and not args.keep_pod:
            try:
                _run_sl(["pod", "stop"], environment)
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                sys.stderr.write(f"submit-podcast: could not stop pod: {exc}\n")


def main(argv: list[str] | None = None) -> int:
    """Run the complete one-episode workflow."""
    args = _parser().parse_args(argv)
    repo_dir = Path.cwd().resolve()
    environment = _environment(repo_dir)
    try:
        if args.backend == "local":
            _run_local_backend(args, environment, repo_dir)
        else:
            _run_runpod_backend(args, environment, repo_dir)
    except (FileNotFoundError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        sys.stderr.write(f"submit-podcast: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
