"""Command-line entry point for Speech Localizer."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from speech_localizer.config import Config, load_config
from speech_localizer.feed import download_episode, parse_feed
from speech_localizer.jobs import create_job
from speech_localizer.local_worker import run_local_job
from speech_localizer.manifest import read_manifest
from speech_localizer.runpod import (
    RunPodClient,
    clear_pod_id,
    read_pod_id,
    write_pod_id,
)

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the complete local command-line parser."""
    parser = argparse.ArgumentParser(
        prog="sl",
        description="RunPod-backed speech transcription and translation pipeline",
    )
    groups = parser.add_subparsers(dest="group", required=True)

    pod = groups.add_parser("pod", help="manage the RunPod worker")
    pod_commands = pod.add_subparsers(dest="pod_command", required=True)
    for command in ("start", "status", "stop", "ssh"):
        pod_commands.add_parser(command)

    feed = groups.add_parser("feed", help="download episodes from an RSS or Atom feed")
    feed_subcommands = feed.add_subparsers(dest="feed_command", required=True)
    feed_download = feed_subcommands.add_parser("download")
    feed_download.add_argument("rss_url")
    feed_download.add_argument("--limit", type=int, default=None)

    job = groups.add_parser("job", help="submit and retrieve jobs")
    job_subcommands = job.add_subparsers(dest="job_command", required=True)
    for command in ("submit", "pull"):
        subcommand = job_subcommands.add_parser(command)
        subcommand.add_argument("job_id")
    run = job_subcommands.add_parser("run")
    run.add_argument("job_id")
    run.add_argument("--stage", choices=("all", "asr", "translation"), default="all")

    local = groups.add_parser("local", help="run local inference and prepare synthesis input")
    local_subcommands = local.add_subparsers(dest="local_command", required=True)
    local_run = local_subcommands.add_parser("run")
    local_run.add_argument("job_id")
    local_run.add_argument("--stage", choices=("all", "asr", "translation"), default="all")
    synth = local_subcommands.add_parser("synth")
    synth.add_argument("job_id")
    return parser


def _config(
    repo_dir: Path | None,
    *,
    require_runpod: bool = True,
    require_local: bool = False,
) -> Config:
    config = load_config(require_runpod=require_runpod, require_local=require_local)
    if repo_dir is None:
        return config
    return replace(
        config,
        repo_dir=repo_dir,
        jobs_dir=repo_dir / "jobs",
        state_dir=repo_dir / ".state",
    )


def _client(config: Config, injected: object | None) -> RunPodClient:
    return RunPodClient(config) if injected is None else cast("RunPodClient", injected)


def _require_pod(config: Config) -> str:
    pod_id = read_pod_id(config.state_dir)
    if pod_id is None:
        raise RuntimeError("no active pod; run `sl pod start` first")
    return pod_id


def _pod_status_name(value: dict[str, Any]) -> str:
    status = value.get("desiredStatus", value.get("status", ""))
    return str(status).upper()


def _pod_start(config: Config, client: RunPodClient) -> int:
    pod_id = read_pod_id(config.state_dir)
    if pod_id is not None:
        try:
            status = _pod_status_name(client.get(pod_id))
        except RuntimeError:
            clear_pod_id(config.state_dir)
        else:
            if status == "RUNNING":
                sys.stdout.write(f"Pod {pod_id} is already running.\n")
                return 0
            client.start(pod_id)
            sys.stdout.write(f"Started pod {pod_id}.\n")
            return 0

    pod_id = client.create()
    write_pod_id(config.state_dir, pod_id)
    sys.stdout.write(f"Created pod {pod_id}.\n")
    return 0


def _pod_status(config: Config, client: RunPodClient) -> int:
    pod_id = read_pod_id(config.state_dir)
    if pod_id is None:
        sys.stdout.write("No active pod.\n")
        return 0
    status = _pod_status_name(client.get(pod_id))
    sys.stdout.write(f"{pod_id}: {status}\n")
    return 0


def _pod_stop(config: Config, client: RunPodClient) -> int:
    pod_id = _require_pod(config)
    client.stop(pod_id)
    sys.stdout.write(f"Stopped pod {pod_id}.\n")
    return 0


def _pod_ssh(config: Config, client: RunPodClient) -> int:
    pod_id = _require_pod(config)
    info = client.ssh_info(pod_id)
    ssh = shutil.which("ssh")
    if ssh is None:
        raise FileNotFoundError("ssh")
    result = subprocess.run(  # noqa: S603
        [
            ssh,
            "-p",
            str(info.port),
            f"{info.user}@{info.host}",
        ],
        check=False,
    )
    return result.returncode


def _feed_download(args: Namespace, config: Config) -> int:
    with urllib.request.urlopen(args.rss_url) as response:  # noqa: S310
        episodes = parse_feed(response.read())
    episodes = sorted(episodes, key=lambda episode: episode.published, reverse=True)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        episodes = episodes[: args.limit]

    downloads = config.jobs_dir / "_downloads"
    model_ids = {
        "asr": config.asr_model_id,
        "translation": config.translation_model_id,
    }
    for episode in episodes:
        source = download_episode(episode, downloads)
        job_dir = create_job(config.jobs_dir, source, model_ids)
        sys.stdout.write(f"{job_dir.name}\n")
    return 0


def _job_dir(config: Config, job_id: str) -> Path:
    job_dir = config.jobs_dir / job_id
    if not job_dir.is_dir():
        raise FileNotFoundError(job_dir)
    return job_dir


def _contains_file(directory: Path) -> bool:
    return any(path.is_file() for path in directory.rglob("*"))


def _job_submit(args: Namespace, config: Config, client: RunPodClient) -> int:
    pod_id = _require_pod(config)
    job_dir = _job_dir(config, args.job_id)
    remote_dir = f"{config.remote_jobs_dir}/{args.job_id}"
    client.upload(pod_id, job_dir / "source", f"{remote_dir}/source")
    for name in ("asr", "translation"):
        artifact_dir = job_dir / name
        if _contains_file(artifact_dir):
            client.upload(pod_id, artifact_dir, f"{remote_dir}/{name}")
    client.upload(pod_id, job_dir / "manifest.json", f"{remote_dir}/manifest.json")
    sys.stdout.write(f"Uploaded job {args.job_id}.\n")
    return 0


def _job_run(args: Namespace, config: Config, client: RunPodClient) -> int:
    pod_id = _require_pod(config)
    worker_command = [
        "/app/.venv/bin/python",
        "-m",
        "speech_localizer.worker",
        "--job-dir",
        f"{config.remote_jobs_dir}/{args.job_id}",
        "--stage",
        args.stage,
    ]
    worker_environment = [
        f"SL_RUNPOD_IMAGE={config.runpod_image}",
        f"SL_RUNPOD_GPU_ID={config.runpod_gpu_id}",
        f"SL_CHUNK_SECONDS={config.chunk_seconds}",
        f"SL_ASR_MODEL_ID={config.asr_model_id}",
        f"SL_TRANSLATION_MODEL_ID={config.translation_model_id}",
        "PYTHONPATH=/usr/local/lib/python3.12/dist-packages",
    ]
    command = [
        "sh",
        "-c",
        shlex.quote(shlex.join(["env", *worker_environment, *worker_command])),
    ]
    client.run_remote(pod_id, command)
    return 0


def _job_pull(args: Namespace, config: Config, client: RunPodClient) -> int:
    pod_id = _require_pod(config)
    job_dir = _job_dir(config, args.job_id)
    remote_dir = f"{config.remote_jobs_dir}/{args.job_id}"
    for name in ("asr", "translation"):
        client.download(pod_id, f"{remote_dir}/{name}/.", job_dir / name)
    client.download(pod_id, f"{remote_dir}/manifest.json", job_dir / "manifest.json")
    return 0


def _local_run(args: Namespace, config: Config) -> int:
    job_dir = _job_dir(config, args.job_id)
    run_local_job(job_dir, config, stage=args.stage)
    return 0


def _local_synth(args: Namespace, root: Path) -> int:
    job_dir = root / "jobs" / args.job_id
    manifest = read_manifest(job_dir)
    stages = manifest.get("stages")
    if not isinstance(stages, dict) or not isinstance(stages.get("translation"), dict):
        raise TypeError("job manifest has no translation stage")
    if stages["translation"].get("status") != "complete":
        raise RuntimeError("translation is not complete")
    source = job_dir / "translation" / "text.es.txt"
    if not source.is_file():
        raise FileNotFoundError(source)
    destination = job_dir / "local" / "source.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    sys.stdout.write(f"Ready for Kokoro/Abogen: {destination}\n")
    return 0


def _dispatch_pod(args: Namespace, config: Config, client: RunPodClient) -> int:
    if args.pod_command == "start":
        return _pod_start(config, client)
    if args.pod_command == "status":
        return _pod_status(config, client)
    if args.pod_command == "stop":
        return _pod_stop(config, client)
    return _pod_ssh(config, client)


def _dispatch_job(args: Namespace, config: Config, client: RunPodClient) -> int:
    if args.job_command == "submit":
        return _job_submit(args, config, client)
    if args.job_command == "run":
        return _job_run(args, config, client)
    return _job_pull(args, config, client)


def _dispatch(args: Namespace, root: Path, config: Config | None, client: object | None) -> int:
    if args.group == "local":
        if args.local_command == "synth":
            return _local_synth(args, root)
        if config is None:
            raise RuntimeError("configuration is required for local inference")
        return _local_run(args, config)
    if config is None:
        raise RuntimeError("configuration is required for this command")
    if args.group == "feed":
        return _feed_download(args, config)
    pod_client = _client(config, client)
    if args.group == "pod":
        return _dispatch_pod(args, config, pod_client)
    return _dispatch_job(args, config, pod_client)


def main(
    argv: Sequence[str] | None = None,
    repo_dir: Path | None = None,
    client: object | None = None,
) -> int:
    """Parse and run a local Speech Localizer command."""
    args = build_parser().parse_args(argv)
    root = (repo_dir or Path.cwd()).resolve()
    try:
        if args.group == "local" and args.local_command == "synth":
            config = None
        elif args.group == "local":
            config = _config(repo_dir, require_runpod=False, require_local=True)
        elif args.group == "feed":
            config = _config(repo_dir, require_runpod=False)
        else:
            config = _config(repo_dir)
        return _dispatch(args, root, config, client)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
