"""Command-line entry point for Speech Localizer."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level command-line parser."""
    return argparse.ArgumentParser(
        prog="sl",
        description="RunPod-backed speech transcription and translation pipeline",
    )


def main(
    argv: Sequence[str] | None = None,
    repo_dir: Path | None = None,
    client: object | None = None,
) -> int:
    """Parse the current command-line surface and return its exit code."""
    del repo_dir, client
    build_parser().parse_args(argv)
    return 0
