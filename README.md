# Speech Localizer

A small, reusable pipeline for transcribing audio on RunPod, translating it to Spanish, and handing the resulting text to a local Kokoro/Abogen workflow.

The repository is intentionally public-safe. Source media, generated files, model weights, pod state, and credentials stay outside Git.

## Development

```bash
uv sync --dev
uv run pytest -q
uv run ruff check .
uv run mypy src
```

Runtime commands and the one-episode pilot workflow will be documented as the implementation lands.
