# Speech Localizer

A small, reusable pipeline for transcribing audio on RunPod, translating it to Spanish, and handing the resulting text to a local Kokoro/Abogen workflow.

The public repository and image contain code only. Source media, generated files, model weights, pod state, and credentials stay outside Git.

## Development

```bash
uv sync --dev
uv run pytest -q
uv run ruff check .
uv run mypy src
```

## Prerequisites

- `uv`, Docker, `ffmpeg`, SSH/SCP, `direnv`, and an authenticated `runpodctl`.
- A RunPod GPU ID in `SL_RUNPOD_GPU_ID`.
- Hugging Face access for the selected Granite Speech and TranslateGemma models.
- Accept the Gemma/TranslateGemma terms on Hugging Face and provide `HF_TOKEN` through your existing `.envrc`; it is forwarded only to the ephemeral pod and is never committed.

Ensure your environment is approved before using the wrapper:

```bash
direnv allow
```

## One-job workflow

The public image is published to GHCR by GitHub Actions. The local wrapper reads the already-loaded environment, waits for image/SSH readiness, downloads one episode, submits it, runs ASR and translation, pulls the results, prepares `source.txt`, and stops the pod:

```bash
direnv exec . ./scripts/submit-podcast "https://historyofrome.libsyn.com/rss"
```

Use `--keep-pod` when debugging. The generated Spanish input is `jobs/JOB_ID/local/source.txt`; open it with the existing Kokoro/Abogen workflow. The wrapper never rebuilds the image. For manual recovery, the underlying commands remain `sl pod status`, `sl pod ssh`, `sl job submit`, `sl job run`, and `sl job pull`.

## Local image smoke test

```bash
docker build -t speech-localizer:local .
docker run --rm --entrypoint python speech-localizer:local -m speech_localizer.worker --help
```
