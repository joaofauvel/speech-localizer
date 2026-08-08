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

- `uv`, Docker, `ffmpeg`, SSH/SCP, and an authenticated `runpodctl`.
- A RunPod GPU ID in `SL_RUNPOD_GPU_ID`.
- Hugging Face access for the selected Granite Speech and TranslateGemma models.
- Accept the Gemma/TranslateGemma terms on Hugging Face and export `HF_TOKEN` before `sl pod start`; the token is forwarded only to the ephemeral pod and is never committed.

Copy `.env.example` and set the RunPod image/GPU values:

```bash
cp .env.example .env
set -a; . ./.env; set +a
export HF_TOKEN='hf_your_token_here'
```

## One-job workflow

The image is published to public GHCR by GitHub Actions after pushing to `main`. It keeps a sleep process alive for SSH; `sl job run` launches the worker remotely. Once `SL_RUNPOD_IMAGE` points at that image:

```bash
uv run sl pod start
uv run sl feed download "PODCAST_RSS_URL" --limit 1
uv run sl job submit JOB_ID
uv run sl job run JOB_ID --stage all
uv run sl job pull JOB_ID
uv run sl local synth JOB_ID
uv run sl pod stop
```

Open the printed `jobs/JOB_ID/local/source.txt` with the existing Kokoro/Abogen workflow. Use `sl pod status` and `sl pod ssh` for inspection. Stopping does not delete the pod or local artifacts; deletion remains an explicit RunPod operation.

## Local image smoke test

```bash
docker build -t speech-localizer:local .
docker run --rm --entrypoint python speech-localizer:local -m speech_localizer.worker --help
```
