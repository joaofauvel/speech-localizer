# Speech Localizer

A reproducible, filesystem-based podcast pipeline that downloads an RSS episode,
transcribes it in Spanish-ready stages, translates the transcript to Spanish, and
hands the result to a local Kokoro/Abogen workflow.

The local backend is the default. RunPod is an explicit fallback for machines
that cannot run the local models. The repository contains code and configuration
examples only: source media, transcripts, translations, model weights, Ollama
storage, pod state, and credentials stay outside Git.

## Development

```bash
uv sync --dev
uv run pytest -q
uv run coverage run --source=src -m pytest
uv run coverage report
uv run ruff check .
uv run mypy src
```

## Prerequisites

- Docker Engine with Docker Compose v2 and NVIDIA Container Toolkit.
- `aria2c` for downloading the external Granite model files.
- `uv` for development checks; `direnv` is optional and is not required by the
  Compose runtime.
- Kokoro/Abogen installed separately for private listening.

Keep llama.cpp build output, Ollama's model volume, Granite model files, and
all generated jobs outside Git. Compose reads the canonical `.env` file; the
application never needs to parse `.envrc`.

### Verify NVIDIA container support

The host NVIDIA driver and Docker's NVIDIA integration are separate
requirements. Install the **NVIDIA Container Toolkit** using your distribution's
package manager, then configure Docker and generate its CDI device definition.

For Arch Linux, including CachyOS, use the official repository package:

```bash
sudo pacman -Syu --needed nvidia-container-toolkit
```

Then run the common configuration steps:

```bash
nvidia-smi
sudo nvidia-ctk runtime configure --runtime=docker
sudo install -d -m 0755 /etc/cdi
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
sudo systemctl restart docker
nvidia-ctk cdi list
```

Verify GPU passthrough before building the project image:

```bash
docker run --rm --gpus all \
  nvidia/cuda:13.3.1-base-ubuntu24.04 \
  nvidia-smi
```

If Docker reports `failed to discover GPU vendor from CDI: no known GPU vendor
found`, the toolkit is missing or Docker has not been configured/restarted, or
`/etc/cdi/nvidia.yaml` is absent. See the distro-specific installation guide:
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.

## Local Compose setup

Compose orchestrates the complete pipeline through Spanish text: an Ollama
service, an Ollama model-init service, and a one-shot pipeline container. The
pipeline image builds CUDA-enabled `llama-server` from llama.cpp tag `b10331`,
starts it as a child only during ASR, stops it, and then calls Ollama for
translation. Kokoro/Abogen remains a separate local handoff.

### 1. Download the tested Granite files outside Git

Install `aria2c` if necessary, then download the public Apache-2.0 Granite
Speech GGUF and its separate multimodal projector:

```bash
MODEL_DIR="$HOME/.local/share/speech-localizer/models"
mkdir -p "$MODEL_DIR"
aria2c --continue=true --max-connection-per-server=8 --split=8 \
  --file-allocation=none \
  --dir="$MODEL_DIR" \
  --out=granite-speech-4.1-2b-Q4_K_M.gguf \
  https://huggingface.co/ibm-granite/granite-speech-4.1-2b-GGUF/resolve/main/granite-speech-4.1-2b-Q4_K_M.gguf
aria2c --continue=true --max-connection-per-server=8 --split=8 \
  --file-allocation=none \
  --dir="$MODEL_DIR" \
  --out=mmproj-model-f16.gguf \
  https://huggingface.co/ibm-granite/granite-speech-4.1-2b-GGUF/resolve/main/mmproj-model-f16.gguf

sha256sum \
  "$MODEL_DIR/granite-speech-4.1-2b-Q4_K_M.gguf" \
  "$MODEL_DIR/mmproj-model-f16.gguf"
```

Expected checksums for the tested files are:

```text
d18e3e79826c4f0fa6734eb05d2db3f06baccbcd5791a83653f946b3178b35d8  granite-speech-4.1-2b-Q4_K_M.gguf
0d3615076cbe1d35c3f60c43a60a4047b3e2eeee1b2c233580be60186faab5c5  mmproj-model-f16.gguf
```

### 2. Create the canonical `.env`

```bash
cp .env.example .env
```

Edit `MODEL_DIR` if the models are stored elsewhere. `.env` is ignored by Git
and supplies Compose with the host mount and pipeline settings. `direnv` is
optional for developer shells; it is not used by the containers.

If a host Ollama process already owns port `11434`, either stop it or set
`OLLAMA_PORT=11435` in `.env`; containers still use `ollama:11434` internally.

### 3. Validate and run the complete pipeline

Because `.env` is in the repository root, Compose loads it automatically:

```bash
docker compose config --quiet
docker compose up -d --build
```

This single command builds the local CUDA pipeline image, starts persistent
Ollama, pulls
`translategemma:4b-it-q4_K_M` into the persistent `ollama-data` volume, downloads
all episodes currently exposed by the RSS feed, performs ASR and Spanish
translation for each, and writes:

```text
jobs/JOB_ID/local/source.txt
```

The detached pipeline processes the entire current RSS feed in the
background. Monitor it with:

```bash
docker compose logs -f speech-localizer
docker compose ps -a
```

Use `--limit N` for a limited submission; this one-shot override is useful for
later batches:

```bash
docker compose run --rm --no-deps speech-localizer \
  --limit 1 https://historyofrome.libsyn.com/rss
```

Change `PODCAST_RSS_URL` in `.env` for another feed, or override it without
editing the file:

```bash
PODCAST_RSS_URL="https://historyofrome.libsyn.com/rss" \
  docker compose run --rm --no-deps speech-localizer
```

The wrapper processes every episode returned by the current RSS feed unless
`--limit N` is supplied; it does not discover episodes no longer present in the
feed. Stop the Ollama container
without deleting its model volume with:

```bash
docker compose --env-file .env down
```

The `SL_GRANITE_MMPROJ` file is required because the official Granite GGUF
stores its audio projector separately. The local pipeline keeps one explicit
`SL_CHUNK_SECONDS=60` audio boundary and does not add VAD, overlap, or adaptive
chunking.

## Batch workflow

The reproducible wrapper defaults to local inference. It downloads every
currently listed episode, runs local ASR and translation separately for each,
prepares `jobs/JOB_ID/local/source.txt`, and leaves each result ready for
Kokoro/Abogen. Use `--limit N` to process only the newest N episodes:

```bash
./scripts/submit-podcast --limit 1 "PODCAST_RSS_URL"
```

The Compose command above is preferred because it supplies the container
runtime and `.env` settings. A complete stage is reused only when its manifest
status and artifact are both present, so translation retries do not rerun ASR.

A complete stage is reused only when its manifest status and artifact are both
present. Translation retries therefore do not rerun ASR.

### Measured local pilot

On 2026-08-09, the local-default wrapper processed the latest item from
`https://historyofrome.libsyn.com/rss` (a 71.393-second Patreon advertisement).
The run used the Granite `granite-speech-4.1-2b-Q4_K_M.gguf` model together with
its required `mmproj-model-f16.gguf` projector through the CUDA-enabled
`llama-server`, followed by Ollama `translategemma:4b-it-q4_K_M`.

- End-to-end elapsed time: approximately 29.9 seconds; real-time factor: 0.419
  (about 2.39x faster than audio duration).
- ASR: 2 60-second-boundary chunks, complete; 1,123 transcript characters and
  202 words.
- Translation: 2 segments, complete; 1,211 Spanish characters and 181 words;
  `local/source.txt` was non-empty.
- Translation-only resume took approximately 17.5 seconds, reused the ASR
  transcript without changing it, and did not start `llama-server`.

## Explicit RunPod fallback

RunPod is opt-in and remains disposable. Put the required RunPod settings and
`HF_TOKEN` in `.env`, then select the backend explicitly:

```bash
./scripts/submit-podcast --backend runpod "PODCAST_RSS_URL"
```

The fallback uses the existing `pod start`, SSH readiness, job submit/run/pull,
synthesis, and pod stop sequence. Use `--keep-pod` only with this backend when
debugging. Never commit tokens, pod IDs, media, model caches, or transcripts.

## Local image smoke test

The published image is retained for the explicit RunPod worker fallback. This
implementation does not rebuild or publish a new image.

```bash
docker build -t speech-localizer:local .
docker run --rm --entrypoint python speech-localizer:local -m speech_localizer.worker --help
```
