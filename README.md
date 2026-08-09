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

- `uv`, `ffmpeg`, `direnv`, and a working local GPU driver (or enough CPU/RAM
  for quantized CPU offloading).
- `llama-server` from llama.cpp for the Granite GGUF ASR stage.
- Ollama for the quantized TranslateGemma translation stage.
- Kokoro/Abogen installed separately for private listening.

Keep llama.cpp, Ollama's model storage, and all model files outside this
checkout. Application code does not parse `.envrc`; load it with `direnv exec .`.

## Local model setup

Install llama.cpp outside the repository and build `llama-server` with the
hardware support appropriate for the machine. For example, from a directory
outside this checkout:

```bash
mkdir -p "$HOME/src"
git clone https://github.com/ggerganov/llama.cpp.git "$HOME/src/llama.cpp"
cmake -S "$HOME/src/llama.cpp" -B "$HOME/src/llama.cpp/build" -DGGML_CUDA=ON
cmake --build "$HOME/src/llama.cpp/build" --config Release -j
export PATH="$HOME/src/llama.cpp/build/bin:$PATH"
llama-server --help
```

Use the llama.cpp build instructions for a non-CUDA machine when necessary.
Obtain a Granite Speech 4.1 base-model GGUF through the approved model
workflow, store it outside the repository, and set `SL_GRANITE_GGUF` to that
file. Do not put the GGUF, caches, or generated audio in `jobs/` or Git.

Install Ollama using its official installer, then start the local server:

```bash
ollama serve
```

In another shell, install the selected quantized TranslateGemma model using the
model's documented Ollama import or pull procedure. The exact name is the one
shown by `ollama list`; use that name for `SL_OLLAMA_TRANSLATION_MODEL`.
Check placement and residency with:

```bash
ollama list
ollama ps
```

`ollama ps` reports whether the model is on GPU or CPU/RAM. The stages are
sequential: the temporary llama-server process is stopped after ASR before
Ollama translation begins, so both models do not need to remain resident.

Create a private `.envrc` outside Git (for example, by copying
`.env.example`) and set the local model variables:

```bash
direnv allow
direnv exec . ollama list
direnv exec . ./scripts/submit-podcast "PODCAST_RSS_URL"
```

The local pipeline keeps one explicit `SL_CHUNK_SECONDS=60` audio boundary.
It does not add VAD, overlap, or adaptive chunking.

## One-job workflow

The reproducible wrapper defaults to local inference. It downloads one episode,
runs local ASR and translation as separate resumable stages, prepares
`jobs/JOB_ID/local/source.txt`, and leaves the text ready for Kokoro/Abogen:

```bash
direnv exec . ./scripts/submit-podcast "PODCAST_RSS_URL"
```

For manual retries or stage isolation:

```bash
uv run sl feed download "PODCAST_RSS_URL" --limit 1
uv run sl local run JOB_ID --stage asr
uv run sl local run JOB_ID --stage translation
uv run sl local synth JOB_ID
```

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
`HF_TOKEN` in the externally loaded `.envrc`, then select the backend explicitly:

```bash
direnv exec . ./scripts/submit-podcast --backend runpod "PODCAST_RSS_URL"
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
