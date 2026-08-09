# Speech Localizer: Local-Default Inference Design

**Date:** 2026-08-08
**Status:** Ready for review

## Goal

Make local inference the normal Speech Localizer workflow so podcast processing does not require cloud GPU compute. Keep the existing RunPod path as an explicit fallback, preserve filesystem-based resumability, and enforce at least 80% automated line coverage.

## Decisions

1. **Local is the default backend.** The one-episode wrapper runs locally unless the caller explicitly selects the RunPod fallback.
2. **Run ASR and translation as separate stages.** ASR processes every audio chunk, releases its runtime, and only then does translation load the generated text.
3. **Use one explicit audio chunking boundary.** Keep the existing 60-second chunks by default. Granite's internal feature windows are not a substitute for long-podcast segmentation, but no additional VAD, overlap, or adaptive chunking is needed initially.
4. **Use llama.cpp for Granite Speech.** Granite Speech 4.1 2B is loaded from a local GGUF model through a local `llama-server` audio-transcription endpoint.
5. **Use Ollama for TranslateGemma.** A locally installed quantized TranslateGemma 4B model is called through Ollama's local HTTP API. The model name is configuration, not a hard-coded assumption about a registry tag.
6. **Treat RAM offloading as a fallback.** Quantized models should fit mostly or entirely in the 8 GB GPU. If a runtime places layers in the 30 GB system RAM, the pipeline accepts the slower execution and records a benchmark before batch processing.
7. **Do not keep both model runtimes resident.** The ASR server is stopped after the ASR stage; translation runs afterward through Ollama and is released when the stage completes.
8. **Keep RunPod explicit and intact.** Existing RunPod lifecycle, upload, remote worker, and pull commands remain available through an explicit backend selection and are not part of the normal local path.

## Workflow

The default wrapper remains the single user-facing entry point:

```bash
direnv exec . ./scripts/submit-podcast "PODCAST_RSS_URL"
```

The local default performs:

1. Download one RSS episode into the ignored `jobs/` tree.
2. Run the local ASR stage over the source audio chunks.
3. Stop the local ASR runtime.
4. Run the local translation stage over `asr/transcript.json`.
5. Copy `translation/text.es.txt` to `local/source.txt` for Kokoro/Abogen.

The wrapper supports an explicit RunPod backend for recovery or hardware comparison:

```bash
direnv exec . ./scripts/submit-podcast --backend runpod "PODCAST_RSS_URL"
```

The lower-level local command exposes independent stages so a failed translation can be retried without repeating ASR:

```bash
uv run sl local run JOB_ID --stage asr
uv run sl local run JOB_ID --stage translation
```

`--stage all` is allowed as a convenience, but its implementation still creates separate ASR and translation runtime boundaries.

## Data flow and artifacts

The existing job layout remains authoritative:

```text
jobs/JOB_ID/
  source/*.mp3
  asr/chunks/*.wav          # generated during ASR
  asr/transcript.json       # ASR output
  translation/segments.es.json
  translation/text.es.txt
  local/source.txt
  manifest.json
```

The manifest records each stage independently. A stage is reusable only when its status is `complete` and its declared artifact exists. This prevents a copied or stale manifest from suppressing work on a fresh machine or pod.

Translation consumes only the ordered ASR segments and does not require audio chunks or the ASR runtime. A translation retry therefore loads only the translation model.

## Local ASR runtime

Add a local Granite adapter that sends each normalized WAV chunk to a local llama.cpp server using the OpenAI-compatible audio-transcription endpoint. The adapter must:

- send the existing punctuation/capitalization prompt;
- preserve the chunk index and existing segment timing;
- return only transcription text;
- fail with an actionable error when the server, model, or endpoint is unavailable;
- be injectable in tests without starting a process or downloading a model.

The local runner owns the llama-server process for the ASR stage. It starts the configured binary, waits for readiness, processes all chunks, and terminates the process in a `finally` path. The model path and binary are external configuration; weights are never stored in the repository.

Suggested local settings are:

- `SL_GRANITE_GGUF`: local Granite Speech GGUF path or runtime model reference;
- `SL_LLAMA_SERVER_BIN`: llama-server executable, defaulting to `llama-server`;
- `SL_LLAMA_HOST`: loopback host;
- `SL_LLAMA_PORT`: local ASR port;
- `SL_CHUNK_SECONDS`: default `60`.

The implementation should keep server-specific flags minimal. GPU-layer placement is allowed to use the runtime's normal automatic behavior; explicit limits can be added only when the hardware smoke test demonstrates a need.

## Local translation runtime

Add a local TranslateGemma adapter backed by Ollama's local HTTP API. The adapter must:

- use a configured quantized TranslateGemma 4B model name;
- send English-to-Spanish translation requests and request translation-only output;
- preserve one response per source segment;
- fail clearly when Ollama is not running or the configured model is missing;
- be injectable in tests with a fake HTTP transport.

The local runner does not download or commit Ollama model files. Setup documentation will instruct the user to install/pull the selected quantized model outside the repository. The model name remains configurable so the tested quantization can change without a code edit.

Ollama may split model execution between GPU and CPU. The pilot must record whether the model fits in VRAM and its translation real-time factor before batch processing.

## RunPod fallback

The existing Transformers-based remote worker remains available. The explicit RunPod path continues to use:

```text
pod start -> job submit -> job run -> job pull -> local synth -> pod stop
```

Submission synchronizes existing generated ASR and translation artifacts before the manifest so a completed local job can be resumed on a fresh pod. Remote worker stage checks also require declared artifacts to exist.

No image rebuild or image publication is part of this design approval. A future image rebuild is required only for changes intended to execute inside the published worker image.

## Configuration and security

- `.envrc` remains the external environment boundary and is invoked with `direnv exec .`.
- No credentials, pod IDs, media, transcripts, translations, model weights, Ollama data, or caches are tracked.
- Hugging Face credentials may be needed to download gated model files, but are never parsed by application code or written to job artifacts.
- Local model paths and Ollama names are configuration values, not repository contents.

## Testing and coverage

Add `coverage` to the development dependency group and configure a repository-wide line-coverage gate with `fail_under = 80`. CI and local verification must run the same command:

```bash
uv run coverage run --source=src -m pytest
uv run coverage report
```

Tests must cover:

- local ASR and Ollama adapters through fake transports;
- llama-server startup, readiness failure, and cleanup;
- local stage dispatch and ASR-before-translation ordering;
- translation-only resume behavior;
- missing-artifact recovery;
- explicit RunPod fallback dispatch;
- actionable failures for unavailable local runtimes;
- wrapper backend selection and environment handling.

No test downloads model weights or requires a running Ollama/llama-server instance. A separate manual pilot validates real model loading and speed.

## Acceptance criteria

The implementation is accepted when:

1. The default wrapper runs the pilot without creating a RunPod pod.
2. Granite produces a non-empty ordered transcript from 60-second chunks.
3. TranslateGemma produces non-empty Spanish text from the transcript.
4. ASR and translation do not remain loaded simultaneously.
5. A translation-only retry does not rerun ASR.
6. RunPod remains available only through explicit selection and its existing tests remain green.
7. Repository line coverage is at least 80% and `pytest`, Ruff, and strict mypy pass.
8. The pilot's local real-time factor is recorded before batch processing.
9. No private artifacts or credentials enter Git.
