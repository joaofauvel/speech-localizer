# Speech Localizer Local Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make local Granite Speech plus Ollama TranslateGemma inference the default podcast workflow while preserving RunPod as an explicit fallback and enforcing 80%+ line coverage.

**Architecture:** Keep the existing filesystem job and manifest format. Add a local runner that executes ASR and translation as separate stage invocations: a short-lived llama.cpp Granite server produces `asr/transcript.json`, then Ollama translates those text segments after the ASR runtime is released. The existing Transformers/RunPod worker remains behind the explicit RunPod backend.

**Tech Stack:** Python 3.10+, `uv`, stdlib `urllib`, llama.cpp `llama-server`, Ollama local HTTP API, pytest, coverage.py, Ruff `select = ["ALL"]`, strict mypy.

## Global Constraints

- Local inference is the default; RunPod is opt-in with `--backend runpod`.
- ASR and translation are separate stages and must not keep both model runtimes resident.
- Keep one explicit 60-second audio chunking boundary; do not add VAD, overlap, or adaptive chunking.
- Granite Speech uses a local GGUF through llama.cpp's audio-transcription endpoint.
- TranslateGemma uses a configured quantized Ollama model; do not commit model weights or caches.
- RAM offloading is allowed as a runtime fallback; benchmark the pilot before batch processing.
- `.envrc` is loaded externally through `direnv exec .`; application code must not parse `.envrc`.
- No media, transcripts, translations, model weights, credentials, pod IDs, or caches may be committed.
- Preserve resumability: a stage is reusable only when its manifest status is `complete` and its declared artifact exists.
- Add a repository-wide coverage.py line gate with `fail_under = 80`.
- Every task must use TDD: write a failing test, verify red, implement the smallest change, verify green.

---

## File map

- `pyproject.toml`, `uv.lock`: local runtime and coverage dependencies/configuration.
- `src/speech_localizer/config.py`: local model paths, endpoint, binary, and timeout settings.
- `src/speech_localizer/local_runtime.py`: llama-server lifecycle and HTTP transport primitives.
- `src/speech_localizer/models/granite_local.py`: Granite GGUF audio-transcription adapter.
- `src/speech_localizer/models/ollama.py`: Ollama TranslateGemma text adapter.
- `src/speech_localizer/local_worker.py`: separate local ASR/translation stage orchestration.
- `src/speech_localizer/cli.py`: `sl local run` dispatch while retaining `sl local synth` and RunPod commands.
- `scripts/submit_podcast.py`: local-default wrapper with explicit RunPod fallback.
- `tests/test_config.py`, `tests/test_local_runtime.py`, `tests/test_local_models.py`, `tests/test_local_worker.py`, `tests/test_cli.py`, `tests/test_submit_podcast.py`: unit and integration-boundary coverage.
- `README.md`, `.env.example`: local installation, model setup, fallback usage, and pilot benchmark instructions.
- `.github/workflows/container.yml`: enforce tests, coverage, Ruff, and mypy without rebuilding the image as part of this implementation.

---

### Task 1: Add local configuration and the 80% coverage gate

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `src/speech_localizer/config.py`
- Modify: `tests/test_cli.py` or create `tests/test_config.py`
- Modify: `.gitignore` if coverage output is not already ignored
- Modify: `.github/workflows/container.yml`

**Interfaces:**
- Extend `Config` with `granite_gguf: Path`, `llama_server_bin: str`, `llama_host: str`, `llama_port: int`, `llama_startup_timeout: int`, `ollama_url: str`, and `ollama_translation_model: str`.
- Extend `load_config` with `require_local: bool = False`; local commands require `SL_GRANITE_GGUF` and `SL_OLLAMA_TRANSLATION_MODEL`, while worker mode and RunPod-only commands retain their current requirements.
- Defaults: `SL_LLAMA_SERVER_BIN=llama-server`, `SL_LLAMA_HOST=127.0.0.1`, `SL_LLAMA_PORT=9797`, `SL_LLAMA_STARTUP_TIMEOUT=60`, and `SL_OLLAMA_URL=http://127.0.0.1:11434`.

- [ ] **Step 1: Write failing configuration and coverage tests.**

Add tests that prove local configuration rejects missing model settings, accepts valid paths/endpoints, keeps `load_config({}, require_runpod=False)` working for the remote worker, and that the coverage command has a configured 80% gate.

- [ ] **Step 2: Run the focused tests and coverage configuration check.**

Run:

```bash
uv run pytest tests/test_config.py -q
```

Expected: FAIL because the local fields and coverage configuration do not exist.

- [ ] **Step 3: Add dependencies and configuration.**

Add `coverage>=7,<8` to the development group, configure:

```toml
[tool.coverage.run]
source = ["src"]

[tool.coverage.report]
fail_under = 80
show_missing = true
```

Add the local fields and validation without reading `.envrc` in application code. Regenerate the lockfile with `uv lock`.

- [ ] **Step 4: Run focused verification.**

Run:

```bash
uv run pytest tests/test_config.py -q
uv run ruff check src/speech_localizer/config.py tests/test_config.py
uv run mypy src
```

Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add pyproject.toml uv.lock src/speech_localizer/config.py tests/test_config.py .gitignore .github/workflows/container.yml
git commit -m "build: configure local runtime and coverage gate"
```

---

### Task 2: Implement llama-server lifecycle and HTTP primitives

**Files:**
- Create: `src/speech_localizer/local_runtime.py`
- Create: `tests/test_local_runtime.py`

**Interfaces:**
- `LlamaServerConfig` is a frozen dataclass containing `binary`, `model_path`, `host`, `port`, and `startup_timeout`.
- `LlamaServer` is a context manager with `start()`, `close()`, and `base_url` properties. It starts `llama-server --model MODEL --host HOST --port PORT`, polls `GET /health` until HTTP 200 or timeout, and always terminates/reaps its child process.
- `HttpTransport` is a testable protocol for `request(method: str, url: str, body: bytes | None, headers: Mapping[str, str]) -> tuple[int, bytes]`.
- `UrllibTransport` implements the protocol using `urllib.request` and maps connection failures to `RuntimeError` with the URL and remediation.
- `encode_multipart(fields: Mapping[str, str], file_field: str, filename: str, content_type: str, payload: bytes) -> tuple[bytes, str]` produces a valid multipart request body and content type.

- [ ] **Step 1: Write failing lifecycle, timeout, cleanup, HTTP, and multipart tests.**

Use fake `Popen`, clock, transport, and HTTP responses. Assert exact subprocess arguments, readiness polling, timeout cleanup, nonzero child cleanup, URL errors, and multipart fields. No test may start llama-server or require a model file.

- [ ] **Step 2: Run the focused tests.**

```bash
uv run pytest tests/test_local_runtime.py -q
```

Expected: FAIL because the module does not exist.

- [ ] **Step 3: Implement the minimal runtime primitives.**

Use `subprocess.Popen` with captured stderr, `urllib.request`, and deterministic cleanup. Do not add a third-party HTTP dependency.

- [ ] **Step 4: Verify.**

```bash
uv run pytest tests/test_local_runtime.py -q
uv run ruff check src/speech_localizer/local_runtime.py tests/test_local_runtime.py
uv run mypy src
```

Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/speech_localizer/local_runtime.py tests/test_local_runtime.py
git commit -m "feat: add local llama server runtime"
```

---

### Task 3: Add local Granite and Ollama model adapters

**Files:**
- Create: `src/speech_localizer/models/granite_local.py`
- Create: `src/speech_localizer/models/ollama.py`
- Create: `tests/test_local_models.py`
- Modify: `src/speech_localizer/models/__init__.py` only if exports are needed

**Interfaces:**
- `GraniteLlamaBackend(model_id: str, server: LlamaServer, transport: HttpTransport)` implements `transcribe(chunk: AudioChunk) -> str` and `close() -> None`. It POSTs the WAV bytes to `/v1/audio/transcriptions` with the existing punctuation prompt, extracts JSON `text`, rejects empty/malformed responses, and does not load Transformers or Torch.
- `OllamaTranslationBackend(model_id: str, base_url: str, transport: HttpTransport)` implements the existing translation protocol and `close()`. It POSTs to `/api/chat` with a single user message requesting English-to-Spanish translation-only output, parses `message.content`, rejects empty/malformed responses, and sends `keep_alive: 0` during close to release the model.
- Both adapters expose only the existing `ASRBackendProtocol`/`TranslationBackendProtocol` behavior to the worker.

- [ ] **Step 1: Write failing adapter tests.**

Test successful Granite JSON extraction, WAV multipart upload, empty/error response handling, Ollama request model/messages/keep-alive fields, Spanish result extraction, and malformed response errors with a fake transport.

- [ ] **Step 2: Run focused tests.**

```bash
uv run pytest tests/test_local_models.py -q
```

Expected: FAIL because the adapters do not exist.

- [ ] **Step 3: Implement adapters.**

Reuse `encode_multipart` and the existing `AudioChunk` paths. Keep prompts deterministic and return generated text only.

- [ ] **Step 4: Verify.**

```bash
uv run pytest tests/test_local_models.py -q
uv run ruff check src/speech_localizer/models tests/test_local_models.py
uv run mypy src
```

Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/speech_localizer/models/granite_local.py src/speech_localizer/models/ollama.py tests/test_local_models.py src/speech_localizer/models/__init__.py
git commit -m "feat: add local Granite and Ollama adapters"
```

---

### Task 4: Orchestrate separate local ASR and translation stages

**Files:**
- Create: `src/speech_localizer/local_worker.py`
- Create: `tests/test_local_worker.py`
- Modify: `src/speech_localizer/worker.py` only if a small public stage-artifact helper is needed

**Interfaces:**
- `run_local_job(job_dir: Path, config: Config, stage: Literal["all", "asr", "translation"]) -> None`.
- For `all`, call the ASR stage first and translation second as separate `run_job` invocations. The ASR invocation creates a `LlamaServer` only if ASR is incomplete; closing the backend terminates it before translation begins.
- The translation invocation reads only the ASR transcript and creates `OllamaTranslationBackend`; it must not instantiate Granite or start llama-server.
- `asr` and `translation` retry only their selected stage. Translation raises a clear error if the ASR artifact is absent.

- [ ] **Step 1: Write failing orchestration tests.**

Inject fake ASR/translation factories and fake runtime lifecycle events. Assert event order `asr-start -> asr-close -> translation-start -> translation-close`, assert translation-only does not start ASR, assert a failed translation can be retried, and assert missing ASR artifacts fail before an Ollama request.

- [ ] **Step 2: Run focused tests.**

```bash
uv run pytest tests/test_local_worker.py -q
```

Expected: FAIL because the local runner does not exist.

- [ ] **Step 3: Implement the stage runner.**

Reuse `run_job`, the existing 60-second `split_audio` behavior, manifest artifact checks, and existing backend protocols. Do not duplicate manifest or segment rendering logic.

- [ ] **Step 4: Verify.**

```bash
uv run pytest tests/test_local_worker.py tests/test_worker.py -q
uv run ruff check src/speech_localizer/local_worker.py tests/test_local_worker.py
uv run mypy src
```

Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/speech_localizer/local_worker.py tests/test_local_worker.py src/speech_localizer/worker.py
git commit -m "feat: separate local ASR and translation stages"
```

---

### Task 5: Add local CLI dispatch and wrapper backend selection

**Files:**
- Modify: `src/speech_localizer/cli.py`
- Modify: `scripts/submit_podcast.py`
- Modify: `scripts/submit-podcast` only if help/arguments need forwarding changes
- Modify: `tests/test_cli.py`
- Modify: `tests/test_submit_podcast.py`

**Interfaces:**
- Add `sl local run JOB_ID --stage {all,asr,translation}`. It loads local configuration and calls `run_local_job`; `sl local synth` remains config-free.
- Add `--backend {local,runpod}` to `scripts/submit_podcast.py`, default `local`.
- Local wrapper flow is `feed download -> local run -> local synth`, with no pod lifecycle and no RunPod environment requirement.
- RunPod wrapper flow remains the existing pod start/wait/submit/run/pull/synth/stop sequence and is selected only by `--backend runpod`.
- `--keep-pod`, readiness timeout, and poll interval are accepted for the RunPod backend; local backend rejects `--keep-pod` with an actionable parser error.

- [ ] **Step 1: Write failing CLI/wrapper tests.**

Test local CLI stage dispatch without RunPod variables, local wrapper command order, default backend, explicit RunPod preservation, missing local configuration, and invalid `--keep-pod` use. Use fake `_run_sl`, runtime runner, and filesystem jobs; never start a model or pod.

- [ ] **Step 2: Run focused tests.**

```bash
uv run pytest tests/test_cli.py tests/test_submit_podcast.py -q
```

Expected: FAIL because the local subcommand and backend option do not exist.

- [ ] **Step 3: Implement dispatch and wrapper split.**

Keep the current command execution boundaries and security behavior. Do not parse `.envrc`; `scripts/submit-podcast` continues to invoke `direnv exec .`.

- [ ] **Step 4: Verify.**

```bash
uv run pytest tests/test_cli.py tests/test_submit_podcast.py -q
uv run ruff check src/speech_localizer/cli.py scripts tests/test_cli.py tests/test_submit_podcast.py
uv run mypy src
```

Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add src/speech_localizer/cli.py scripts tests/test_cli.py tests/test_submit_podcast.py
git commit -m "feat: make local inference the default workflow"
```

---

### Task 6: Document local setup and enforce quality checks

**Files:**
- Modify: `README.md`
- Modify: `.env.example`
- Modify: `.github/workflows/container.yml`
- Modify: `.gitignore` if needed
- Create or modify: `tests/test_coverage.py` only if a focused configuration test is useful

**Interfaces:**
- Document installing llama.cpp and Ollama outside the repository, starting Ollama, placing/importing Granite GGUF, selecting the installed quantized TranslateGemma model, and checking GPU/CPU placement with `ollama ps`.
- Document the default local wrapper and explicit `--backend runpod` fallback.
- Document `SL_CHUNK_SECONDS=60` and that no additional VAD/overlap chunking is used.
- CI runs `uv run coverage run --source=src -m pytest`, `uv run coverage report`, `uv run ruff check .`, and `uv run mypy src`; it does not build/publish a new image as part of this work.

- [ ] **Step 1: Write failing documentation/command tests if existing README tests cover command snippets.**

Add assertions for local setup variables, default backend, fallback backend, and the exact coverage command only if the repository's existing documentation test pattern supports them; otherwise use the coverage configuration test from Task 1.

- [ ] **Step 2: Run the relevant tests.**

```bash
uv run pytest -q
```

Expected: the new documentation/coverage checks fail before the README and CI changes.

- [ ] **Step 3: Update documentation and CI.**

Do not include real model paths, tokens, pod IDs, media, or generated output. Explain that the exact Ollama model name is the one shown by `ollama list` after the user installs the selected quantization.

- [ ] **Step 4: Verify the quality gate.**

```bash
uv run coverage run --source=src -m pytest
uv run coverage report
uv run ruff check .
uv run mypy src
```

Expected: all commands pass and coverage is at least 80.0%.

- [ ] **Step 5: Commit.**

```bash
git add README.md .env.example .github/workflows/container.yml .gitignore tests
git commit -m "docs: document local inference setup and coverage"
```

---

### Task 7: Manual local pilot and final regression verification

**Files:**
- Modify: `README.md` only for measured pilot results.
- Generated/ignored: `jobs/`, `.state/`, local model caches, coverage data.

- [ ] **Step 1: Verify local prerequisites without exposing secrets.**

Run:

```bash
ollama --version
ollama list
llama-server --version
ffmpeg -version
```

Confirm the configured Granite GGUF exists and the configured Ollama model appears in `ollama list`. Do not print tokens or model-cache paths containing private data.

- [ ] **Step 2: Run the short local pilot.**

Run:

```bash
direnv exec . ./scripts/submit-podcast "https://historyofrome.libsyn.com/rss"
```

Record only elapsed time, audio duration, stage statuses, output character/word counts, and the real-time factor. Verify no RunPod pod is created, `translation/text.es.txt` is non-empty Spanish, and `local/source.txt` exists.

- [ ] **Step 3: Verify translation-only resume.**

Delete only the local translation outputs, mark translation pending through the normal retry path, and run:

```bash
direnv exec . uv run sl local run JOB_ID --stage translation
```

Confirm ASR is not invoked and the transcript is reused.

- [ ] **Step 4: Run final verification.**

```bash
uv run pytest -q
uv run coverage run --source=src -m pytest
uv run coverage report
uv run ruff check .
uv run mypy src
```

Expected: all tests pass, coverage is at least 80%, and no image build occurs.

- [ ] **Step 5: Commit measured documentation only.**

```bash
git add README.md
git commit -m "docs: record local inference pilot"
```
