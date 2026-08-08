# Speech Localizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a small public repository and Docker worker that accepts an audio file, runs Granite Speech ASR and TranslateGemma translation on a disposable RunPod pod, and leaves Spanish text ready for the user’s existing local Kokoro/Abogen workflow.

**Architecture:** The local Python CLI owns job directories and wraps `runpodctl`, SSH, and SCP for pod lifecycle and artifact transfer. The same package runs inside the Docker image as a resumable worker; it loads Granite Speech and TranslateGemma sequentially, writes filesystem artifacts, and exits. RSS downloading and local audiobook synthesis remain thin local helpers.

**Tech Stack:** Python 3.10+, `argparse`, `pathlib`, `dataclasses`, `pytest`, `ffmpeg`, Hugging Face Transformers/PyTorch, Docker, GHCR, `runpodctl`, SSH/SCP.

## Global Constraints

- Keep the implementation filesystem-based; do not add a database, web UI, queue, or always-on service.
- Keep the repository and image public-safe: never commit credentials, media, transcripts, translations, model weights, caches, or pod IDs.
- Use `ibm-granite/granite-3.2-8b-speech` through `GraniteSpeechProcessor` and `GraniteSpeechForConditionalGeneration` for ASR.
- Use `google/translategemma-4b-it` through `AutoProcessor` and `AutoModelForImageTextToText` for translation.
- Feed TranslateGemma one ASR segment at a time by default; its model card specifies a 2K-token input context and a strict single-entry user content format.
- Normalize input audio to mono 16 kHz WAV and split it into 60-second chunks before ASR.
- Load ASR and translation models sequentially and release the first model before loading the second.
- Treat original music and sound effects as out of scope; produce Spanish-only narration text for local synthesis.
- Stop and delete are separate operations; stopping must not remove job artifacts.
- Every implementation task ends with focused tests and a small Git commit.

---

## File Map

Create these files during the plan:

```text
speech-localizer/
  .dockerignore
  .env.example
  .gitignore
  Dockerfile
  README.md
  pyproject.toml
  requirements-worker.txt
  src/speech_localizer/
    __init__.py
    __main__.py
    audio.py
    cli.py
    config.py
    feed.py
    jobs.py
    manifest.py
    runpod.py
    segments.py
    worker.py
    models/
      __init__.py
      granite.py
      translategemma.py
  tests/
    conftest.py
    test_audio.py
    test_cli.py
    test_feed.py
    test_manifest.py
    test_models.py
    test_runpod.py
    test_segments.py
    test_worker.py
  .github/workflows/container.yml
```

Responsibilities:

- `config.py`: environment-backed configuration with no secret persistence.
- `types.py` is intentionally avoided; `segments.py` owns segment data and validation, while `manifest.py` owns job state.
- `jobs.py`: create and locate local job directories.
- `feed.py`: parse RSS/Atom enclosures and download source files.
- `audio.py`: invoke `ffmpeg` and expose deterministic chunk metadata.
- `models/`: lazy, GPU-only model adapters; importing the local CLI must not import PyTorch.
- `worker.py`: stage orchestration and resumability.
- `runpod.py`: subprocess boundary for `runpodctl`, SSH, and SCP.
- `cli.py`: small user-facing command surface.
- `tests/conftest.py`: shared `config`, `fake_runner`, `fake_loader`, `fake_granite`, and `fake_client` fixtures plus `make_job` and `make_job_with_asr_artifact` helpers.

---

### Task 1: Bootstrap the Python package and configuration

**Files:**
- Create: `pyproject.toml`
- Create: `src/speech_localizer/__init__.py`
- Create: `src/speech_localizer/__main__.py`
- Create: `src/speech_localizer/config.py`
- Create: `src/speech_localizer/cli.py`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `README.md`
- Create: `tests/conftest.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces `Config` and `load_config(environ: Mapping[str, str] | None = None) -> Config`.
- Produces the installable console command `sl` mapped to `speech_localizer.cli:main`.
- `main(argv: Sequence[str] | None = None, repo_dir: Path | None = None, client: object | None = None) -> int` supports test injection while the console entry point calls it with no arguments; Task 7 narrows the injected object to `RunPodClient`.
- `python -m speech_localizer` delegates to the same `main()` function.

- [ ] **Step 1: Write the failing configuration tests**

```python
def test_load_config_uses_safe_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_config({
        "SL_RUNPOD_IMAGE": "ghcr.io/example/speech-localizer:main",
        "SL_RUNPOD_GPU_ID": "NVIDIA GeForce RTX 4090",
    })
    assert config.jobs_dir == tmp_path / "jobs"
    assert config.state_dir == tmp_path / ".state"
    assert config.chunk_seconds == 60
    assert config.asr_model_id == "ibm-granite/granite-3.2-8b-speech"
    assert config.translation_model_id == "google/translategemma-4b-it"


def test_load_config_requires_runpod_image_and_gpu(monkeypatch):
    with pytest.raises(ValueError, match="SL_RUNPOD_IMAGE"):
        load_config({})
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run:

```bash
python -m pytest tests/test_cli.py -q
```

Expected: FAIL because `speech_localizer.config` and `load_config` do not exist.

- [ ] **Step 3: Implement the package skeleton and configuration**

`Config` must include these fields:

```python
@dataclass(frozen=True)
class Config:
    repo_dir: Path
    jobs_dir: Path
    state_dir: Path
    runpod_image: str
    runpod_gpu_id: str
    runpod_container_disk_gb: int
    runpod_pod_name: str
    remote_jobs_dir: str
    ssh_user: str
    chunk_seconds: int
    asr_model_id: str
    translation_model_id: str
```

Read values from `SL_*` variables, default `repo_dir` to `Path.cwd()`, `jobs_dir` to `repo_dir / "jobs"`, `state_dir` to `repo_dir / ".state"`, `runpod_container_disk_gb` to `60`, `runpod_pod_name` to `speech-localizer`, `remote_jobs_dir` to `/workspace/jobs`, `ssh_user` to `root`, `chunk_seconds` to `60`, and the two model IDs above. Raise `ValueError` naming each missing required variable and `ValueError` for non-positive integer settings. Do not read or write credentials in this module.

Add this minimal packaging configuration:

```toml
[project]
name = "speech-localizer"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8,<9"]

[project.scripts]
sl = "speech_localizer.cli:main"

[build-system]
requires = ["setuptools>=75,<77"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
```

Add the `sl` console entry point and a minimal `main()` that supports `sl --help` without importing any model dependency. Add `.gitignore` entries for `jobs/`, `.state/`, `.venv/`, `.env`, model caches, generated audio, and Python build/test files.

- [ ] **Step 4: Run the focused tests and verify they pass**

Run:

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_cli.py -q
python -m speech_localizer --help
```

Expected: the editable install succeeds, tests PASS, and help exits with status 0.

- [ ] **Step 5: Commit the foundation**

```bash
git add pyproject.toml src .env.example .gitignore README.md tests/conftest.py tests/test_cli.py
git commit -m "chore: bootstrap speech localizer package"
```

---

### Task 2: Add job directories, manifests, segments, and validation

**Files:**
- Create: `src/speech_localizer/segments.py`
- Create: `src/speech_localizer/manifest.py`
- Create: `src/speech_localizer/jobs.py`
- Create: `tests/test_segments.py`
- Create: `tests/test_manifest.py`

**Interfaces:**
- `Segment(id: int, start_seconds: float, end_seconds: float, text: str)`.
- `TranslatedSegment(id: int, start_seconds: float, end_seconds: float, source_text: str, target_text: str)`.
- `validate_translations(source: Sequence[Segment], translated: Sequence[TranslatedSegment]) -> None` raises `ValueError` for missing, duplicate, reordered, or empty translated segments.
- `render_translation_text(segments: Sequence[TranslatedSegment]) -> str` joins non-empty target text with blank lines and appends one final newline; an empty sequence returns an empty string.
- `create_job(jobs_dir: Path, source: Path, model_ids: Mapping[str, str]) -> Path` creates a stable job directory and copies the source into `source/`.
- `read_manifest(job_dir: Path) -> dict` and `write_manifest(job_dir: Path, manifest: Mapping[str, object]) -> None` use atomic JSON replacement.
- `update_stage(job_dir: Path, stage: str, status: str, artifact: str | None = None, error: str | None = None) -> None` updates only the named stage.

- [ ] **Step 1: Write failing segment and manifest tests**

```python
def test_validate_translations_rejects_missing_segment():
    source = [
        Segment(0, 0.0, 60.0, "one"),
        Segment(1, 60.0, 120.0, "two"),
    ]
    translated = [TranslatedSegment(0, 0.0, 60.0, "one", "uno")]
    with pytest.raises(ValueError, match="missing segment 1"):
        validate_translations(source, translated)


def test_manifest_stage_update_is_resumable(tmp_path):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"audio")
    job_dir = create_job(tmp_path / "jobs", source, {"asr": "asr-id"})
    update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    manifest = read_manifest(job_dir)
    assert manifest["stages"]["asr"]["status"] == "complete"
    assert manifest["stages"]["translation"]["status"] == "pending"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_segments.py tests/test_manifest.py -q
```

Expected: FAIL because the segment and manifest modules do not exist.

- [ ] **Step 3: Implement the data model and atomic manifest writes**

Use JSON-safe dataclasses for segments. Store manifests in this shape:

```json
{
  "job_id": "episode-name-abc123",
  "source": {"name": "episode.mp3", "sha256": "..."},
  "models": {"asr": "...", "translation": "..."},
  "stages": {
    "asr": {"status": "pending", "artifact": null, "error": null},
    "translation": {"status": "pending", "artifact": null, "error": null}
  }
}
```

Create the job ID from a sanitized source stem plus the first 8 characters of its SHA-256. Copy the input with `shutil.copy2`. Write JSON to `manifest.json.tmp`, flush and close it, then replace `manifest.json` with `Path.replace()`.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_segments.py tests/test_manifest.py -q
```

Expected: PASS, including duplicate/order/empty validation cases and atomic manifest updates.

- [ ] **Step 5: Commit the job model**

```bash
git add src/speech_localizer/segments.py src/speech_localizer/manifest.py src/speech_localizer/jobs.py tests/test_segments.py tests/test_manifest.py
git commit -m "feat: add resumable job artifacts"
```

---

### Task 3: Implement RSS downloading and audio chunk preparation

**Files:**
- Create: `src/speech_localizer/feed.py`
- Create: `src/speech_localizer/audio.py`
- Create: `tests/test_feed.py`
- Create: `tests/test_audio.py`

**Interfaces:**
- `Episode(guid: str, title: str, published: str, enclosure_url: str, filename: str)`.
- `parse_feed(xml_bytes: bytes) -> list[Episode]` supports RSS `<enclosure>` entries and Atom `<link rel="enclosure">` entries.
- `download_episode(episode: Episode, destination: Path, opener: Callable) -> Path` streams to `.part` and atomically renames on success.
- `AudioChunk(index: int, path: Path, start_seconds: float, end_seconds: float)`.
- `build_ffmpeg_command(source: Path, output_dir: Path, chunk_seconds: int) -> list[str]` returns a shell-free command using mono 16 kHz WAV output.
- `split_audio(source: Path, output_dir: Path, chunk_seconds: int = 60, runner: Callable = subprocess.run) -> list[AudioChunk]` executes FFmpeg and discovers ordered `chunk-*.wav` files.

- [ ] **Step 1: Write failing feed and FFmpeg command tests**

```python
def test_parse_feed_reads_enclosures():
    episodes = parse_feed(FIXTURE_RSS.encode())
    assert episodes[0].title == "Episode 1"
    assert episodes[0].enclosure_url == "https://example.test/episode-1.mp3"


def test_build_ffmpeg_command_normalizes_and_segments(tmp_path):
    command = build_ffmpeg_command(tmp_path / "input.mp3", tmp_path / "chunks", 60)
    assert command[:2] == ["ffmpeg", "-y"]
    assert "-ac" in command and command[command.index("-ac") + 1] == "1"
    assert "-ar" in command and command[command.index("-ar") + 1] == "16000"
    assert command[-1].endswith("chunk-%05d.wav")
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_feed.py tests/test_audio.py -q
```

Expected: FAIL because `feed.py` and `audio.py` do not exist.

- [ ] **Step 3: Implement RSS parsing and safe downloads**

Use `xml.etree.ElementTree` and namespace-insensitive tag matching. Prefer the RSS GUID, fall back to enclosure URL, and sanitize titles to filesystem-safe filenames with the original enclosure suffix. `download_episode` must create the destination directory, write bytes in chunks, delete `.part` on an exception, and return the final path. Existing non-empty files are returned without downloading again.

- [ ] **Step 4: Implement FFmpeg chunk preparation**

Build this command shape without `shell=True`:

```text
ffmpeg -y -i INPUT -vn -ac 1 -ar 16000 -f segment -segment_time 60 -c:a pcm_s16le OUTPUT/chunk-%05d.wav
```

Use the configured chunk duration rather than hard-coding `60` in the implementation. Set each chunk’s approximate start/end from its index and duration; audiobook synthesis does not need source alignment. Raise `RuntimeError` containing the captured FFmpeg stderr when the command fails.

- [ ] **Step 5: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_feed.py tests/test_audio.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit feed and audio preparation**

```bash
git add src/speech_localizer/feed.py src/speech_localizer/audio.py tests/test_feed.py tests/test_audio.py
git commit -m "feat: add feed downloads and audio chunking"
```

---

### Task 4: Add lazy Granite Speech and TranslateGemma adapters

**Files:**
- Create: `src/speech_localizer/models/__init__.py`
- Create: `src/speech_localizer/models/granite.py`
- Create: `src/speech_localizer/models/translategemma.py`
- Create: `tests/test_models.py`
- Modify: `requirements-worker.txt`

**Interfaces:**
- `GraniteSpeechBackend(model_id: str, loader: ModelLoader | None = None)` with `transcribe(chunk: AudioChunk) -> str` and `close() -> None`.
- `TranslateGemmaBackend(model_id: str, loader: ModelLoader | None = None)` with `build_message(text: str, source_lang_code: str, target_lang_code: str) -> list[dict[str, object]]`, `translate(text: str, source_lang_code: str = "en", target_lang_code: str = "es") -> str`, and `close() -> None`.
- `ModelLoader = Callable[[str], tuple[object, object]]` is a test-injectable loader returning the processor and model objects needed by an adapter.
- Importing either model module locally must not import `torch` or `transformers` until the backend constructor is used.

- [ ] **Step 1: Write failing adapter contract tests with fake Transformers modules**

```python
def test_translategemma_builds_required_single_entry_message(monkeypatch):
    backend = TranslateGemmaBackend("google/translategemma-4b-it", loader=fake_loader)
    message = backend.build_message("The senate met.", "en", "es")
    assert message == [{
        "role": "user",
        "content": [{
            "type": "text",
            "source_lang_code": "en",
            "target_lang_code": "es",
            "text": "The senate met.",
        }],
    }]


def test_granite_passes_16khz_audio_to_processor(fake_granite, tmp_path):
    chunk = AudioChunk(0, tmp_path / "chunk.wav", 0.0, 60.0)
    backend = GraniteSpeechBackend("ibm-granite/granite-3.2-8b-speech", loader=fake_granite)
    assert backend.transcribe(chunk) == "decoded transcript"
    assert fake_granite.processor.sample_rate == 16000
```

- [ ] **Step 2: Run adapter tests to verify they fail**

Run:

```bash
python -m pytest tests/test_models.py -q
```

Expected: FAIL because the model adapters do not exist.

- [ ] **Step 3: Implement the Granite Speech adapter**

Lazy-load these classes inside the constructor:

```python
from transformers import GraniteSpeechForConditionalGeneration, GraniteSpeechProcessor
```

Load the processor and model with `from_pretrained(model_id, device_map="auto")`. Read each normalized WAV with `soundfile`, pass its samples to `processor(audio=samples, sampling_rate=16000, return_tensors="pt")`, move inputs to the model device, call `generate(max_new_tokens=512)`, and decode with `processor.batch_decode(..., skip_special_tokens=True)[0]`. Use `torch.inference_mode()` and delete model/processor in `close()` followed by `torch.cuda.empty_cache()` when CUDA is available.

- [ ] **Step 4: Implement the TranslateGemma adapter**

Lazy-load `AutoProcessor` and `AutoModelForImageTextToText`. Build exactly one user content entry, as required by the model card:

```python
messages = [{
    "role": "user",
    "content": [{
        "type": "text",
        "source_lang_code": source_lang_code,
        "target_lang_code": target_lang_code,
        "text": text,
    }],
}]
```

Call `processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")`, generate deterministically with `do_sample=False`, remove the prompt token prefix, and decode only the generated tokens. Use `torch.inference_mode()` and release memory in `close()`. Reject empty input and empty decoded output with `ValueError`.

Set worker dependencies in `requirements-worker.txt` to:

```text
torch>=2.6,<3
transformers>=4.57,<5
accelerate>=1.2,<2
safetensors>=0.5,<1
soundfile>=0.13,<1
```

- [ ] **Step 5: Run adapter tests to verify they pass**

Run:

```bash
python -m pytest tests/test_models.py -q
```

Expected: PASS without downloading a model or requiring a GPU.

- [ ] **Step 6: Commit the model adapters**

```bash
git add src/speech_localizer/models requirements-worker.txt tests/test_models.py
git commit -m "feat: add Granite and TranslateGemma adapters"
```

---

### Task 5: Implement the resumable remote worker

**Files:**
- Create: `src/speech_localizer/worker.py`
- Create: `tests/test_worker.py`
- Modify: `src/speech_localizer/segments.py`

**Interfaces:**
- `WorkerConfig(chunk_seconds: int, asr_model_id: str, translation_model_id: str)`.
- `run_job(job_dir: Path, config: WorkerConfig, asr_factory: Callable | None = None, translation_factory: Callable | None = None) -> None`.
- CLI entry point: `python -m speech_localizer.worker --job-dir /workspace/jobs/<job-id> --stage all|asr|translation`.

- [ ] **Step 1: Write failing worker tests using fake backends**

```python
def test_worker_writes_asr_and_translation_artifacts(tmp_path):
    job_dir = make_job(tmp_path, "episode.mp3")
    run_job(
        job_dir,
        WorkerConfig(60, "fake-asr", "fake-translation"),
        asr_factory=lambda _: FakeASR(),
        translation_factory=lambda _: FakeTranslator(),
    )
    assert (job_dir / "asr/transcript.json").exists()
    assert (job_dir / "translation/segments.es.json").exists()
    assert (job_dir / "translation/text.es.txt").read_text() == "Texto de prueba.\n"
    assert read_manifest(job_dir)["stages"]["translation"]["status"] == "complete"


def test_worker_skips_completed_asr_on_translation_retry(tmp_path):
    job_dir = make_job_with_asr_artifact(tmp_path)
    asr = ExplodingASR()
    run_job(job_dir, WorkerConfig(60, "fake-asr", "fake-translation"), asr_factory=lambda _: asr,
            translation_factory=lambda _: FakeTranslator())
    assert asr.called is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_worker.py -q
```

Expected: FAIL because the worker entry point does not exist.

- [ ] **Step 3: Implement the ASR stage**

Load the manifest and return immediately for a complete stage. Otherwise call `split_audio`, instantiate Granite, transcribe chunks in filename order, create one `Segment` per chunk, and atomically write `asr/transcript.json` as an array of segment objects. Record the model ID and artifact path, then mark ASR complete. On an exception, mark ASR failed with the exception text before re-raising.

- [ ] **Step 4: Implement the translation stage**

Read and validate `asr/transcript.json`, instantiate TranslateGemma only after closing Granite, translate each non-empty source segment from English to Spanish, create matching `TranslatedSegment` objects, run `validate_translations`, and atomically write both `translation/segments.es.json` and `translation/text.es.txt`. Mark translation complete only after both files exist. On failure, record the translation error and leave ASR complete for retry.

- [ ] **Step 5: Add the worker CLI and model cleanup**

`--stage asr` runs only ASR, `--stage translation` requires a completed ASR artifact, and `--stage all` runs both. Use exit status 2 for invalid job state and exit status 1 for model/runtime failures. Always call `close()` on a constructed backend in a `finally` block.

- [ ] **Step 6: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_worker.py tests/test_segments.py -q
python -m speech_localizer.worker --help
```

Expected: PASS and worker help exits with status 0.

- [ ] **Step 7: Commit the worker**

```bash
git add src/speech_localizer/worker.py src/speech_localizer/segments.py tests/test_worker.py
git commit -m "feat: add resumable ASR translation worker"
```

---

### Task 6: Implement RunPod lifecycle, SSH, and artifact transfer

**Files:**
- Create: `src/speech_localizer/runpod.py`
- Create: `tests/test_runpod.py`
- Modify: `src/speech_localizer/config.py`

**Interfaces:**
- `CommandRunner.run(args: Sequence[str], capture_output: bool = True) -> CompletedProcess[str]`.
- `SSHInfo(host: str, port: int, user: str)`.
- `RunPodClient.create() -> str`, `start(pod_id: str)`, `stop(pod_id: str)`, `get(pod_id: str) -> dict`, `ssh_info(pod_id: str) -> SSHInfo`.
- `RunPodClient.run_remote(pod_id: str, command: Sequence[str]) -> None`.
- `RunPodClient.upload(pod_id: str, local_path: Path, remote_path: str) -> None`.
- `RunPodClient.download(pod_id: str, remote_path: str, local_path: Path) -> None`.

- [ ] **Step 1: Write failing command-construction and JSON-parsing tests**

```python
def test_create_uses_current_runpodctl_flags(fake_runner):
    client = RunPodClient(config, fake_runner)
    assert client.create() == "pod-123"
    assert fake_runner.calls[0][:4] == ["runpodctl", "pod", "create", "--image"]
    assert ["--gpu-id", "NVIDIA GeForce RTX 4090"] == fake_runner.calls[0][fake_runner.calls[0].index("--gpu-id"):fake_runner.calls[0].index("--gpu-id") + 2]


def test_ssh_info_maps_json_host_and_port(fake_runner):
    info = RunPodClient(config, fake_runner).ssh_info("pod-123")
    assert info.host == "1.2.3.4"
    assert info.port == 22222
    assert info.user == "root"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_runpod.py -q
```

Expected: FAIL because `runpod.py` does not exist.

- [ ] **Step 3: Implement the `runpodctl` wrapper**

Use argument lists, never shell strings. Create pods with the documented command shape:

```text
runpodctl pod create --image IMAGE --gpu-id GPU_ID --gpu-count 1 --container-disk-in-gb DISK --ssh --output json
```

Use `runpodctl pod start POD_ID`, `runpodctl pod stop POD_ID`, `runpodctl pod get POD_ID --output json`, and `runpodctl ssh info POD_ID --output json`. Parse the returned JSON and accept the CLI’s pod ID, status, host, port, and user fields. Default the SSH user to `root` when the info response omits it.

- [ ] **Step 4: Implement SSH/SCP transfers**

Use `ssh -p PORT USER@HOST` for remote commands and `scp -P PORT LOCAL USER@HOST:REMOTE` for uploads/downloads. Create the remote job directory before uploading. Add `-o BatchMode=yes` so authentication failures are immediate and visible. Do not disable host-key checking in the implementation.

- [ ] **Step 5: Implement ignored pod state**

Store the active pod ID at `.state/pod-id`. `write_pod_id` writes atomically; `read_pod_id` returns `None` if absent; `clear_pod_id` removes only that file. Do not store API tokens or SSH private keys.

- [ ] **Step 6: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_runpod.py -q
```

Expected: PASS, including command arrays, JSON parsing, and transfer paths.

- [ ] **Step 7: Commit the RunPod boundary**

```bash
git add src/speech_localizer/runpod.py src/speech_localizer/config.py tests/test_runpod.py
git commit -m "feat: add RunPod lifecycle client"
```

---

### Task 7: Add the small CLI and local synthesis handoff

**Files:**
- Modify: `src/speech_localizer/cli.py`
- Modify: `src/speech_localizer/jobs.py`
- Modify: `tests/test_cli.py`
- Modify: `README.md`

**Interfaces:**
- `sl pod start|status|stop|ssh` delegates to `RunPodClient` and `.state/pod-id`.
- `sl feed download RSS_URL [--limit N]` creates local jobs from feed episodes.
- `sl job submit JOB_ID` uploads the local job to `/workspace/jobs/<job-id>`.
- `sl job run JOB_ID [--stage all|asr|translation]` invokes the remote worker.
- `sl job pull JOB_ID` downloads `asr/`, `translation/`, `manifest.json`, and `logs/`.
- `sl local synth JOB_ID` verifies `translation/text.es.txt`, copies it to `local/source.txt`, and prints the path for the existing Kokoro/Abogen workflow. It must not install, configure, or invoke either local tool.

- [ ] **Step 1: Write failing CLI tests with a fake RunPod client**

Define `run_cli(argv, repo_dir=None, client=None)` in `tests/test_cli.py` to call `speech_localizer.cli.main(argv, repo_dir=repo_dir, client=client)` without spawning a subprocess. Define `make_translated_job(tmp_path)` in the same test module.

```python
def test_job_pull_downloads_only_generated_artifacts(tmp_path, fake_client, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_cli(["job", "pull", "episode-abc"], client=fake_client)
    assert fake_client.downloaded == [
        ("/workspace/jobs/episode-abc/asr", "jobs/episode-abc/asr"),
        ("/workspace/jobs/episode-abc/translation", "jobs/episode-abc/translation"),
        ("/workspace/jobs/episode-abc/manifest.json", "jobs/episode-abc/manifest.json"),
        ("/workspace/jobs/episode-abc/logs", "jobs/episode-abc/logs"),
    ]


def test_local_synth_prepares_abogen_input(tmp_path):
    job_dir = make_translated_job(tmp_path)
    run_cli(["local", "synth", job_dir.name], repo_dir=tmp_path)
    assert (job_dir / "local/source.txt").read_text() == "Texto de prueba.\n"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_cli.py -q
```

Expected: FAIL because the subcommands do not exist.

- [ ] **Step 3: Implement pod commands**

`pod start` must reuse a running pod from `.state/pod-id`; start a stopped pod with `runpodctl pod start`; otherwise create one and save its ID. Print the ID and state after each operation. `pod stop` stops but does not clear the ID, allowing a later `pod start`. `pod ssh` uses `RunPodClient.ssh_info` and opens the configured SSH command.

- [ ] **Step 4: Implement feed and job commands**

`feed download` calls `parse_feed`, applies `--limit` after ordering newest-to-oldest, downloads enclosures, creates jobs, and prints one job ID per line. `job submit` verifies the source and manifest exist, then uploads the entire `source/` directory and manifest. `job run` invokes the remote command:

```text
python -m speech_localizer.worker --job-dir /workspace/jobs/JOB_ID --stage STAGE
```

`job pull` downloads only generated artifacts and merges the remote manifest into the local job directory.

- [ ] **Step 5: Implement the local handoff**

`local synth` must fail with a clear message if translation is incomplete. Otherwise copy `translation/text.es.txt` to `local/source.txt` and print:

```text
Ready for Kokoro/Abogen: jobs/JOB_ID/local/source.txt
```

- [ ] **Step 6: Run tests and CLI help**

Run:

```bash
python -m pytest tests/test_cli.py -q
sl pod --help
sl feed --help
sl job --help
sl local --help
```

Expected: PASS and all help commands exit with status 0.

- [ ] **Step 7: Commit the CLI**

```bash
git add src/speech_localizer/cli.py src/speech_localizer/jobs.py tests/test_cli.py README.md
git commit -m "feat: add local job and pod commands"
```

---

### Task 8: Build the public Docker image and CI workflow

**Files:**
- Create: `Dockerfile`
- Create: `.dockerignore`
- Create: `.github/workflows/container.yml`
- Modify: `README.md`
- Modify: `pyproject.toml`

**Interfaces:**
- `docker build -t speech-localizer:local .` produces the worker image.
- Container default command is `python -m speech_localizer.worker`.
- `docker run --gpus all ... --help` prints worker help without downloading model weights.
- GitHub Actions publishes `ghcr.io/<owner>/speech-localizer:main` on pushes to `main`.

- [ ] **Step 1: Write the Docker smoke-test command**

Run before adding the Dockerfile:

```bash
docker build -t speech-localizer:local .
```

Expected: FAIL because no Dockerfile exists.

- [ ] **Step 2: Implement the image**

Use `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` as the CUDA-enabled base, install `ffmpeg`, copy the package, install `requirements-worker.txt`, and set:

```dockerfile
ENTRYPOINT ["python3", "-m", "speech_localizer.worker"]
```

Do not bake model weights or credentials into the image. Set `HF_HOME=/workspace/huggingface` so a mounted workspace can cache model downloads without changing job artifacts. Keep the worker source and CLI package in the image so the local `job run` command uses the same code version.

- [ ] **Step 3: Add the GHCR workflow**

Use `docker/login-action` with `registry: ghcr.io` and `${{ secrets.GITHUB_TOKEN }}`, then `docker/build-push-action` with tags for the commit SHA and `main`. Grant the workflow `packages: write`. Do not add personal access tokens to repository files.

- [ ] **Step 4: Document build, configuration, and model access**

README must include:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
set -a; . ./.env; set +a
sl pod start
```

Document that the user must accept the Gemma/TranslateGemma terms on Hugging Face and provide `HF_TOKEN` through the environment if the model download requires authentication. Document `runpodctl` authentication as an external prerequisite and show `sl job submit`, `sl job run`, `sl job pull`, `sl local synth`, and `sl pod stop` for one job.

- [ ] **Step 5: Run Docker and Python verification**

Run:

```bash
python -m pytest -q
docker build -t speech-localizer:local .
docker run --rm speech-localizer:local --help
```

Expected: all tests PASS, image build succeeds, and worker help exits 0 without downloading model weights.

- [ ] **Step 6: Commit the image and CI**

```bash
git add Dockerfile .dockerignore .github/workflows/container.yml pyproject.toml README.md
git commit -m "build: add GPU worker image and GHCR workflow"
```

---

### Task 9: Run the real one-episode pilot and verify recovery

**Files:**
- Modify: `README.md` only if a command or prerequisite discovered during the pilot needs correction.
- Generated locally and ignored: `jobs/`, `.state/`, model cache.

- [ ] **Step 1: Verify local prerequisites**

Run:

```bash
runpodctl doctor
runpodctl pod list
ffmpeg -version
sl --help
```

Expected: RunPod authentication succeeds, FFmpeg is available, and the CLI is installed.

- [ ] **Step 2: Build and publish the public repository**

From the repository root, create the public GitHub repository and push the committed code:

```bash
gh repo create speech-localizer --public --source=. --remote=origin --push
```

Confirm the GHCR workflow publishes the image, then set `SL_RUNPOD_IMAGE` to the published `ghcr.io/<owner>/speech-localizer:main` image.

- [ ] **Step 3: Download one completed episode**

Run:

```bash
sl feed download "PODCAST_RSS_URL" --limit 1
```

Record the printed job ID. Verify the source file and `manifest.json` exist locally before uploading.

- [ ] **Step 4: Start the disposable GPU pod and run the worker**

Run:

```bash
sl pod start
sl job submit JOB_ID
sl job run JOB_ID --stage all
sl job pull JOB_ID
```

The first model download may take time. Verify the pulled manifest marks both `asr` and `translation` complete and that Spanish text is non-empty and ordered.

- [ ] **Step 5: Exercise resume behavior**

Run ASR as a separate stage, stop the pod, restart it, and then run translation:

```bash
sl job run JOB_ID --stage asr
sl job pull JOB_ID
sl pod stop
sl pod start
sl job run JOB_ID --stage translation
sl job pull JOB_ID
```

Confirm the worker reuses the existing ASR artifact and does not run Granite again during the translation-only run.

- [ ] **Step 6: Hand off to local synthesis and stop the pod**

Run:

```bash
sl local synth JOB_ID
sl pod stop
```

Open the printed `local/source.txt` with the existing Kokoro/Abogen workflow. Confirm the generated audio is Spanish-only, then keep or delete the pod explicitly according to cost needs.

- [ ] **Step 7: Record pilot results**

Add a short README section containing the verified model/image tags, the real command sequence, approximate processing time, and any known quality limitation. Do not commit media, transcripts, translations, logs containing prompts, credentials, or pod IDs.

- [ ] **Step 8: Commit only documentation corrections**

```bash
git add README.md
git commit -m "docs: record pilot workflow"
```

## Plan self-review

- The design’s single-image architecture is implemented by Tasks 4, 5, and 8.
- RSS input and future batch iteration are covered by Tasks 3, 7, and 9.
- Resumability and artifact validation are covered by Tasks 2 and 5.
- RunPod start/stop, SSH, upload, and download are covered by Tasks 6 and 7.
- Public-repository boundaries are covered by Tasks 1, 8, and 9.
- Local Kokoro/Abogen integration remains a path handoff, as requested, rather than a second TTS subsystem.
- No web service, database, queue, or cloud persistence is introduced.
