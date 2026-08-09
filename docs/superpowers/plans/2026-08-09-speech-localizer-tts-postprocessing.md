# Speech Localizer TTS Post-Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a resumable Gemma4-powered post-processing and review loop that turns segment-oriented Spanish translations into clean paragraph-oriented TTS text.

**Architecture:** Preserve ASR and TranslateGemma artifacts unchanged. Add a local `postprocess` stage that plans larger overlapping-context windows, emits only each window's center text, merges the centers into a candidate, and runs a read-only reviewer. Reviewer findings trigger targeted regeneration for at most a configurable number of iterations; the latest candidate is copied to `local/source.txt`, including when the stage ends in resumable `needs_review`.

**Tech Stack:** Python 3.10, dataclasses, filesystem JSON/text artifacts, existing `HttpTransport` and Ollama `/api/chat`, Docker Compose, pytest, Ruff, strict mypy, coverage.

## Global Constraints

- Spanish-only final narration; final output is plain text for Kokoro/Abogen.
- Do not modify `asr/transcript.json`, `translation/segments.es.json`, or `translation/text.es.txt`.
- Preserve spoken meaning; do not summarize, invent, or add explanations.
- Remove timestamps, labels, metadata, and music/SFX markers from the TTS text.
- Use `gemma4:e2b` through the persistent local Ollama service.
- Keep Granite ASR, TranslateGemma, post-processing, and review runtimes sequential to avoid VRAM contention.
- Tests must not download models or require live Ollama/llama-server.
- Keep `.env` canonical; never commit `.env`, media, model weights, transcripts, translations, caches, or credentials.
- Use `uv`, Ruff `select = ["ALL"]`, strict mypy, and maintain at least 80% coverage.
- Existing RunPod ASR/translation stages remain unchanged; post-processing is local-only.

---

## File map

- Modify `src/speech_localizer/manifest.py`: register the `postprocess` stage, `needs_review` status, and legacy-manifest stage migration.
- Modify `src/speech_localizer/jobs.py`: initialize new jobs with a pending `postprocess` stage.
- Modify `src/speech_localizer/config.py`: load the postprocessor model and window/review bounds.
- Create `src/speech_localizer/postprocess.py`: pure window planning, prompt text, merge, and review-result types/parsing.
- Create `src/speech_localizer/models/ollama_postprocess.py`: Gemma4 rewrite/review adapter and Ollama unload behavior.
- Create `src/speech_localizer/postprocess_worker.py`: filesystem-backed iteration and resume loop.
- Modify `src/speech_localizer/local_worker.py`: run post-processing after translation and expose the local `postprocess` stage.
- Modify `src/speech_localizer/cli.py`: add local postprocess dispatch and prefer its artifact for synthesis while preserving legacy fallback.
- Modify `scripts/submit_podcast.py`: require the postprocessor model setting for local backend execution.
- Modify `compose.yaml`: pull both Ollama models into the persistent volume.
- Modify `.env.example`: document postprocessor model and bounds.
- Modify `README.md`: document the new output flow, resume state, and pilot benchmark command.
- Modify `tests/test_manifest.py`, `tests/test_config.py`, `tests/test_local_worker.py`, `tests/test_cli.py`, `tests/test_submit_podcast.py`, and `tests/test_dockerfile.py` for integration coverage.
- Create `tests/test_postprocess.py`, `tests/test_postprocess_model.py`, and `tests/test_postprocess_worker.py` for pure logic, adapter, and loop coverage.

---

### Task 1: Add postprocess manifest state and configuration

**Files:**
- Modify: `src/speech_localizer/manifest.py:13-61`
- Modify: `src/speech_localizer/jobs.py:create_job`
- Modify: `src/speech_localizer/config.py:14-116`
- Test: `tests/test_manifest.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Add `ensure_stage(job_dir: Path, stage: str) -> None` in `manifest.py`. It must atomically add a missing stage as `{"status": "pending", "artifact": None, "error": None}` and reject unknown stages.
- Extend `update_stage` to accept `stage="postprocess"` and `status="needs_review"`.
- Extend `Config` with:
  ```python
  ollama_postprocess_model: str
  postprocess_window_segments: int
  postprocess_context_segments: int
  postprocess_review_context_segments: int
  postprocess_max_review_iterations: int
  ```
- `load_config(..., require_local=True)` must require `SL_OLLAMA_POSTPROCESS_MODEL`; defaults for non-local loading are `gemma4:e2b`, center size `4`, context size `4`, reviewer context size `8`, and maximum iterations `3`.

- [ ] **Step 1: Write failing manifest tests**

Add tests covering a new job and a legacy job:

```python
def test_new_job_has_pending_postprocess_stage(tmp_path):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"audio")
    job_dir = create_job(tmp_path / "jobs", source, {"asr": "a", "translation": "t"})
    manifest = read_manifest(job_dir)
    assert manifest["stages"]["postprocess"] == {
        "status": "pending",
        "artifact": None,
        "error": None,
    }


def test_legacy_manifest_can_gain_postprocess_stage(tmp_path):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"audio")
    job_dir = create_job(tmp_path / "jobs", source, {"asr": "a"})
    manifest = read_manifest(job_dir)
    del manifest["stages"]["postprocess"]
    write_manifest(job_dir, manifest)
    ensure_stage(job_dir, "postprocess")
    assert read_manifest(job_dir)["stages"]["postprocess"]["status"] == "pending"


def test_needs_review_is_a_valid_postprocess_status(tmp_path):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"audio")
    job_dir = create_job(tmp_path / "jobs", source, {"asr": "a"})
    update_stage(job_dir, "postprocess", "needs_review", "postprocess/latest.txt")
    assert read_manifest(job_dir)["stages"]["postprocess"]["status"] == "needs_review"
```

Import `write_manifest` and `ensure_stage` as needed. Run:

```bash
uv run pytest tests/test_manifest.py -q
```

Expected: FAIL because the stage and status are not registered yet.

- [ ] **Step 2: Implement stage registration and migration**

Add `postprocess` to `_ALLOWED_STAGES`, add `needs_review` to
`_ALLOWED_STATUSES`, add the `ensure_stage` helper, and include the pending
stage in `create_job`. Keep the existing atomic `write_manifest` path.

- [ ] **Step 3: Add failing configuration tests**

Extend `tests/test_config.py` with assertions for the defaults and overrides:

```python
def test_local_config_loads_postprocess_settings(tmp_path):
    config = load_config(
        {
            "SL_GRANITE_GGUF": str(tmp_path / "granite.gguf"),
            "SL_OLLAMA_TRANSLATION_MODEL": "translate",
            "SL_OLLAMA_POSTPROCESS_MODEL": "gemma4:e2b",
            "SL_POSTPROCESS_WINDOW_SEGMENTS": "6",
            "SL_POSTPROCESS_CONTEXT_SEGMENTS": "5",
            "SL_POSTPROCESS_REVIEW_CONTEXT_SEGMENTS": "12",
            "SL_POSTPROCESS_MAX_REVIEW_ITERATIONS": "4",
        },
        require_runpod=False,
        require_local=True,
    )
    assert config.ollama_postprocess_model == "gemma4:e2b"
    assert config.postprocess_window_segments == 6
    assert config.postprocess_context_segments == 5
    assert config.postprocess_review_context_segments == 12
    assert config.postprocess_max_review_iterations == 4
```

Also assert that `require_local=True` raises for a missing
`SL_OLLAMA_POSTPROCESS_MODEL`, and that zero/negative bounds raise the existing
positive-integer error. Run:

```bash
uv run pytest tests/test_config.py -q
```

Expected: FAIL until `Config` and `load_config` expose the new fields.

- [ ] **Step 4: Implement configuration loading**

Add the five frozen dataclass fields and load them with the exact environment
names above. Use `_required` for the postprocessor model in local mode and
`_positive_int` for all four integer settings. Preserve existing RunPod and
translation defaults.

- [ ] **Step 5: Run the focused tests and commit**

```bash
uv run pytest tests/test_manifest.py tests/test_config.py -q
uv run ruff check src/speech_localizer/manifest.py src/speech_localizer/jobs.py src/speech_localizer/config.py tests/test_manifest.py tests/test_config.py
 git add src/speech_localizer/manifest.py src/speech_localizer/jobs.py src/speech_localizer/config.py tests/test_manifest.py tests/test_config.py
 git commit -m "feat: add postprocess manifest and config state"
```

Expected: all focused tests pass.

---

### Task 2: Implement pure window planning, prompts, merge, and review parsing

**Files:**
- Create: `src/speech_localizer/postprocess.py`
- Test: `tests/test_postprocess.py`

**Interfaces:**
- Consume the existing `TranslatedSegment` type from `speech_localizer.segments`.
- Define:
  ```python
  @dataclass(frozen=True, slots=True)
  class PostprocessWindow:
      index: int
      center: tuple[TranslatedSegment, ...]
      context: tuple[TranslatedSegment, ...]
  ```
- Define:
  ```python
  @dataclass(frozen=True, slots=True)
  class ReviewFinding:
      window_indices: tuple[int, ...]
      severity: Literal["error", "warning"]
      category: str
      instruction: str

  @dataclass(frozen=True, slots=True)
  class ReviewResult:
      status: Literal["pass", "needs_review"]
      findings: tuple[ReviewFinding, ...]
  ```
- Define pure functions:
  ```python
  def plan_windows(
      segments: Sequence[TranslatedSegment],
      center_segments: int,
      context_segments: int,
  ) -> tuple[PostprocessWindow, ...]: ...

  def build_rewrite_prompt(
      window: PostprocessWindow,
      findings: Sequence[ReviewFinding] = (),
  ) -> str: ...

  def merge_window_outputs(
      windows: Sequence[PostprocessWindow],
      outputs: Mapping[int, str],
  ) -> str: ...

  def build_review_prompt(raw_text: str, candidate_text: str, review_context: str) -> str: ...

  def parse_review_result(raw: str, valid_window_indices: Collection[int]) -> ReviewResult: ...
  ```

- [ ] **Step 1: Write failing window-planner tests**

Use small `TranslatedSegment` fixtures and assert that center ranges are
non-overlapping while context ranges overlap:

```python
def test_plan_windows_emits_each_center_segment_once():
    segments = make_segments(5)
    windows = plan_windows(segments, center_segments=2, context_segments=1)
    assert [[s.id for s in w.center] for w in windows] == [[0, 1], [2, 3], [4]]
    assert [s.id for s in windows[1].context] == [1, 2, 3, 4]
```

Add tests for empty input, invalid non-positive bounds, and the final short
window. Run:

```bash
uv run pytest tests/test_postprocess.py -q
```

Expected: FAIL because the module and functions do not exist.

- [ ] **Step 2: Implement window planning and merge rules**

Implement `plan_windows` with `range(0, len(segments), center_segments)`. For
each center range, include up to `context_segments` preceding and following
segments in `context`. `merge_window_outputs` must reject missing or duplicate
window indexes, reject blank center output, preserve window order, join cleaned
center outputs with exactly one blank line, and end with one newline.

- [ ] **Step 3: Write failing prompt and review-parser tests**

Assert that the rewrite prompt contains the TTS purpose, Spanish-only output
rule, no-invention rule, center/context markers, and any targeted finding. Add
review parser tests for a pass response, a valid needs-review response, fenced
JSON, unknown window IDs, malformed JSON, and empty findings.

Use this reviewer payload shape in tests:

```json
{
  "status": "needs_review",
  "findings": [
    {
      "window_indices": [2],
      "severity": "error",
      "category": "omission",
      "instruction": "Restore the missing sentence about the treaty."
    }
  ]
}
```

- [ ] **Step 4: Implement prompts and parser**

Build prompts that tell Gemma4 to prepare natural Spanish narration for TTS,
not subtitles or literal segment output. Include context as reference and mark
only the center range as output. Parse reviewer JSON after removing an optional
Markdown code fence; validate status, findings, severity, non-empty instructions,
and window indexes. Raise `ValueError` for malformed or out-of-range data.

- [ ] **Step 5: Run focused tests and commit**

```bash
uv run pytest tests/test_postprocess.py -q
uv run ruff check src/speech_localizer/postprocess.py tests/test_postprocess.py
uv run mypy src/speech_localizer/postprocess.py
 git add src/speech_localizer/postprocess.py tests/test_postprocess.py
 git commit -m "feat: add postprocess window and review primitives"
```

Expected: all focused tests pass.

---

### Task 3: Add the Gemma4 Ollama postprocess/reviewer adapter

**Files:**
- Create: `src/speech_localizer/models/ollama_postprocess.py`
- Test: `tests/test_postprocess_model.py`

**Interfaces:**
- Define a protocol usable by the worker:
  ```python
  class PostprocessBackendProtocol(Protocol):
      def rewrite(self, prompt: str) -> str: ...
      def review(self, prompt: str, valid_window_indices: Collection[int]) -> ReviewResult: ...
      def close(self) -> None: ...
  ```
- Implement:
  ```python
  class OllamaPostprocessBackend:
      def __init__(self, model_id: str, base_url: str, transport: HttpTransport) -> None: ...
      def rewrite(self, prompt: str) -> str: ...
      def review(self, prompt: str, valid_window_indices: Collection[int]) -> ReviewResult: ...
      def close(self) -> None: ...
  ```

- [ ] **Step 1: Write failing adapter tests**

Use the existing fake transport pattern from `tests/test_local_models.py`.
Assert that `rewrite` sends a non-streaming `/api/chat` request with the
configured model and returns `message.content.strip()`; assert that non-200 and
blank responses raise. Assert that `review` passes the response content to
`parse_review_result`. Assert that `close` sends exactly one
`{"model": model_id, "keep_alive": 0}` request and is idempotent.

- [ ] **Step 2: Implement the adapter**

Reuse the existing `HttpTransport` request shape and `UrllibTransport` behavior.
Use the same Ollama `/api/chat` endpoint for rewrite and review. Do not make the
reviewer rewrite text; it only parses and returns `ReviewResult`. Keep the close
behavior bounded and tolerant of unload errors, matching the existing
`OllamaTranslationBackend`.

- [ ] **Step 3: Run focused tests and commit**

```bash
uv run pytest tests/test_postprocess_model.py -q
uv run ruff check src/speech_localizer/models/ollama_postprocess.py tests/test_postprocess_model.py
uv run mypy src/speech_localizer/models/ollama_postprocess.py
 git add src/speech_localizer/models/ollama_postprocess.py tests/test_postprocess_model.py
 git commit -m "feat: add Ollama postprocess reviewer backend"
```

Expected: all focused tests pass without an Ollama server.

---

### Task 4: Implement the resumable postprocess/review worker

**Files:**
- Create: `src/speech_localizer/postprocess_worker.py`
- Test: `tests/test_postprocess_worker.py`

**Interfaces:**
- Define:
  ```python
  def run_postprocess_job(
      job_dir: Path,
      config: Config,
      backend: PostprocessBackendProtocol,
  ) -> None: ...
  ```
- The worker reads `translation/segments.es.json`, writes
  `postprocess/iterations/<NNN>/windows/<window-index>.txt`,
  `candidate.txt`, `review.json`, and atomically updates `postprocess/latest.txt`.

- [ ] **Step 1: Write a fake backend and failing worker tests**

Create a fake backend that records rewrite/review calls and returns configured
outputs. Add tests for:

```python
def test_postprocess_success_writes_candidate_and_marks_complete(tmp_path): ...
def test_reviewer_regenerates_only_flagged_windows(tmp_path): ...
def test_review_bound_marks_needs_review_and_preserves_candidate(tmp_path): ...
def test_resuming_needs_review_uses_existing_candidate_and_iteration(tmp_path): ...
def test_model_failure_marks_failed_without_replacing_latest(tmp_path): ...
```

The targeted-regeneration assertion must compare the fake backend's rewrite call
window indexes before and after the second iteration. The resume test must prove
that ASR and translation files are byte-for-byte unchanged and that only the
postprocess iteration advances.

Run:

```bash
uv run pytest tests/test_postprocess_worker.py -q
```

Expected: FAIL because the worker does not exist.

- [ ] **Step 2: Implement first-iteration window processing**

Ensure a legacy manifest gains the postprocess stage, require a complete ASR and
translation artifact, read translated segments, plan windows from config, call
`backend.rewrite` for each center, persist each window output, merge the
candidate, and write `postprocess/latest.txt` atomically. Set the stage to
`running` before model calls and `failed` with the exception text on failure.

- [ ] **Step 3: Implement reviewer and targeted iteration state**

After a complete candidate, build the configured review context and call
`backend.review`. Persist the `ReviewResult` as JSON. On `pass`, update the stage
to `complete` with artifact `postprocess/latest.txt`. On findings, carry forward
unaffected window outputs, regenerate only affected windows, and increment the
iteration directory. Stop at `postprocess_max_review_iterations`, update the
stage to `needs_review`, and leave `latest.txt` usable.

- [ ] **Step 4: Implement resume behavior**

When the manifest is `needs_review` and `postprocess/latest.txt` exists, load the
latest review report and window outputs instead of rebuilding ASR, translation,
or unflagged postprocess windows. If the configured maximum has been increased,
continue from the next iteration. Reject resume when required postprocess files
are missing rather than silently treating them as complete.

- [ ] **Step 5: Run focused tests and commit**

```bash
uv run pytest tests/test_postprocess_worker.py -q
uv run ruff check src/speech_localizer/postprocess_worker.py tests/test_postprocess_worker.py
uv run mypy src/speech_localizer/postprocess_worker.py
 git add src/speech_localizer/postprocess_worker.py tests/test_postprocess_worker.py
 git commit -m "feat: add resumable postprocess review loop"
```

Expected: all focused tests pass.

---

### Task 5: Integrate local execution and synthesis handoff

**Files:**
- Modify: `src/speech_localizer/local_worker.py:18-90`
- Modify: `src/speech_localizer/cli.py:58-65,243-264`
- Modify: `scripts/submit_podcast.py:192-208`
- Test: `tests/test_local_worker.py`
- Test: `tests/test_cli.py`
- Test: `tests/test_submit_podcast.py`

**Interfaces:**
- Extend `LocalStage` to `Literal["all", "asr", "translation", "postprocess"]`.
- Add `_run_local_postprocess(job_dir: Path, config: Config) -> None` that creates one `OllamaPostprocessBackend`, invokes `run_postprocess_job`, and closes the backend in `finally`.
- `run_local_job(..., stage="all")` must run ASR, translation, and postprocess in that order.

- [ ] **Step 1: Write failing integration tests**

Update local worker tests to assert that `stage="all"` invokes postprocessing
after translation, `stage="postprocess"` does not invoke ASR or translation,
and a `needs_review` postprocess stage is resumable. Add CLI tests asserting
local `--stage` accepts `postprocess` while RunPod `job run --stage` retains only
`all`, `asr`, and `translation`.

Add a synthesis test that prefers `postprocess/latest.txt` when the postprocess
stage is `complete` or `needs_review`, while preserving the current translation
fallback for legacy manifests with no postprocess stage.

Update local submit-wrapper tests so the required environment names include
`SL_OLLAMA_POSTPROCESS_MODEL` and local execution still calls:

```text
local run JOB_ID --stage all
local synth JOB_ID
```

Run:

```bash
uv run pytest tests/test_local_worker.py tests/test_cli.py tests/test_submit_podcast.py -q
```

Expected: FAIL until dispatch and handoff use the new stage.

- [ ] **Step 2: Integrate the backend into `local_worker.py`**

Import the new adapter and worker. Construct the backend with
`config.ollama_postprocess_model`, `config.ollama_url`, and one
`UrllibTransport`. Close it exactly once after the worker returns or raises.
Do not start Granite for postprocessing.

- [ ] **Step 3: Extend CLI dispatch and legacy handoff**

Add `postprocess` only to the local run parser and local stage handling. In
`_local_synth`, use `postprocess/latest.txt` when the postprocess stage is
`complete` or `needs_review` and the file exists. If the manifest has no
postprocess stage, retain the existing translation handoff for legacy and
RunPod-pulled jobs. Refuse a pending or failed postprocess stage rather than
copying raw translation silently.

- [ ] **Step 4: Run integration tests and commit**

```bash
uv run pytest tests/test_local_worker.py tests/test_cli.py tests/test_submit_podcast.py -q
uv run ruff check src/speech_localizer/local_worker.py src/speech_localizer/cli.py scripts/submit_podcast.py tests/test_local_worker.py tests/test_cli.py tests/test_submit_podcast.py
uv run mypy src/speech_localizer/local_worker.py src/speech_localizer/cli.py scripts/submit_podcast.py
 git add src/speech_localizer/local_worker.py src/speech_localizer/cli.py scripts/submit_podcast.py tests/test_local_worker.py tests/test_cli.py tests/test_submit_podcast.py
 git commit -m "feat: integrate local TTS postprocessing stage"
```

Expected: all focused integration tests pass.

---

### Task 6: Update Compose, environment documentation, and README

**Files:**
- Modify: `compose.yaml:18-31`
- Modify: `.env.example:13-23`
- Modify: `README.md` local Compose, batch workflow, and output sections
- Test: `tests/test_dockerfile.py`

**Interfaces:**
- Compose must pull both `${SL_OLLAMA_TRANSLATION_MODEL}` and
  `${SL_OLLAMA_POSTPROCESS_MODEL:-gemma4:e2b}` into the existing `ollama-data`
  volume before starting `speech-localizer`.
- `.env.example` must document:
  ```text
  SL_OLLAMA_POSTPROCESS_MODEL=gemma4:e2b
  SL_POSTPROCESS_WINDOW_SEGMENTS=4
  SL_POSTPROCESS_CONTEXT_SEGMENTS=4
  SL_POSTPROCESS_REVIEW_CONTEXT_SEGMENTS=8
  SL_POSTPROCESS_MAX_REVIEW_ITERATIONS=3
  ```

- [ ] **Step 1: Write failing Compose/configuration assertions**

Extend `test_compose_orchestrates_ollama_and_one_shot_pipeline` to assert the
postprocess model variable and the second `ollama pull`. Add a test that the
example environment documents all five postprocess settings. Run:

```bash
uv run pytest tests/test_dockerfile.py -q
```

Expected: FAIL because Compose and `.env.example` do not mention the new model
or settings.

- [ ] **Step 2: Update Compose model initialization**

Change `ollama-init` from a single `ollama` entrypoint command to a shell command
that pulls the translation model and then the postprocess model, preserving
`restart: "no"` and `service_completed_successfully` dependency behavior. Keep
both models in the existing named volume and do not add a second Ollama service.

- [ ] **Step 3: Document configuration and outputs**

Add the postprocess settings to `.env.example`. Update README text to explain
that `translation/text.es.txt` remains the raw segment-oriented translation,
while `local/source.txt` is generated from the postprocess candidate. Document
`--stage postprocess`, `needs_review` resumption, the Gemma4 model pull, and the
fact that RunPod remains ASR/translation-only.

Add the reproducible pilot benchmark procedure. Select a job with completed
translation before running these commands:

```bash
PILOT_JOB_ID="$(python - <<'PY'
from pathlib import Path
import json

for manifest_path in sorted(Path("jobs").glob("*/manifest.json")):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stages = manifest.get("stages", {})
    if (
        stages.get("translation", {}).get("status") == "complete"
        and (manifest_path.parent / "translation/segments.es.json").is_file()
        and (manifest_path.parent / "translation/text.es.txt").is_file()
    ):
        print(manifest_path.parent.name)
        break
else:
    raise SystemExit("no completed translation pilot job found")
PY
)"
/usr/bin/time -f 'elapsed_seconds=%e' \
  docker compose run --rm --no-deps speech-localizer \
  local run "$PILOT_JOB_ID" --stage postprocess
docker compose run --rm --no-deps speech-localizer \
  local synth "$PILOT_JOB_ID"
```

The README must state that the pilot already has ASR and translation artifacts,
so the benchmark measures only post-processing and review.

- [ ] **Step 4: Validate Compose and commit**

```bash
uv run pytest tests/test_dockerfile.py -q
docker compose config --quiet
git diff --check
git add compose.yaml .env.example README.md tests/test_dockerfile.py
git commit -m "docs: configure Gemma4 TTS postprocessing"
```

Expected: Compose validation and focused tests pass.

---

### Task 7: Run the pilot benchmark and full verification

**Files:**
- Modify: `README.md` only if measured benchmark results are added after the run.
- No media, transcripts, translations, model files, or job artifacts may be committed.

- [ ] **Step 1: Select an existing pilot job**

Select a completed pilot automatically without downloading or rerunning any
upstream stage:

```bash
PILOT_JOB_ID="$(python - <<'PY'
from pathlib import Path
import json

for manifest_path in sorted(Path("jobs").glob("*/manifest.json")):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stages = manifest.get("stages", {})
    translation = stages.get("translation", {})
    if (
        translation.get("status") == "complete"
        and (manifest_path.parent / "translation/segments.es.json").is_file()
        and (manifest_path.parent / "translation/text.es.txt").is_file()
    ):
        print(manifest_path.parent.name)
        break
else:
    raise SystemExit("no completed translation pilot job found")
PY
)"
printf 'pilot_job=%s\\n' "$PILOT_JOB_ID"
```

The selected job must have source audio measurable with `ffprobe`. Do not invoke
`local run` with `--stage all` for this benchmark.

- [ ] **Step 2: Ensure Compose has Gemma4 and run only postprocessing**

Run the model initializer after the implementation is built:

```bash
docker compose up -d --build ollama ollama-init
docker compose run --rm --no-deps speech-localizer \
  local run "$PILOT_JOB_ID" --stage postprocess
docker compose run --rm --no-deps speech-localizer \
  local synth "$PILOT_JOB_ID"
```

Confirm that the pilot manifest shows ASR and translation unchanged and that
`local/source.txt` comes from `postprocess/latest.txt`.

- [ ] **Step 3: Calculate measured postprocess RTF**

Use the pilot source duration and the timed command output:

```bash
ffprobe -v error -show_entries format=duration \
  -of default=nw=1:nk=1 jobs/"$PILOT_JOB_ID"/source/*
```

Report postprocess RTF as:

```text
postprocess RTF = postprocess wall-clock seconds / source audio seconds
```

Also record review iterations, reviewer status, candidate paragraph count, and
peak GPU memory from `nvidia-smi`.

- [ ] **Step 4: Run the complete verification suite**

```bash
uv run pytest -q
uv run coverage run --source=src -m pytest
uv run coverage report
uv run ruff check .
uv run mypy src
uv run pytest tests/test_dockerfile.py -q
docker compose config --quiet
git diff --check
git status --short --branch
```

Expected: tests pass, coverage remains at least 80%, Ruff and mypy pass, Compose
configuration is valid, and only intended source/docs changes are present.

- [ ] **Step 5: Record the benchmark decision**

Add the measured pilot RTF and resource result to the README only after the
benchmark completes. Keep the model decision explicit: retain `gemma4:e2b` if
quality and speed are acceptable; otherwise create a separate follow-up design
for evaluating a larger model. Do not change model selection inside this plan
based on an unmeasured assumption.

---

## Execution notes

- Complete each task in order; each task ends with a focused test run and a
  separate commit.
- Do not start the real pilot benchmark until Tasks 1–6 and the full test suite
  pass.
- If the existing 193-episode Compose batch is still running, wait for it to
  finish or explicitly stop it before rebuilding Compose for the pilot benchmark;
  do not run a second batch against the same jobs concurrently.
