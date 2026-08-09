# Speech Localizer TTS Post-Processing Design

## Status

Approved for implementation planning. The benchmark will use an existing pilot
job whose ASR and translation stages are already complete; it will not rerun
ASR or translation.

## Goal

Add a local post-processing stage that converts the segment-oriented Spanish
TranslateGemma output into clean, paragraph-oriented Spanish prose suitable for
Kokoro/Abogen text-to-speech.

The final user-facing artifact remains one plain-text file per episode:

```text
jobs/JOB_ID/local/source.txt
```

## Scope and non-goals

### In scope

- A resumable `postprocess` stage after translation.
- Gemma4 `gemma4:e2b` served by the persistent local Ollama container.
- Larger rolling input windows with overlap used only for context.
- Center-only window output, merged into one episode text.
- A read-only reviewer and bounded targeted regeneration loop.
- Configurable context and review bounds.
- Tests with mocked model responses and a real pilot benchmark.

### Out of scope

- Changing ASR or TranslateGemma behavior.
- Producing subtitles, timestamps, or paragraph-level synchronization data.
- Human review UI or a database.
- Automatic synthesis through Kokoro/Abogen.
- Replacing the immutable raw translation artifacts.

## Pipeline architecture

The local pipeline becomes:

```text
ASR -> translation -> postprocess/review loop -> local/source.txt
```

The existing artifacts remain immutable:

```text
asr/transcript.json
translation/segments.es.json
translation/text.es.txt
```

The new stage owns its candidates and review records. A proposed layout is:

```text
postprocess/
  iterations/
    000/
      candidate.txt
      review.json
    001/
      candidate.txt
      review.json
  latest.txt

local/source.txt
```

`latest.txt` is the postprocess stage artifact recorded in the manifest. The
local handoff copies the latest candidate to `local/source.txt`.

The manifest gains a `postprocess` stage. Its terminal states distinguish a
successful review (`complete`) from an exhausted review bound (`needs_review`)
and an operational failure (`failed`). A `needs_review` stage is resumable and
is not treated as an ASR or translation failure.

## Post-processing data flow

1. Read `translation/segments.es.json` in source order.
2. Normalize only deterministic formatting before model calls; retain all
   translated content.
3. Plan larger windows. Each window contains left context, a center range to
   rewrite, and right context. The center ranges cover the episode exactly
   once; overlap is never emitted twice.
4. Prompt Gemma4 to return only clean Spanish prose for the center range.
5. Concatenate center outputs in order into `candidate.txt`.
6. Run the read-only reviewer over the largest practical episode context.
7. If findings identify affected windows, regenerate only those windows using
   the review instructions and create the next iteration.
8. If the reviewer passes, mark the stage `complete`.
9. If the configured iteration bound is reached, preserve the latest candidate,
   mark the stage `needs_review`, and still update `local/source.txt`.

The postprocessor prompt explicitly identifies the task as preparing natural
Spanish narration for TTS, not writing subtitles or performing literal
segment-by-segment translation. It must:

- preserve all spoken meaning;
- avoid summarizing, inventing, or adding explanations;
- repair sentence fragments at chunk boundaries;
- smooth awkward Spanish and obvious translation artifacts;
- use natural paragraph breaks;
- remove timestamps, labels, metadata, and music/SFX markers;
- return only the requested Spanish prose.

The reviewer is read-only. It returns structured findings rather than revised
text. Each finding identifies affected window(s), severity, category, and a
specific regeneration instruction. The reviewer checks omissions, inventions,
meaning changes, broken Spanish, remaining chunk artifacts, and TTS-hostile
formatting.

## Review bounds and resumability

The following behavior is configurable:

- postprocessor center-window size;
- postprocessor context/overlap bound;
- reviewer context bound;
- maximum review/regeneration iterations, defaulting to three.

Every iteration persists its candidate and reviewer report before any later
iteration begins. A resumed `--stage postprocess` run:

- reuses completed windows and the latest candidate;
- starts from the persisted review findings;
- regenerates only flagged windows;
- does not rerun ASR or translation;
- can continue a `needs_review` job when the configured maximum is increased.

A clean reviewer result changes the stage to `complete`. A persistent
`needs_review` result leaves the latest candidate usable while making the
remaining findings explicit in the review artifact.

## Runtime and configuration

Post-processing and review use the existing persistent Ollama service, but a
separate model setting:

```text
SL_OLLAMA_POSTPROCESS_MODEL=gemma4:e2b
```

Compose model initialization must ensure this model is present in the existing
`ollama-data` volume. Translation, post-processing, and review remain
sequential so only one Ollama model needs to occupy VRAM at a time. Granite's
llama-server is already stopped before post-processing starts.

The canonical `.env` file exposes the postprocessor model and the context and
review bounds. Defaults favor the largest context accepted by the configured
model while keeping a bounded center range for reliable merging. The review
iteration default is three.

The local CLI accepts `--stage postprocess` in addition to the existing stages.
`--stage all` runs post-processing after successful translation. A completed
translation remains independently resumable.

## Error handling

- Raw ASR and translation artifacts are never overwritten.
- A model, transport, or window-generation error marks post-processing failed
  and preserves the latest successful candidate.
- A malformed reviewer response is a reviewer failure, not content to apply.
- A candidate is promoted only after all windows in its iteration succeed.
- Existing `local/source.txt` is not replaced by a failed postprocess attempt.
- Review exhaustion is represented as `needs_review`, not `failed`.
- All iteration files and reports remain available for diagnosis and resume.

## Testing

Automated tests do not download models and do not require live Ollama. They
cover:

- window planning, overlap, and center-only merging;
- TTS prompt construction and output normalization;
- reviewer response parsing and validation;
- targeted regeneration from reviewer findings;
- iteration limits and `needs_review` resumption;
- manifest status and artifact integrity;
- preservation of ASR and translation artifacts;
- CLI stage dispatch and local handoff behavior.

The real benchmark is separate from the test suite. It uses one existing pilot
job with completed `asr` and `translation` stages, invokes only post-processing,
and records:

- total post-processing wall time and RTF;
- model-call and review-iteration counts;
- CPU, GPU, and VRAM use;
- candidate output size and paragraph structure;
- reviewer findings and final review status.

The benchmark result determines whether `gemma4:e2b` is sufficient or whether a
larger model should be evaluated later. No ASR or translation work is repeated
for this benchmark.

## Acceptance criteria

The implementation is ready when:

1. `--stage all` produces a clean Spanish `local/source.txt` after translation.
2. The final text is not split at every 60-second boundary.
3. Raw translation and ASR artifacts remain unchanged.
4. Reviewer findings can trigger targeted regeneration.
5. A `needs_review` job resumes without rerunning earlier stages.
6. The review loop stops at its configured bound and preserves all artifacts.
7. Tests pass without live models, and the pilot benchmark reports measured
   RTF and resource usage for `gemma4:e2b`.
