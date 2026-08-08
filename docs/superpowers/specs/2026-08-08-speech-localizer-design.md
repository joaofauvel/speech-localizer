# Speech Localizer Design

## Goal

Build a small, reusable pipeline for turning an English audio file into Spanish-only audiobook audio:

1. Download or provide an audio file locally.
2. Run Granite Speech ASR on a temporary RunPod GPU pod.
3. Translate the transcript with TranslateGemma on the same pod.
4. Download the Spanish text/segment artifacts.
5. Run the already-installed local Kokoro and Abogen tools.

The first milestone processes one episode. The interfaces must also support processing a completed podcast feed in batch later.

## Scope

### In scope

- One public Git repository: `speech-localizer`.
- One Docker image containing the remote ASR and translation worker.
- Thin local shell commands for starting, inspecting, stopping, and connecting to a RunPod pod.
- Local RSS/feed downloading as an optional input helper.
- Uploading a job to the pod and downloading its artifacts with `runpodctl`.
- Resumable ASR and translation stages using a filesystem manifest.
- Spanish-only output; original music and sound effects do not need to be preserved.
- Local handoff to the user’s existing Kokoro and Abogen installation.

### Out of scope

- Web UI, database, hosted queue, or always-on service.
- Audio mixing or alignment with the original recording.
- Long-term cloud storage of source or generated media.
- Installing or managing Kokoro/Abogen.
- Publishing translated audio.

## Architecture

A single GPU worker image runs Granite Speech and TranslateGemma sequentially. Keeping both stages in one image makes pod lifecycle and file transfer simple; sequential loading avoids requiring both models in GPU memory at once.

The local machine is the source of truth for job inputs and final outputs. The RunPod pod is disposable compute. A local wrapper stores the active pod ID in ignored state, calls `runpodctl` for lifecycle and transfers, and exposes a small job-oriented interface.

```text
RSS or local audio
        |
        v
local job directory
        |
        | upload
        v
RunPod worker: normalize -> Granite Speech -> TranslateGemma
        |
        | download
        v
Spanish transcript/text -> local Kokoro -> existing Abogen workflow
```

## Job artifacts

Each job is a directory identified by a stable job ID:

```text
jobs/<job-id>/
  source/
  asr/transcript.json
  translation/segments.es.json
  translation/text.es.txt
  manifest.json
  logs/
```

`manifest.json` records input metadata, model/config identifiers, completed stages, and errors. Stage outputs are written atomically so an interrupted job can resume without repeating completed work.

The translation output preserves segment IDs and ordering. The worker validates that no segment is missing, duplicated, or unexpectedly added before marking translation complete.

## User interface

The initial command surface stays intentionally small:

```text
sl pod start
sl pod status
sl pod stop
sl pod ssh
sl feed download <rss-url>
sl job submit <audio-file>
sl job run <job-id>
sl job pull <job-id>
sl local synth <job-id>
```

The exact executable name and implementation language may be chosen during planning, but commands should remain thin wrappers around Docker, `runpodctl`, and the worker entrypoint.

`pod stop` leaves the pod available to restart. Deletion is a separate explicit operation. Before stopping or deleting, the user can pull job artifacts to local storage.

## Public-repository boundaries

The repository and Docker image may be public. They must never contain:

- RunPod, Hugging Face, or other credentials.
- Podcast audio or generated audiobook files.
- Transcripts, translations, model weights, or local caches.
- User-specific pod IDs or machine paths.

Local job directories, state files, caches, and outputs are ignored by Git. Credentials are supplied through environment variables or the existing local CLI configuration. A documented example configuration contains placeholders only.

## Failure behavior and operations

- Model downloads and worker stages emit clear logs.
- A failed stage remains marked failed in the manifest and can be retried.
- Completed ASR output is reused when translation is retried.
- Translation validation prevents silently producing incomplete text.
- The worker exits nonzero on unrecoverable errors.
- The local wrapper reports the pod ID and the next recovery command on transfer or remote-command failures.
- No automatic cleanup removes user data; cleanup is explicit.

## Testing and acceptance

Automated tests cover the filesystem manifest, segment validation, RSS episode selection, and command construction with mocked `runpodctl` calls. A lightweight container smoke test uses fake model adapters so the worker can be tested without a GPU.

The pilot is accepted when one real episode can be:

1. Downloaded or supplied as a local file.
2. Processed remotely through ASR and translation.
3. Pulled locally with complete, ordered Spanish artifacts.
4. Passed to the existing local Kokoro/Abogen workflow to produce Spanish-only audiobook audio.
5. Resumed after an interrupted stage without rerunning completed stages.

Batch support is considered ready when the same job flow can iterate over feed episodes and skip jobs whose manifests already show successful completion.
