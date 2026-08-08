from speech_localizer.jobs import create_job
from speech_localizer.manifest import read_manifest, update_stage


def test_manifest_stage_update_is_resumable(tmp_path):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"audio")
    job_dir = create_job(tmp_path / "jobs", source, {"asr": "asr-id"})
    update_stage(job_dir, "asr", "complete", "asr/transcript.json")
    manifest = read_manifest(job_dir)
    assert manifest["stages"]["asr"]["status"] == "complete"
    assert manifest["stages"]["translation"]["status"] == "pending"
