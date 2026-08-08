from scripts.submit_podcast import job_id_from_output


def test_job_id_from_feed_output_uses_last_nonempty_line():
    assert job_id_from_output("Downloading...\nEpisode title\njob-123\n") == "job-123"
