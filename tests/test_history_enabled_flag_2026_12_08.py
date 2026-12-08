"""Regression test for a bug found 2026-12-08: `record_submission` ignored the
`ATLASCLOUD_HISTORY_ENABLED` flag and always downloaded input reference assets
(images/videos/audios) via a blocking `urlopen`, even when local history was
disabled. On a slow connection this stalled node execution for several minutes
per job, even though the actual AtlasCloud generation had already completed.

`record_submission` must now be a full no-op (no input-asset download, no run
file written) when history is disabled, matching every other `record_*` method.
"""

from atlascloud_comfyui.history.local_history import LocalHistoryRecorder


def test_record_submission_is_noop_when_history_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLASCLOUD_HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("ATLASCLOUD_HISTORY_ENABLED", "0")

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("record_submission must not download input assets when history is disabled")

    monkeypatch.setattr(LocalHistoryRecorder, "_download_input_assets", _fail_if_called)
    monkeypatch.setattr(LocalHistoryRecorder, "_write_prompt_file", _fail_if_called)

    recorder = LocalHistoryRecorder.from_env()
    recorder.record_submission(
        prediction_id="pred-disabled",
        request_kind="video",
        payload={"reference_videos": ["https://example.invalid/should-not-be-fetched.mp4"]},
    )

    run_path = tmp_path / "history" / "runs" / "pred-disabled.json"
    assert not run_path.exists()


def test_record_submission_still_runs_when_history_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLASCLOUD_HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setenv("ATLASCLOUD_HISTORY_ENABLED", "1")

    recorder = LocalHistoryRecorder.from_env()
    recorder.record_submission(
        prediction_id="pred-enabled",
        request_kind="video",
        payload={},
    )

    run_path = tmp_path / "history" / "runs" / "pred-enabled.json"
    assert run_path.exists()
