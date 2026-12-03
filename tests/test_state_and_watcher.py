import logging
from pathlib import Path
from threading import Barrier, Lock

from haxdetector.models import DetectorConfig, InputDirectory
from haxdetector.state import StateStore
from haxdetector.watcher import DirectoryWatcher, StabilityTracker


def test_stability_tracker_waits_for_stable_observations(tmp_path):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    tracker = StabilityTracker(stable_seconds=5, observations=2)

    assert not tracker.observe(source, now=10)
    assert not tracker.observe(source, now=14)
    assert tracker.observe(source, now=15)

    source.write_bytes(b"changed")
    assert not tracker.observe(source, now=16)


def test_state_store_records_completed_fingerprint(tmp_path):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    state = StateStore(tmp_path / "state.sqlite3")
    fingerprint = state.fingerprint(source)

    assert not state.is_complete(source, fingerprint)
    state.mark_processing(source, fingerprint)
    state.mark_complete(source, fingerprint)
    assert state.is_complete(source, fingerprint)
    state.close()


def test_failed_input_uses_retry_backoff(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    state = StateStore(tmp_path / "state.sqlite3")
    fingerprint = state.fingerprint(source)

    state.mark_processing(source, fingerprint)
    state.mark_failed(source, fingerprint, "not finalized")

    assert not state.should_retry(source, fingerprint, now=0)
    assert state.should_retry(source, fingerprint, now=10**12)
    state.close()


def test_watcher_rejects_output_inside_input(tmp_path):
    input_root = tmp_path / "input"
    input_root.mkdir()
    motion_root = input_root / "motion"
    state = StateStore(tmp_path / "state.sqlite3")
    try:
        try:
            DirectoryWatcher(
                input_root,
                motion_root,
                state,
                DetectorConfig(),
                "https://example.test/motion",
            )
        except ValueError as error:
            assert "must not be inside its input directory" in str(error)
        else:
            raise AssertionError("Expected output/input overlap to be rejected")
    finally:
        state.close()


def test_watcher_processes_input_once_across_rescans(tmp_path, monkeypatch, caplog):
    import haxdetector.watcher as watcher_module

    input_root = tmp_path / "input"
    source = input_root / "Source" / "2026-07-19" / "clip-00-00-00.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"completed video")
    motion_root = tmp_path / "motion"
    state = StateStore(tmp_path / "state.sqlite3")
    calls = []

    monkeypatch.setattr(watcher_module, "probe_video", lambda *_args: 60.0)
    monkeypatch.setattr(
        watcher_module,
        "process_video",
        lambda *_args, **_kwargs: calls.append(_args[2]) or (),
    )
    watcher = DirectoryWatcher(
        input_root,
        motion_root,
        state,
        DetectorConfig(),
        "https://example.test/motion",
        stable_seconds=0,
        stable_observations=1,
    )
    try:
        with caplog.at_level(logging.INFO, logger="haxdetector.watcher"):
            assert watcher.scan_once(force_ready=True) == 1
        assert watcher.scan_once(force_ready=True) == 0
        assert calls == [source.resolve()]
        assert f"Processing video {source.resolve()}" in caplog.text
    finally:
        state.close()


def test_watcher_processes_files_oldest_first_within_a_directory(
    tmp_path, monkeypatch
):
    import haxdetector.watcher as watcher_module

    input_root = tmp_path / "Input"
    recordings = (
        input_root / "2026-07-20" / "clip-09-00-00.mp4",
        input_root / "2026-07-19" / "clip-10-00-00.mp4",
        input_root / "2026-07-19" / "clip-08-00-00.mp4",
    )
    for source in recordings:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"completed video")

    calls = []
    state = StateStore(tmp_path / "state.sqlite3")
    monkeypatch.setattr(watcher_module, "probe_video", lambda *_args: 60.0)
    monkeypatch.setattr(
        watcher_module,
        "process_video",
        lambda *args, **_kwargs: calls.append(args[2]) or (),
    )
    watcher = DirectoryWatcher(
        input_root,
        tmp_path / "Motion",
        state,
        DetectorConfig(),
        "https://example.test/motion",
        stable_seconds=0,
        stable_observations=1,
    )
    try:
        assert watcher.scan_once(force_ready=True) == 3
        assert calls == [
            source.resolve()
            for source in (recordings[2], recordings[1], recordings[0])
        ]
    finally:
        state.close()


def test_watcher_routes_multiple_input_roots_to_named_output_folders(
    tmp_path, monkeypatch
):
    import haxdetector.watcher as watcher_module

    input_parent = tmp_path / "Inputs"
    source_one = input_parent / "Source One"
    source_two = input_parent / "Source Two"
    source_files = []
    for input_root in (source_one, source_two):
        for index in range(2):
            source = (
                input_root
                / "2026-07-19"
                / f"clip-{index}.mp4"
            )
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"completed video")
            source_files.append(source)

    motion_root = input_parent / "Motion"
    state = StateStore(tmp_path / "state.sqlite3")
    calls = []
    forwarded = []
    start_together = Barrier(2)
    active_lock = Lock()
    active_by_root = {}
    max_active_by_root = {}

    monkeypatch.setattr(watcher_module, "probe_video", lambda *_args: 60.0)

    def fake_process(*args, **kwargs):
        input_root = args[0]
        with active_lock:
            active_by_root[input_root] = active_by_root.get(input_root, 0) + 1
            max_active_by_root[input_root] = max(
                max_active_by_root.get(input_root, 0),
                active_by_root[input_root],
            )
        try:
            start_together.wait(timeout=3)
            calls.append(args)
            forwarded.append(kwargs)
            return ()
        finally:
            with active_lock:
                active_by_root[input_root] -= 1

    monkeypatch.setattr(
        watcher_module,
        "process_video",
        fake_process,
    )
    watcher = DirectoryWatcher(
        (
            InputDirectory(
                source_one,
                webhook_url="https://example.test/source-one",
                motion_threshold=0.01,
                object_confidence_threshold=0.91,
            ),
            InputDirectory(
                source_two,
                motion_threshold=0.02,
                object_confidence_threshold=0.84,
            ),
        ),
        motion_root,
        state,
        DetectorConfig(),
        "https://example.test/motion",
        stable_seconds=0,
        stable_observations=1,
        discord_user_id="123456789012345678",
    )
    try:
        assert watcher.scan_once(force_ready=True) == 4
        assert {
            (call[0], call[1], call[2]) for call in calls
        } == {
            (
                input_root.resolve(),
                motion_root / input_root.name,
                source.resolve(),
            )
            for input_root in (source_one, source_two)
            for source in source_files
            if source.is_relative_to(input_root)
        }
        assert max_active_by_root == {
            source_one.resolve(): 1,
            source_two.resolve(): 1,
        }
        assert {
            (
                kwargs["input_webhook_url"],
                kwargs["object_confidence_threshold"],
                kwargs["discord_user_id"],
            )
            for kwargs in forwarded
        } == {
            ("https://example.test/source-one", 0.91, "123456789012345678"),
            (None, 0.84, "123456789012345678"),
        }
        assert {
            args[0]: args[3].motion_threshold for args in calls
        } == {
            source_one.resolve(): 0.01,
            source_two.resolve(): 0.02,
        }
    finally:
        state.close()

