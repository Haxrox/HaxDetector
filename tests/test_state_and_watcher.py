import logging
from pathlib import Path
from threading import Barrier, Lock

from haxdetector.models import DetectorConfig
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
                "https://example.test/no-motion",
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
    source = input_root / "Camera" / "2026-07-19" / "Camera-00-00-00.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"completed video")
    motion_root = tmp_path / "motion"
    state = StateStore(tmp_path / "state.sqlite3")
    calls = []

    monkeypatch.setattr(watcher_module, "probe_video", lambda *_args: 60.0)
    monkeypatch.setattr(
        watcher_module,
        "process_video",
        lambda *_args: calls.append(_args[2]) or (),
    )
    watcher = DirectoryWatcher(
        input_root,
        motion_root,
        state,
        DetectorConfig(),
        "https://example.test/motion",
        "https://example.test/no-motion",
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

    input_root = tmp_path / "Camera"
    recordings = (
        input_root / "2026-07-20" / "Camera-09-00-00.mp4",
        input_root / "2026-07-19" / "Camera-10-00-00.mp4",
        input_root / "2026-07-19" / "Camera-08-00-00.mp4",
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
        lambda *args: calls.append(args[2]) or (),
    )
    watcher = DirectoryWatcher(
        input_root,
        tmp_path / "Motion",
        state,
        DetectorConfig(),
        "https://example.test/motion",
        "https://example.test/no-motion",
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


def test_watcher_routes_multiple_camera_roots_to_named_output_folders(
    tmp_path, monkeypatch
):
    import haxdetector.watcher as watcher_module

    input_parent = tmp_path / "Arlo"
    front_door = input_parent / "Front Door"
    garage = input_parent / "Garage"
    source_files = []
    for camera_root in (front_door, garage):
        for index in range(2):
            source = (
                camera_root
                / "2026-07-19"
                / f"{camera_root.name}-{index}.mp4"
            )
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"completed video")
            source_files.append(source)

    motion_root = input_parent / "Motion"
    state = StateStore(tmp_path / "state.sqlite3")
    calls = []
    start_together = Barrier(2)
    active_lock = Lock()
    active_by_root = {}
    max_active_by_root = {}

    monkeypatch.setattr(watcher_module, "probe_video", lambda *_args: 60.0)

    def fake_process(*args):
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
        (front_door, garage),
        motion_root,
        state,
        DetectorConfig(),
        "https://example.test/motion",
        "https://example.test/no-motion",
        stable_seconds=0,
        stable_observations=1,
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
            for input_root in (front_door, garage)
            for source in source_files
            if source.is_relative_to(input_root)
        }
        assert max_active_by_root == {
            front_door.resolve(): 1,
            garage.resolve(): 1,
        }
    finally:
        state.close()

