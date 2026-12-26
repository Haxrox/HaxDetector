import logging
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
    global_zone = (0.0, 0.0, 0.1, 0.1)
    camera_zone = (0.2, 0.2, 0.3, 0.3)
    watcher = DirectoryWatcher(
        (
            InputDirectory(
                source_one,
                webhook_url="https://example.test/source-one",
                motion_threshold=0.01,
                object_confidence_threshold=0.91,
                object_classes=("person", "car"),
                ignore_zones=(camera_zone,),
            ),
            InputDirectory(
                source_two,
                motion_threshold=0.02,
                object_confidence_threshold=0.84,
            ),
        ),
        motion_root,
        state,
        DetectorConfig(ignore_zones=(global_zone,)),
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
                kwargs["object_classes"],
                kwargs["discord_user_id"],
            )
            for kwargs in forwarded
        } == {
            (
                "https://example.test/source-one",
                0.91,
                ("person", "car"),
                "123456789012345678",
            ),
            (None, 0.84, None, "123456789012345678"),
        }
        assert {
            args[0]: args[3].motion_threshold for args in calls
        } == {
            source_one.resolve(): 0.01,
            source_two.resolve(): 0.02,
        }
        assert {
            args[0]: args[3].ignore_zones for args in calls
        } == {
            source_one.resolve(): (global_zone, camera_zone),
            source_two.resolve(): (global_zone,),
        }
    finally:
        state.close()


def test_watcher_run_forever_rescans_while_other_camera_is_busy(tmp_path, monkeypatch):
    from threading import Event
    import haxdetector.watcher as watcher_module

    input_parent = tmp_path / "Inputs"
    cam_a = input_parent / "Cam A"
    cam_b = input_parent / "Cam B"
    cam_a.mkdir(parents=True)
    cam_b.mkdir(parents=True)
    slow_video = cam_a / "slow.mp4"
    slow_video.write_bytes(b"slow")
    fast_video_1 = cam_b / "fast-1.mp4"
    fast_video_1.write_bytes(b"fast1")

    release_cam_a = Event()
    stop_event = Event()
    seen = []
    lock = Lock()

    def fake_process(_root, _motion_root, source, *_args, **_kwargs):
        with lock:
            seen.append(source.name)
            if source.name == "fast-1.mp4":
                # Drop a brand-new recording into Cam B while Cam A is still blocked.
                (cam_b / "fast-2.mp4").write_bytes(b"fast2")
            elif source.name == "fast-2.mp4":
                release_cam_a.set()
                stop_event.set()
        if source.name == "slow.mp4":
            release_cam_a.wait(timeout=5)
        return ()

    monkeypatch.setattr(watcher_module, "process_video", fake_process)
    state = StateStore(tmp_path / "state.sqlite3")
    watcher = DirectoryWatcher(
        (cam_a, cam_b),
        input_parent / "Motion",
        state,
        DetectorConfig(),
        "https://example.test/motion",
        stable_seconds=0,
        stable_observations=1,
        poll_seconds=0.05,
    )
    try:
        watcher.run_forever(stop_event=stop_event)
        assert "fast-1.mp4" in seen
        assert "fast-2.mp4" in seen
        assert "slow.mp4" in seen
    finally:
        state.close()


def test_watcher_sends_discord_alert_for_unreadable_video(tmp_path, monkeypatch):
    from haxdetector.media import CorruptMediaError
    import haxdetector.watcher as watcher_module

    input_root = tmp_path / "input" / "Front Door"
    source = input_root / "2026-07-19" / "Front Door-01-02-03.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"corrupt")
    state = StateStore(tmp_path / "state.sqlite3")
    sent = []

    def fake_process(*_args, **_kwargs):
        raise CorruptMediaError(f"ffprobe failed on {source}: moov atom not found")

    monkeypatch.setattr(watcher_module, "process_video", fake_process)
    monkeypatch.setattr(
        watcher_module,
        "send_embed",
        lambda *args, **kwargs: sent.append((args, kwargs)),
    )
    watcher = DirectoryWatcher(
        InputDirectory(input_root, webhook_url="https://example.test/front-door"),
        tmp_path / "motion",
        state,
        DetectorConfig(),
        "https://example.test/default",
        stable_seconds=0,
        stable_observations=1,
    )
    try:
        assert watcher.scan_once(force_ready=True) == 1
        assert watcher.scan_once(force_ready=True) == 0
        assert len(sent) == 1
        args, kwargs = sent[0]
        assert args[0] == "https://example.test/front-door"
        assert args[1] == "Unreadable video skipped"
        fields = {name: value for name, value, _inline in args[2]}
        assert fields["Input clip"] == "Front Door/2026-07-19/Front Door-01-02-03.mp4"
        assert fields["Camera"] == "Front Door"
        assert fields["File size"] == "7.0 B"
        assert "moov atom not found" in fields["Reason"]
        assert kwargs.get("color") == 0xE67E22
    finally:
        state.close()


def test_watcher_still_skips_unreadable_video_if_discord_alert_fails(
    tmp_path, monkeypatch
):
    from haxdetector.media import CorruptMediaError
    import haxdetector.watcher as watcher_module

    input_root = tmp_path / "input" / "Garage"
    source = input_root / "2026-07-19" / "Garage-01-02-03.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"corrupt")
    state = StateStore(tmp_path / "state.sqlite3")

    monkeypatch.setattr(
        watcher_module,
        "process_video",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            CorruptMediaError("empty file")
        ),
    )
    monkeypatch.setattr(
        watcher_module,
        "send_embed",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("network down")),
    )
    watcher = DirectoryWatcher(
        input_root,
        tmp_path / "motion",
        state,
        DetectorConfig(),
        "https://example.test/default",
        stable_seconds=0,
        stable_observations=1,
    )
    try:
        assert watcher.scan_once(force_ready=True) == 1
        assert state.is_complete(source.resolve(), state.fingerprint(source.resolve()))
    finally:
        state.close()

