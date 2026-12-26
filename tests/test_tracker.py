from haxdetector.models import ObjectDetection, TrackerConfig
from haxdetector.tracker import ByteTracker


def _det(
    ts: float,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    conf: float = 0.8,
    label: str = "person",
    frame_width: int = 1000,
    frame_height: int = 600,
) -> ObjectDetection:
    return ObjectDetection(
        timestamp_seconds=ts,
        label=label,
        confidence=conf,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        frame_width=frame_width,
        frame_height=frame_height,
    )


def test_consistent_high_conf_box_keeps_same_track_id() -> None:
    tracker = ByteTracker(TrackerConfig())
    ids = []
    for i in range(4):
        out = tracker.update([_det(i * 0.5, 100 + i * 25, 100, 180 + i * 25, 260, 0.8)], i * 0.5)
        assert len(out) == 1
        assert out[0].track_id is not None
        ids.append(out[0].track_id)
    assert len(set(ids)) == 1


def test_low_conf_recovers_active_track_and_does_not_start_new() -> None:
    tracker = ByteTracker(TrackerConfig())
    assert tracker.update([_det(0.0, 400, 100, 480, 260, 0.25)], 0.0) == ()
    first = tracker.update([_det(0.5, 100, 100, 180, 260, 0.80)], 0.5)
    assert len(first) == 1
    tid = first[0].track_id
    recovered = tracker.update([_det(1.0, 105, 100, 185, 260, 0.25)], 1.0)
    assert len(recovered) == 1
    assert recovered[0].track_id == tid


def test_oscillating_box_dropped_by_net_displacement() -> None:
    tracker = ByteTracker(TrackerConfig(min_track_hits=3, min_net_displacement_ratio=0.05))
    collected = []
    for i, x1 in enumerate([200, 210, 200, 210]):
        collected.extend(tracker.update([_det(i * 0.5, x1, 100, x1 + 80, 260, 0.8)], i * 0.5))
    assert tracker.filter_confirmed(collected) == ()


def test_short_glitch_dropped_and_moving_track_passes() -> None:
    tracker = ByteTracker(TrackerConfig(min_track_hits=3, min_net_displacement_ratio=0.05))
    glitch = list(tracker.update([_det(0.0, 100, 100, 180, 260, 0.8)], 0.0))
    glitch.extend(tracker.update([_det(0.5, 110, 100, 190, 260, 0.8)], 0.5))
    assert tracker.filter_confirmed(glitch) == ()

    moving = []
    for i in range(3):
        moving.extend(tracker.update([_det(1.0 + i * 0.5, 500 + i * 35, 100, 580 + i * 35, 260, 0.8)], 1.0 + i * 0.5))
    confirmed = tracker.filter_confirmed(moving)
    assert len(confirmed) == 3
    assert len({d.track_id for d in confirmed}) == 1
