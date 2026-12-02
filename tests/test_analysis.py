from haxdetector.analysis import events_from_scores, merge_padded_windows
from haxdetector.models import DetectorConfig, MotionEvent


def test_events_require_confirmation_and_include_motion_interval():
    config = DetectorConfig(
        motion_threshold=0.1,
        min_motion_samples=2,
        event_gap_seconds=1.0,
    )

    events = events_from_scores(
        [
            (0.0, 0.0),
            (1.0, 0.2),
            (1.5, 0.3),
            (2.0, 0.0),
            (3.0, 0.0),
            (4.0, 0.0),
        ],
        config,
    )

    assert events == (MotionEvent(1.0, 1.5, 0.3),)


def test_events_split_after_quiet_gap():
    config = DetectorConfig(
        motion_threshold=0.1,
        min_motion_samples=1,
        event_gap_seconds=1.0,
    )

    events = events_from_scores(
        [(1.0, 0.2), (1.5, 0.0), (4.0, 0.25)],
        config,
    )

    assert events == (MotionEvent(1.0, 1.0, 0.2), MotionEvent(4.0, 4.0, 0.25))


def test_overlapping_padded_windows_merge():
    windows = merge_padded_windows(
        (
            MotionEvent(100.0, 110.0, 0.4),
            MotionEvent(200.0, 210.0, 0.7),
            MotionEvent(500.0, 510.0, 0.3),
        ),
        duration_seconds=1000.0,
    )

    assert len(windows) == 2
    assert windows[0].clip_start_seconds == 40.0
    assert windows[0].clip_end_seconds == 270.0
    assert windows[0].event_count == 2
    assert windows[0].peak_score == 0.7
    assert windows[1].clip_start_seconds == 440.0
    assert windows[1].clip_end_seconds == 570.0


def test_windows_report_missing_source_edge_padding():
    windows = merge_padded_windows(
        (MotionEvent(20.0, 80.0, 0.5),),
        duration_seconds=100.0,
    )

    assert windows[0].clip_start_seconds == 0.0
    assert windows[0].clip_end_seconds == 100.0
    assert windows[0].missing_pre_roll
    assert windows[0].missing_post_roll

