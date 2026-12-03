import logging
from pathlib import Path

import cv2

from haxdetector.media import probe_video
from haxdetector.models import (
    DetectorConfig,
    MotionEvent,
    MotionWindow,
    ObjectDetection,
    VideoAnalysis,
)
from haxdetector.object_detector import YoloXDetector

logger = logging.getLogger(__name__)


def _foreground_ratio(mask, min_component_area: int) -> float:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return 0.0

    area = sum(
        int(stats[index, cv2.CC_STAT_AREA])
        for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_component_area
    )
    return area / float(mask.shape[0] * mask.shape[1])


def events_from_scores(
    samples: list[tuple[float, float]],
    config: DetectorConfig,
) -> tuple[MotionEvent, ...]:
    events: list[MotionEvent] = []
    candidate_start: float | None = None
    candidate_last: float | None = None
    candidate_count = 0
    candidate_peak = 0.0
    active_start: float | None = None
    active_last: float | None = None
    active_peak = 0.0

    def finish_active() -> None:
        nonlocal active_start, active_last, active_peak
        if active_start is not None and active_last is not None:
            events.append(MotionEvent(active_start, active_last, active_peak))
        active_start = None
        active_last = None
        active_peak = 0.0

    for timestamp, score in samples:
        is_motion = score >= config.motion_threshold

        if active_start is not None:
            if is_motion:
                if (
                    active_last is not None
                    and timestamp - active_last > config.event_gap_seconds
                ):
                    finish_active()
                else:
                    active_last = timestamp
                    active_peak = max(active_peak, score)
                    continue
            elif (
                active_last is not None
                and timestamp - active_last > config.event_gap_seconds
            ):
                finish_active()

        if not is_motion:
            if (
                candidate_last is not None
                and timestamp - candidate_last > config.event_gap_seconds
            ):
                candidate_start = None
                candidate_last = None
                candidate_count = 0
                candidate_peak = 0.0
            continue

        if (
            candidate_last is None
            or timestamp - candidate_last > config.event_gap_seconds
        ):
            candidate_start = timestamp
            candidate_count = 0
            candidate_peak = 0.0

        candidate_last = timestamp
        candidate_count += 1
        candidate_peak = max(candidate_peak, score)

        if candidate_count >= config.min_motion_samples:
            active_start = candidate_start
            active_last = candidate_last
            active_peak = candidate_peak
            candidate_start = None
            candidate_last = None
            candidate_count = 0
            candidate_peak = 0.0

    if active_start is not None:
        finish_active()
    elif candidate_count >= config.min_motion_samples and candidate_start is not None:
        events.append(
            MotionEvent(candidate_start, candidate_last or candidate_start, candidate_peak)
        )

    return tuple(events)


def merge_padded_windows(
    events: tuple[MotionEvent, ...],
    duration_seconds: float,
    pre_roll_seconds: float = 60.0,
    post_roll_seconds: float = 60.0,
) -> tuple[MotionWindow, ...]:
    if duration_seconds < 0:
        raise ValueError("duration_seconds cannot be negative")
    if pre_roll_seconds < 0 or post_roll_seconds < 0:
        raise ValueError("pre/post-roll cannot be negative")

    windows: list[MotionWindow] = []
    for event in sorted(events, key=lambda item: item.start_seconds):
        clip_start = max(0.0, event.start_seconds - pre_roll_seconds)
        clip_end = min(duration_seconds, event.end_seconds + post_roll_seconds)
        missing_pre = event.start_seconds < pre_roll_seconds
        missing_post = duration_seconds - event.end_seconds < post_roll_seconds

        if windows and clip_start <= windows[-1].clip_end_seconds:
            previous = windows[-1]
            windows[-1] = MotionWindow(
                clip_start_seconds=previous.clip_start_seconds,
                clip_end_seconds=max(previous.clip_end_seconds, clip_end),
                event_start_seconds=previous.event_start_seconds,
                event_end_seconds=max(previous.event_end_seconds, event.end_seconds),
                peak_score=max(previous.peak_score, event.peak_score),
                event_count=previous.event_count + 1,
                missing_pre_roll=previous.missing_pre_roll,
                missing_post_roll=missing_post,
            )
        else:
            windows.append(
                MotionWindow(
                    clip_start_seconds=clip_start,
                    clip_end_seconds=clip_end,
                    event_start_seconds=event.start_seconds,
                    event_end_seconds=event.end_seconds,
                    peak_score=event.peak_score,
                    event_count=1,
                    missing_pre_roll=missing_pre,
                    missing_post_roll=missing_post,
                )
            )
    return tuple(windows)


def analyze_video(
    path: Path,
    config: DetectorConfig,
    ffprobe: str = "ffprobe",
    object_detector: YoloXDetector | None = None,
    object_sample_fps: float = 2.0,
    object_confidence_threshold: float | None = None,
) -> VideoAnalysis:
    path = Path(path)
    if object_detector is not None and object_sample_fps <= 0:
        raise ValueError("object_sample_fps must be greater than zero")
    if object_confidence_threshold is not None and not (
        0 < object_confidence_threshold < 1
    ):
        raise ValueError("object_confidence_threshold must be between zero and one")
    duration = probe_video(path, ffprobe)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=config.history,
        varThreshold=config.variance_threshold,
        detectShadows=False,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sample_interval = 1.0 / config.sample_fps
    next_sample = 0.0
    next_object_sample = 0.0
    frame_index = 0
    previous_timestamp = -1.0
    samples: list[tuple[float, float]] = []
    object_detections: list[ObjectDetection] = []
    max_score = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            reported_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = reported_ms / 1000.0
            if timestamp <= previous_timestamp:
                fps = capture.get(cv2.CAP_PROP_FPS)
                timestamp = frame_index / fps if fps > 0 else previous_timestamp + sample_interval
            previous_timestamp = timestamp

            if timestamp + 1e-6 < next_sample:
                frame_index += 1
                continue
            while next_sample <= timestamp:
                next_sample += sample_interval

            original_frame = frame
            height, width = frame.shape[:2]
            if width > config.resize_width:
                resized_height = max(1, round(height * config.resize_width / width))
                frame = cv2.resize(
                    frame,
                    (config.resize_width, resized_height),
                    interpolation=cv2.INTER_AREA,
                )

            mask = subtractor.apply(frame)
            if timestamp >= config.warmup_seconds:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                min_area = max(
                    1,
                    round(mask.shape[0] * mask.shape[1] * config.min_component_ratio),
                )
                score = _foreground_ratio(mask, min_area)
                samples.append((timestamp, score))
                max_score = max(max_score, score)
                if (
                    object_detector is not None
                    and score >= config.motion_threshold
                    and timestamp >= next_object_sample
                ):
                    object_detections.extend(
                        object_detector.detect(
                            original_frame,
                            timestamp,
                            object_confidence_threshold,
                        )
                    )
                    next_object_sample = timestamp + 1.0 / object_sample_fps
            frame_index += 1
    finally:
        capture.release()

    events = events_from_scores(samples, config)
    logger.info(
        "Analyzed %s: duration=%.2fs, max_motion_score=%.5f, events=%d",
        path,
        duration,
        max_score,
        len(events),
    )
    return VideoAnalysis(
        duration,
        max_score,
        events,
        tuple(object_detections),
    )

