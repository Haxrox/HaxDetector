import logging
from pathlib import Path

import cv2
import numpy as np

from haxdetector.media import probe_video
from haxdetector.models import (
    DetectorConfig,
    MotionEvent,
    MotionRegion,
    MotionWindow,
    ObjectDetection,
    TrackerConfig,
    VideoAnalysis,
)
from haxdetector.object_detector import ObjectDetector
from haxdetector.tracker import ByteTracker

logger = logging.getLogger(__name__)

# Prevent OpenCV from spawning 48 threads across both Xeon sockets
cv2.setNumThreads(1)


def _apply_ignore_zones(
    mask: np.ndarray,
    ignore_zones: tuple[tuple[float, float, float, float], ...],
) -> None:
    if not ignore_zones:
        return
    height, width = mask.shape[:2]
    for x1_norm, y1_norm, x2_norm, y2_norm in ignore_zones:
        x1 = max(0, min(width, round(x1_norm * width)))
        y1 = max(0, min(height, round(y1_norm * height)))
        x2 = max(x1, min(width, round(x2_norm * width)))
        y2 = max(y1, min(height, round(y2_norm * height)))
        mask[y1:y2, x1:x2] = 0


def _build_include_mask(
    height: int,
    width: int,
    include_zones: tuple[tuple[tuple[float, float], ...], ...],
) -> np.ndarray | None:
    if not include_zones:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in include_zones:
        pts = np.array(
            [
                [
                    max(0, min(width - 1, round(x * width))),
                    max(0, min(height - 1, round(y * height))),
                ]
                for x, y in polygon
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _point_in_include_zones(
    x_norm: float,
    y_norm: float,
    include_zones: tuple[tuple[tuple[float, float], ...], ...],
) -> bool:
    if not include_zones:
        return True
    point = (float(x_norm), float(y_norm))
    for polygon in include_zones:
        contour = np.array(polygon, dtype=np.float32)
        if cv2.pointPolygonTest(contour, point, False) >= 0:
            return True
    return False


def _box_motion_overlap(
    detection: ObjectDetection,
    mask: np.ndarray,
) -> float:
    mask_height, mask_width = mask.shape[:2]
    if detection.frame_width <= 0 or detection.frame_height <= 0:
        return 0.0
    x1 = max(0, min(mask_width - 1, int(detection.x1 * mask_width / detection.frame_width)))
    y1 = max(0, min(mask_height - 1, int(detection.y1 * mask_height / detection.frame_height)))
    x2 = max(x1 + 1, min(mask_width, round(detection.x2 * mask_width / detection.frame_width)))
    y2 = max(y1 + 1, min(mask_height, round(detection.y2 * mask_height / detection.frame_height)))
    box_mask = mask[y1:y2, x1:x2]
    if box_mask.size == 0:
        return 0.0
    return float(np.count_nonzero(box_mask)) / float(box_mask.size)


def _foreground_regions(
    mask: np.ndarray,
    min_component_area: int,
    timestamp_seconds: float,
    frame_width: int,
    frame_height: int,
) -> tuple[float, tuple[MotionRegion, ...]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return 0.0, ()

    components = [
        (int(stats[index, cv2.CC_STAT_AREA]), index)
        for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_component_area
    ]
    area = sum(component_area for component_area, _ in components)
    mask_height, mask_width = mask.shape[:2]
    regions = tuple(
        MotionRegion(
            timestamp_seconds=timestamp_seconds,
            x1=max(
                0,
                round(int(stats[index, cv2.CC_STAT_LEFT]) * frame_width / mask_width),
            ),
            y1=max(
                0,
                round(int(stats[index, cv2.CC_STAT_TOP]) * frame_height / mask_height),
            ),
            x2=min(
                frame_width,
                round(
                    (
                        int(stats[index, cv2.CC_STAT_LEFT])
                        + int(stats[index, cv2.CC_STAT_WIDTH])
                    )
                    * frame_width / mask_width
                ),
            ),
            y2=min(
                frame_height,
                round(
                    (
                        int(stats[index, cv2.CC_STAT_TOP])
                        + int(stats[index, cv2.CC_STAT_HEIGHT])
                    )
                    * frame_height / mask_height
                ),
            ),
            frame_width=frame_width,
            frame_height=frame_height,
        )
        for _, index in sorted(components, reverse=True)[:8]
    )
    return area / float(mask_height * mask_width), regions


def events_from_scores(
    samples: list[tuple[float, float]],
    config: DetectorConfig,
) -> tuple[MotionEvent, ...]:
    events: list[MotionEvent] = []
    candidate_start: float | None = None
    candidate_last: float | None = None
    candidate_count = 0
    candidate_peak = 0.0
    candidate_peak_ts = 0.0
    active_start: float | None = None
    active_last: float | None = None
    active_peak = 0.0
    active_peak_ts = 0.0

    def finish_active() -> None:
        nonlocal active_start, active_last, active_peak, active_peak_ts
        if active_start is not None and active_last is not None:
            events.append(
                MotionEvent(active_start, active_last, active_peak, active_peak_ts)
            )
        active_start = None
        active_last = None
        active_peak = 0.0
        active_peak_ts = 0.0

    for timestamp, score in samples:
        # Reject global auto-exposure / headlight / IR-cut spikes above max_motion_threshold
        is_motion = config.motion_threshold <= score <= config.max_motion_threshold

        if active_start is not None:
            if is_motion:
                if (
                    active_last is not None
                    and timestamp - active_last > config.event_gap_seconds
                ):
                    finish_active()
                else:
                    active_last = timestamp
                    if score > active_peak:
                        active_peak = score
                        active_peak_ts = timestamp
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
                candidate_peak_ts = 0.0
            continue

        if (
            candidate_last is None
            or timestamp - candidate_last > config.event_gap_seconds
        ):
            candidate_start = timestamp
            candidate_count = 0
            candidate_peak = 0.0
            candidate_peak_ts = timestamp

        candidate_last = timestamp
        candidate_count += 1
        if score > candidate_peak:
            candidate_peak = score
            candidate_peak_ts = timestamp

        if candidate_count >= config.min_motion_samples:
            active_start = candidate_start
            active_last = candidate_last
            active_peak = candidate_peak
            active_peak_ts = candidate_peak_ts
            candidate_start = None
            candidate_last = None
            candidate_count = 0
            candidate_peak = 0.0
            candidate_peak_ts = 0.0

    if active_start is not None:
        finish_active()
    elif candidate_count >= config.min_motion_samples and candidate_start is not None:
        events.append(
            MotionEvent(
                candidate_start,
                candidate_last or candidate_start,
                candidate_peak,
                candidate_peak_ts or candidate_start,
            )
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
        event_peak_ts = event.peak_timestamp_seconds or (
            (event.start_seconds + event.end_seconds) / 2.0
        )

        if windows and clip_start <= windows[-1].clip_end_seconds:
            previous = windows[-1]
            use_new_peak = event.peak_score > previous.peak_score
            windows[-1] = MotionWindow(
                clip_start_seconds=previous.clip_start_seconds,
                clip_end_seconds=max(previous.clip_end_seconds, clip_end),
                event_start_seconds=previous.event_start_seconds,
                event_end_seconds=max(previous.event_end_seconds, event.end_seconds),
                peak_score=max(previous.peak_score, event.peak_score),
                event_count=previous.event_count + 1,
                missing_pre_roll=previous.missing_pre_roll,
                missing_post_roll=missing_post,
                peak_timestamp_seconds=(
                    event_peak_ts if use_new_peak else previous.peak_timestamp_seconds
                ),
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
                    peak_timestamp_seconds=event_peak_ts,
                )
            )
    return tuple(windows)


def analyze_video(
    path: Path,
    config: DetectorConfig,
    ffprobe: str = "ffprobe",
    object_detector: ObjectDetector | None = None,
    object_sample_fps: float = 2.0,
    object_confidence_threshold: float | None = None,
    tracker_config: TrackerConfig | None = None,
) -> VideoAnalysis:
    path = Path(path)
    duration = probe_video(path, ffprobe)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=config.history,
        varThreshold=config.variance_threshold,
        detectShadows=config.ignore_shadows,
    )
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_size = max(3, config.close_kernel_size | 1)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_size, close_size)
    )
    blur_size = config.blur_kernel_size | 1 if config.blur_kernel_size > 1 else 0

    sample_interval = 1.0 / config.sample_fps
    next_sample = 0.0
    next_object_sample = 0.0
    consecutive_motion_hits = 0
    frame_index = 0
    previous_timestamp = -1.0
    samples: list[tuple[float, float]] = []
    object_detections: list[ObjectDetection] = []
    motion_regions: list[MotionRegion] = []
    max_score = 0.0
    include_mask: np.ndarray | None = None
    include_mask_shape: tuple[int, int] | None = None
    tracker = (
        ByteTracker(tracker_config)
        if tracker_config is not None and tracker_config.enabled
        else None
    )
    last_track_ts: float | None = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            reported_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = reported_ms / 1000.0
            if timestamp <= previous_timestamp:
                fps = capture.get(cv2.CAP_PROP_FPS)
                timestamp = (
                    frame_index / fps
                    if fps > 0
                    else previous_timestamp + sample_interval
                )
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

            if blur_size >= 3:
                frame = cv2.GaussianBlur(frame, (blur_size, blur_size), 0)

            mask = subtractor.apply(frame)
            if timestamp >= config.warmup_seconds:
                if config.ignore_shadows:
                    # MOG2 marks shadows as 127 and true foreground as 255
                    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

                if config.include_zones:
                    if include_mask is None or include_mask_shape != mask.shape[:2]:
                        include_mask_shape = mask.shape[:2]
                        include_mask = _build_include_mask(
                            include_mask_shape[0],
                            include_mask_shape[1],
                            config.include_zones,
                        )
                    if include_mask is not None:
                        mask = cv2.bitwise_and(mask, include_mask)
                _apply_ignore_zones(mask, config.ignore_zones)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

                min_area = max(
                    1,
                    round(mask.shape[0] * mask.shape[1] * config.min_component_ratio),
                )
                score, frame_regions = _foreground_regions(
                    mask,
                    min_area,
                    timestamp,
                    width,
                    height,
                )
                samples.append((timestamp, score))
                max_score = max(max_score, score)

                valid_motion = (
                    config.motion_threshold <= score <= config.max_motion_threshold
                )
                if valid_motion:
                    motion_regions.extend(frame_regions)
                consecutive_motion_hits = (
                    consecutive_motion_hits + 1 if valid_motion else 0
                )

                # Only run Stage 1 object detection once motion persists for >= 2 samples
                if (
                    object_detector is not None
                    and consecutive_motion_hits >= 2
                    and timestamp >= next_object_sample
                ):
                    if tracker is not None and tracker_config is not None:
                        if last_track_ts is not None and timestamp - last_track_ts > config.event_gap_seconds:
                            tracker.reset()
                        base_conf = (
                            object_confidence_threshold
                            if object_confidence_threshold is not None
                            else getattr(
                                object_detector,
                                "confidence_threshold",
                                tracker_config.track_high_thresh,
                            )
                        )
                        raw_detections = object_detector.detect(
                            original_frame,
                            timestamp,
                            min(tracker_config.track_low_thresh, base_conf),
                        )
                        last_track_ts = timestamp
                        raw_detections = tracker.update(raw_detections, timestamp)
                    else:
                        raw_detections = object_detector.detect(
                            original_frame,
                            timestamp,
                            object_confidence_threshold,
                        )
                    for detection in raw_detections:
                        if config.include_zones:
                            anchor_x = ((detection.x1 + detection.x2) / 2.0) / detection.frame_width
                            anchor_y = detection.y2 / detection.frame_height
                            if not _point_in_include_zones(
                                anchor_x,
                                anchor_y,
                                config.include_zones,
                            ):
                                continue
                        if (
                            config.min_object_motion_overlap > 0.0
                            and _box_motion_overlap(detection, mask)
                            < config.min_object_motion_overlap
                        ):
                            continue
                        object_detections.append(detection)
                    next_object_sample = timestamp + 1.0 / object_sample_fps
            frame_index += 1
    finally:
        capture.release()

    if tracker is not None:
        object_detections = list(tracker.filter_confirmed(object_detections))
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
        tuple(motion_regions),
    )
