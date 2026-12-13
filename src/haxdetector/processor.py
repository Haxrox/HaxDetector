import logging
import math
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from haxdetector.analysis import analyze_video, merge_padded_windows
from haxdetector.media import (
    extract_clip,
    format_event_timestamp,
    source_start_time,
)
from haxdetector.models import (
    DetectorConfig,
    MotionRegion,
    MotionWindow,
    ObjectDetection,
    VlmClassification,
    VlmConfig,
)
from haxdetector.object_detector import (
    ObjectDetector,
    SECURITY_CLASSES,
    draw_detections,
    draw_motion_regions,
    encode_jpeg,
    extract_frame,
)
from haxdetector.vlm import IMPORTANT_MOTION_TYPES, classify_motion_frame
from haxdetector.webhook import disk_usage_value, send_embed

logger = logging.getLogger(__name__)
DISCORD_CLIP_MAX_BYTES = 18 * 1024 * 1024
DISCORD_CLIP_MAX_SECONDS = 45.0


def _format_embed_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _window_keyframe_timestamp(
    window: MotionWindow,
    best_detection: ObjectDetection | None,
) -> float:
    if best_detection is not None:
        return best_detection.timestamp_seconds
    if window.peak_timestamp_seconds > 0.0:
        return window.peak_timestamp_seconds
    return (window.event_start_seconds + window.event_end_seconds) / 2.0


def _select_motion_regions(
    regions: tuple[MotionRegion, ...],
    start_seconds: float,
    end_seconds: float,
    max_regions: int = 120,
) -> tuple[MotionRegion, ...]:
    selected = tuple(
        region
        for region in regions
        if start_seconds <= region.timestamp_seconds <= end_seconds
    )
    if len(selected) <= max_regions:
        return selected
    stride = math.ceil(len(selected) / max_regions)
    return selected[::stride]


def _encode_discord_clip(
    directory: Path,
    source: Path,
    window: MotionWindow,
    duration_seconds: float,
    detections: tuple[ObjectDetection, ...],
    motion_regions: tuple[MotionRegion, ...],
    ffmpeg: str,
    object_sample_fps: float,
    target_timestamp_seconds: float | None = None,
) -> tuple[Path, float, int] | None:
    clip_bounds_start = max(0.0, window.event_start_seconds - 0.5)
    clip_bounds_end = min(duration_seconds, window.event_end_seconds + 0.5)
    maximum_duration = min(
        DISCORD_CLIP_MAX_SECONDS,
        max(0.0, clip_bounds_end - clip_bounds_start),
    )
    if maximum_duration <= 0.0:
        return None

    target_timestamp = (
        window.peak_timestamp_seconds
        if target_timestamp_seconds is None
        else target_timestamp_seconds
    )
    target_timestamp = min(
        max(target_timestamp, clip_bounds_start),
        clip_bounds_end,
    )

    def clip_interval(clip_duration: float) -> tuple[float, float]:
        clip_duration = min(clip_duration, maximum_duration)
        start = min(
            max(target_timestamp - clip_duration / 2, clip_bounds_start),
            clip_bounds_end - clip_duration,
        )
        return start, start + clip_duration

    def encode(path: Path, clip_duration: float, max_width: int, crf: int) -> int:
        clip_start, clip_end = clip_interval(clip_duration)
        clip_detections = tuple(
            detection
            for detection in detections
            if clip_start <= detection.timestamp_seconds <= clip_end
        )
        clip_regions = _select_motion_regions(
            motion_regions,
            clip_start,
            clip_end,
        )
        extract_clip(
            source,
            path,
            clip_start,
            clip_end,
            ffmpeg,
            clip_detections,
            max(1.0, 2.0 / object_sample_fps),
            clip_regions,
            min(1.0, max(0.25, clip_duration / max(1, len(clip_regions)))),
            max_width,
            crf,
        )
        return path.stat().st_size

    sample_duration = min(3.0, maximum_duration)
    sample_path = directory / "motion-sample.mp4"
    sample_size = encode(sample_path, sample_duration, 1280, 28)
    best_path: Path | None = None
    best_duration = 0.0
    best_size = 0
    if sample_size <= DISCORD_CLIP_MAX_BYTES:
        best_path = sample_path
        best_duration = sample_duration
        best_size = sample_size
        candidate_duration = min(
            maximum_duration,
            sample_duration * DISCORD_CLIP_MAX_BYTES * 0.96 / max(1, sample_size),
        )
    else:
        candidate_duration = max(
            0.25,
            sample_duration
            * DISCORD_CLIP_MAX_BYTES
            * 0.85
            / sample_size,
        )

    for attempt in range(5):
        if candidate_duration <= best_duration + 0.1:
            break
        candidate_duration = min(maximum_duration, candidate_duration)
        candidate_path = directory / f"motion-{attempt}.mp4"
        candidate_size = encode(candidate_path, candidate_duration, 1280, 28)
        if candidate_size <= DISCORD_CLIP_MAX_BYTES:
            best_path = candidate_path
            best_duration = min(candidate_duration, maximum_duration)
            best_size = candidate_size
            if best_duration >= maximum_duration:
                break
            expanded_duration = min(
                maximum_duration,
                candidate_duration
                * DISCORD_CLIP_MAX_BYTES
                * 0.96
                / max(1, candidate_size),
            )
            if expanded_duration <= candidate_duration + 0.25:
                break
            candidate_duration = expanded_duration
        else:
            candidate_duration = max(
                0.25,
                candidate_duration
                * DISCORD_CLIP_MAX_BYTES
                * 0.85
                / candidate_size,
            )

    if best_path is None:
        # A very noisy/high-resolution source can exceed the cap even for a short
        # sample. Re-encode a compact segment before giving up on the video.
        compact_path = directory / "motion-compact.mp4"
        compact_duration = min(1.0, maximum_duration)
        compact_size = encode(compact_path, compact_duration, 640, 34)
        if compact_size <= DISCORD_CLIP_MAX_BYTES:
            best_path = compact_path
            best_duration = compact_duration
            best_size = compact_size

    if best_path is None:
        return None
    return best_path, best_duration, best_size


def process_video(
    source_root: Path,
    motion_root: Path,
    source: Path,
    detector_config: DetectorConfig,
    default_webhook_url: str,
    pre_roll_seconds: float = 60.0,
    post_roll_seconds: float = 60.0,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    object_detector: ObjectDetector | None = None,
    object_sample_fps: float = 2.0,
    include_snapshot: bool = True,
    discord_user_id: str | None = None,
    input_webhook_url: str | None = None,
    object_confidence_threshold: float | None = None,
    object_classes: tuple[str, ...] | None = None,
    ignored_motion_types: tuple[str, ...] = (),
    vlm_config: VlmConfig | None = None,
) -> tuple[Path, ...]:
    if object_sample_fps <= 0:
        raise ValueError("object_sample_fps must be greater than zero")

    relative = source.resolve().relative_to(source_root.resolve())
    input_name = source_root.name
    input_clip_path = Path(input_name) / relative
    webhook_url = input_webhook_url or default_webhook_url
    source_start = source_start_time(source)
    analysis = analyze_video(
        source,
        detector_config,
        ffprobe,
        object_detector,
        object_sample_fps,
        object_confidence_threshold,
    )
    if not analysis.events:
        return ()

    motion_root.mkdir(parents=True, exist_ok=True)

    allowed_classes = set(object_classes) if object_classes is not None else SECURITY_CLASSES
    filtered_detections = tuple(
        detection
        for detection in analysis.object_detections
        if detection.label in allowed_classes
    )

    windows = merge_padded_windows(
        analysis.events,
        analysis.duration_seconds,
        pre_roll_seconds,
        post_roll_seconds,
    )
    output_dir = motion_root / relative.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    for index, window in enumerate(windows, start=1):
        event_detections = tuple(
            detection
            for detection in filtered_detections
            if window.event_start_seconds
            <= detection.timestamp_seconds
            <= window.event_end_seconds
        )
        best_detection = (
            max(event_detections, key=lambda detection: detection.confidence)
            if event_detections
            else None
        )

        confidence_by_label: dict[str, float] = {}
        for detection in event_detections:
            confidence_by_label[detection.label] = max(
                confidence_by_label.get(detection.label, 0.0),
                detection.confidence,
            )
        object_summary = (
            ", ".join(
                f"{label} ({confidence:.0%})"
                for label, confidence in sorted(
                    confidence_by_label.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            or "Unclassified motion (no object detected)"
        )

        # Stage 2: VLM classification on clean unannotated keyframe
        vlm_result: VlmClassification | None = None
        keyframe_ts = _window_keyframe_timestamp(window, best_detection)
        if vlm_config is not None and vlm_config.enabled:
            should_verify = (
                best_detection is not None or vlm_config.verify_unclassified_motion
            )
            if should_verify:
                clean_frame = extract_frame(source, keyframe_ts)
                vlm_result = classify_motion_frame(
                    clean_frame,
                    vlm_config,
                    stage1_hint=object_summary if best_detection is not None else None,
                )

        ignored_types = set(ignored_motion_types)
        if vlm_config is not None:
            ignored_types.update(vlm_config.ignored_motion_types)
        if vlm_result is not None and vlm_result.motion_type in ignored_types:
            logger.info(
                "Ignoring motion window for %s (type=%s is suppressed for this camera)",
                source,
                vlm_result.motion_type,
            )
            continue

        is_important_motion = (
            vlm_result is not None
            and vlm_result.confirmed
            and vlm_result.motion_type in IMPORTANT_MOTION_TYPES
        )
        is_unclassified = (
            vlm_result is None or vlm_result.motion_type == "unverified"
        )
        suppress_clip = (
            vlm_config is not None
            and vlm_config.suppress_false_positives
            and not is_important_motion
            and not is_unclassified
        )

        event_time = source_start + timedelta(seconds=window.event_start_seconds)
        event_end_time = source_start + timedelta(seconds=window.event_end_seconds)
        stamp = format_event_timestamp(event_time)
        destination = output_dir / (
            f"{source.stem}__motion-{stamp}-{index:02d}.mp4"
        )
        clip_motion_regions = tuple(
            region
            for region in analysis.motion_regions
            if window.clip_start_seconds
            <= region.timestamp_seconds
            <= window.clip_end_seconds
        )
        max_drawn_motion_regions = 120
        if len(clip_motion_regions) > max_drawn_motion_regions:
            stride = (
                len(clip_motion_regions) + max_drawn_motion_regions - 1
            ) // max_drawn_motion_regions
            clip_motion_regions = clip_motion_regions[::stride]
        if not suppress_clip and not destination.exists():
            clip_detections = tuple(
                detection
                for detection in filtered_detections
                if window.clip_start_seconds
                <= detection.timestamp_seconds
                <= window.clip_end_seconds
            )
            extract_clip(
                source,
                destination,
                window.clip_start_seconds,
                window.clip_end_seconds,
                ffmpeg,
                clip_detections,
                max(1.0, 2.0 / object_sample_fps),
                clip_motion_regions,
                min(
                    2.0,
                    max(
                        0.5,
                        (window.clip_end_seconds - window.clip_start_seconds)
                        / max(1, len(clip_motion_regions)),
                    ),
                ),
            )
        if not suppress_clip:
            output_paths.append(destination)
            output_clip_path = str(destination.relative_to(motion_root.parent))
        else:
            output_clip_path = "Clip saving suppressed for unconfirmed motion"

        event_motion_regions = tuple(
            region
            for region in analysis.motion_regions
            if window.event_start_seconds
            <= region.timestamp_seconds
            <= window.event_end_seconds
        )

        box_summary = (
            "; ".join(
                (
                    f"{detection.label} at +{detection.timestamp_seconds - window.clip_start_seconds:.1f}s: "
                    f"({detection.x1},{detection.y1})-({detection.x2},{detection.y2}), "
                    f"{detection.confidence:.0%}"
                )
                for detection in sorted(
                    event_detections,
                    key=lambda item: item.confidence,
                    reverse=True,
                )[:3]
            )
            or "No object box"
        )
        motion_box_summary = (
            "; ".join(
                (
                    f"motion at +{region.timestamp_seconds - window.clip_start_seconds:.1f}s: "
                    f"({region.x1},{region.y1})-({region.x2},{region.y2})"
                )
                for region in sorted(
                    event_motion_regions,
                    key=lambda item: item.timestamp_seconds,
                )[:3]
            )
            or "No motion region box"
        )
        if box_summary == "No object box":
            box_summary = motion_box_summary
        elif event_motion_regions:
            box_summary = f"{box_summary}; {motion_box_summary}"

        image_attachment: bytes | None = None
        if include_snapshot:
            snapshot = extract_frame(source, keyframe_ts)
            nearest_region_ts = min(
                event_motion_regions,
                key=lambda region: abs(region.timestamp_seconds - keyframe_ts),
                default=None,
            )
            snapshot_regions = (
                tuple(
                    region
                    for region in event_motion_regions
                    if region.timestamp_seconds == nearest_region_ts.timestamp_seconds
                )
                if nearest_region_ts is not None
                else ()
            )
            if best_detection is not None:
                snapshot = draw_detections(snapshot, (best_detection,))
            if snapshot_regions:
                snapshot = draw_motion_regions(snapshot, snapshot_regions)
            image_attachment = encode_jpeg(snapshot)

        padding_note = []
        if window.missing_pre_roll:
            padding_note.append("pre-roll is shorter than requested")
        if window.missing_post_roll:
            padding_note.append("post-roll is shorter than requested")
        note = "; ".join(padding_note) if padding_note else "Full event padding available"

        fields: list[tuple[str, str, bool]] = [
            ("Input clip", str(input_clip_path), False),
            ("Event start", _format_embed_timestamp(event_time), False),
            ("Event end", _format_embed_timestamp(event_end_time), False),
            ("Motion score", f"{window.peak_score:.5f}", True),
            ("Motion threshold", f"{detector_config.motion_threshold:.5f}", True),
        ]
        if vlm_result is not None:
            fields.append(
                ("Motion type", vlm_result.motion_type.replace("_", " ").title(), True)
            )
            fields.append(("AI summary", vlm_result.summary, False))
        else:
            fields.extend(
                [
                    ("Motion type", "Unverified", True),
                    ("AI summary", "VLM classification was not run for this event", False),
                ]
            )
        fields.extend(
            [
                ("Detected types", object_summary, False),
                ("Bounding boxes", box_summary, False),
                ("Merged events", str(window.event_count), True),
                ("Output clip", str(output_clip_path), False),
                ("Clip coverage", note, False),
                ("Disk usage", disk_usage_value(motion_root), False),
            ]
        )

        with tempfile.TemporaryDirectory(prefix="haxdetector-discord-") as temp_dir:
            video_attachment: Path | None = None
            try:
                clip_result = _encode_discord_clip(
                    Path(temp_dir),
                    source,
                    window,
                    analysis.duration_seconds,
                    filtered_detections,
                    analysis.motion_regions,
                    ffmpeg,
                    object_sample_fps,
                    keyframe_ts,
                )
                if clip_result is not None:
                    video_attachment, clip_duration, clip_size = clip_result
                    fields.append(
                        (
                            "Discord motion clip",
                            f"{clip_duration:.1f}s · {clip_size / (1024 * 1024):.1f} MiB",
                            True,
                        )
                    )
            except Exception as error:
                logger.warning(
                    "Could not prepare Discord motion clip for %s window %d: %s",
                    source,
                    index,
                    error,
                )
            if video_attachment is None:
                logger.error(
                    "Skipping Discord embed for %s window %d because no motion clip was available",
                    source,
                    index,
                )
                continue

            send_embed(
                webhook_url,
                "Motion detected" if is_important_motion else "Motion detected (unconfirmed)",
                fields,
                color=0xED4245 if is_important_motion else 0xF1C40F,
                image_attachment=image_attachment,
                video_attachment=video_attachment,
                mention_user_id=discord_user_id if is_important_motion else None,
            )
        if not is_important_motion:
            logger.info(
                "Sent Discord embed without a ping for %s window %d "
                "(type=%s; clip_saved=%s)",
                source,
                index,
                vlm_result.motion_type if vlm_result is not None else "unverified",
                not suppress_clip,
            )

    logger.info("Wrote %d motion clip(s) for %s", len(output_paths), source)
    return tuple(output_paths)
