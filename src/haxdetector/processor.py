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
    MotionPriority,
    MotionRegion,
    MotionWindow,
    ObjectDetection,
    TrackerConfig,
    VlmClassification,
    VlmConfig,
    effective_event_priority,
    priority_color,
    priority_display_name,
    priority_for_label,
)
from haxdetector.object_detector import (
    ObjectDetector,
    SECURITY_CLASSES,
    draw_detections,
    draw_motion_regions,
    draw_vlm_box,
    encode_jpeg,
    extract_frame,
)
from haxdetector.vlm import (
    IMPORTANT_MOTION_TYPES,
    build_motion_contact_sheet,
    classify_motion_frame,
)
from haxdetector.webhook import disk_usage_value, send_embed

logger = logging.getLogger(__name__)
DISCORD_CLIP_MAX_BYTES = 18 * 1024 * 1024
DISCORD_CLIP_MAX_SECONDS = 45.0


def _format_embed_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _original_time_token(
    source: Path,
    source_root: Path,
    source_start: datetime,
) -> str:
    prefix = f"{source_root.name}-"
    if source.stem.startswith(prefix):
        return source.stem[len(prefix) :]
    return source_start.strftime("%H-%M-%S")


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
    motion_sample_fps: float = 6.0,
    vlm_bbox: tuple[int, int, int, int] | None = None,
    vlm_label: str | None = None,
) -> tuple[Path, float, int] | None:
    clip_bounds_start = max(0.0, window.event_start_seconds)
    clip_bounds_end = min(duration_seconds, window.event_end_seconds + 0.5)
    maximum_duration = min(
        DISCORD_CLIP_MAX_SECONDS,
        max(0.0, clip_bounds_end - clip_bounds_start),
    )
    if maximum_duration <= 0.0:
        return None

    def clip_interval(clip_duration: float) -> tuple[float, float]:
        clip_duration = min(clip_duration, maximum_duration)
        start = clip_bounds_start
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
            1.0 / object_sample_fps,
            clip_regions,
            1.0 / motion_sample_fps,
            max_width,
            crf,
            vlm_bbox=vlm_bbox,
            vlm_label=vlm_label,
            vlm_timestamp_seconds=target_timestamp_seconds,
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
    allowed_motion_types: tuple[str, ...] | None = None,
    vlm_config: VlmConfig | None = None,
    tracker_config: TrackerConfig | None = None,
    min_mention_priority: MotionPriority = MotionPriority.WILDLIFE,
    min_alert_priority: MotionPriority | None = None,
    vlm_prompt: str | None = None,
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
        tracker_config=tracker_config,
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
        if tracker_config is not None and tracker_config.enabled and not event_detections:
            continue
        best_detection = (
            min(
                event_detections,
                key=lambda detection: (
                    priority_for_label(detection.label),
                    -detection.confidence,
                ),
            )
            if event_detections
            else None
        )

        event_motion_regions = tuple(
            region
            for region in analysis.motion_regions
            if window.event_start_seconds
            <= region.timestamp_seconds
            <= window.event_end_seconds
        )

        # Stage 2: VLM classification on a 2x2 BEFORE / PEAK / AFTER / DIFF contact sheet
        # so the VLM can see what actually moved instead of blaming static parked objects.
        vlm_result: VlmClassification | None = None
        keyframe_ts = _window_keyframe_timestamp(window, best_detection)
        if vlm_config is not None and vlm_config.enabled:
            should_verify = (
                best_detection is not None or vlm_config.verify_unclassified_motion
            )
            if should_verify:
                max_frame_ts = max(0.0, analysis.duration_seconds - 0.1)
                before_ts = max(0.0, keyframe_ts - 1.0)
                after_ts = min(max_frame_ts, keyframe_ts + 1.0)
                peak_frame = extract_frame(source, keyframe_ts)
                try:
                    before_frame = (
                        extract_frame(source, before_ts)
                        if before_ts < keyframe_ts - 0.05
                        else peak_frame
                    )
                except Exception:
                    before_frame = peak_frame
                try:
                    after_frame = (
                        extract_frame(source, after_ts)
                        if after_ts > keyframe_ts + 0.05
                        else peak_frame
                    )
                except Exception:
                    after_frame = peak_frame
                nearest_region = min(
                    event_motion_regions,
                    key=lambda region: abs(region.timestamp_seconds - keyframe_ts),
                    default=None,
                )
                peak_regions = (
                    tuple(
                        region
                        for region in event_motion_regions
                        if region.timestamp_seconds == nearest_region.timestamp_seconds
                    )
                    if nearest_region is not None
                    else ()
                )
                contact_sheet = build_motion_contact_sheet(
                    before_frame,
                    peak_frame,
                    after_frame,
                    motion_regions=peak_regions,
                    max_width=vlm_config.max_image_width,
                )
                vlm_result = classify_motion_frame(
                    contact_sheet,
                    vlm_config,
                    stage1_hint=None,
                    is_contact_sheet=True,
                    custom_prompt=vlm_prompt,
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

        if allowed_motion_types is not None:
            allowed_set = set(allowed_motion_types)
            if (
                vlm_result is None
                or not vlm_result.confirmed
                or vlm_result.motion_type not in allowed_set
            ):
                logger.info(
                    "Skipping motion window for %s (type=%s, confirmed=%s not in allowed_motion_types=%s)",
                    source,
                    vlm_result.motion_type if vlm_result is not None else "none",
                    vlm_result.confirmed if vlm_result is not None else False,
                    ",".join(sorted(allowed_set)),
                )
                continue

        event_priority = effective_event_priority(event_detections, vlm_result)
        if min_alert_priority is not None and event_priority > min_alert_priority:
            logger.info(
                "Skipping motion window for %s (priority=P%d %s below min_alert_priority=P%d %s)",
                source,
                int(event_priority),
                priority_display_name(event_priority),
                int(min_alert_priority),
                priority_display_name(min_alert_priority),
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
        original_time = _original_time_token(source, source_root, source_start)
        destination = output_dir / (
            f"P{int(event_priority)}-{original_time}_motion-{stamp}-{index:02d}.mp4"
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
                1.0 / object_sample_fps,
                clip_motion_regions,
                1.0 / detector_config.sample_fps,
                vlm_bbox=vlm_result.bbox if vlm_result is not None else None,
                vlm_label=vlm_result.motion_type if vlm_result is not None else None,
                vlm_timestamp_seconds=keyframe_ts,
            )
        if not suppress_clip:
            output_paths.append(destination)
            output_clip_path = str(destination.relative_to(motion_root.parent))
        else:
            output_clip_path = "Clip saving suppressed for unconfirmed motion"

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
            if vlm_result is not None and vlm_result.bbox is not None:
                snapshot = draw_vlm_box(snapshot, vlm_result.bbox, vlm_result.motion_type)
            image_attachment = encode_jpeg(snapshot)

        fields: list[tuple[str, str, bool]] = [
            ("Input clip", str(input_clip_path), False),
            ("Event start", _format_embed_timestamp(event_time), False),
            ("Event end", _format_embed_timestamp(event_end_time), False),
            (
                "Priority",
                f"P{int(event_priority)} — {priority_display_name(event_priority)}",
                True,
            ),
        ]
        if vlm_result is not None:
            fields.append(
                ("Motion type", vlm_result.motion_type.replace("_", " ").title(), True)
            )
            fields.append(("AI summary", vlm_result.summary, False))
            if vlm_result.custom_answer:
                if vlm_result.custom_match is True:
                    match_tag = "Yes"
                elif vlm_result.custom_match is False:
                    match_tag = "No"
                else:
                    match_tag = "Unclear"
                fields.append(
                    ("Camera check", f"[{match_tag}] {vlm_result.custom_answer}", False)
                )
        else:
            fields.append(
                ("AI summary", "VLM classification was not run for this event", False)
            )
        fields.extend(
            [
                ("Merged events", str(window.event_count), True),
                ("Output clip", str(output_clip_path), False),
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
                    detector_config.sample_fps,
                    vlm_bbox=vlm_result.bbox if vlm_result is not None else None,
                    vlm_label=vlm_result.motion_type if vlm_result is not None else None,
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

            should_ping = event_priority <= min_mention_priority
            send_embed(
                webhook_url,
                "Motion detected",
                fields,
                color=priority_color(event_priority),
                image_attachment=image_attachment,
                video_attachment=video_attachment,
                mention_user_id=discord_user_id if should_ping else None,
            )
        if not should_ping:
            logger.info(
                "Sent Discord embed without a ping for %s window %d "
                "(priority=P%d %s; type=%s; clip_saved=%s)",
                source,
                index,
                int(event_priority),
                priority_display_name(event_priority),
                vlm_result.motion_type if vlm_result is not None else "unverified",
                not suppress_clip,
            )

    logger.info("Wrote %d motion clip(s) for %s", len(output_paths), source)
    return tuple(output_paths)
