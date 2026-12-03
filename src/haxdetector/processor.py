import logging
from datetime import datetime, timedelta
from pathlib import Path

from haxdetector.analysis import analyze_video, merge_padded_windows
from haxdetector.media import (
    extract_clip,
    format_event_timestamp,
    source_start_time,
)
from haxdetector.models import DetectorConfig
from haxdetector.object_detector import YoloXDetector, detection_snapshot
from haxdetector.webhook import disk_usage_value, send_embed

logger = logging.getLogger(__name__)


def _format_embed_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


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
    object_detector: YoloXDetector | None = None,
    object_sample_fps: float = 2.0,
    include_snapshot: bool = True,
    discord_user_id: str | None = None,
    input_webhook_url: str | None = None,
    object_confidence_threshold: float | None = None,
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
    motion_root.mkdir(parents=True, exist_ok=True)
    usage = disk_usage_value(motion_root)

    if not analysis.events:
        send_embed(
            webhook_url,
            "No motion detected",
            [
                ("Input clip", str(input_clip_path), False),
                ("Video date", source_start.strftime("%Y-%m-%d"), True),
                ("Source recording start", _format_embed_timestamp(source_start), False),
                (
                    "Maximum motion score",
                    f"{analysis.max_motion_score:.5f}",
                    True,
                ),
                ("Motion threshold", f"{detector_config.motion_threshold:.5f}", True),
                ("Disk usage", usage, False),
            ],
            color=0x5865F2,
        )
        return ()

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
        event_time = source_start + timedelta(seconds=window.event_start_seconds)
        event_end_time = source_start + timedelta(seconds=window.event_end_seconds)
        stamp = format_event_timestamp(event_time)
        destination = output_dir / (
            f"{source.stem}__motion-{stamp}-{index:02d}.mp4"
        )
        if not destination.exists():
            clip_detections = tuple(
                detection
                for detection in analysis.object_detections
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
            )
        output_paths.append(destination)
        output_clip_path = destination.relative_to(motion_root.parent)

        event_detections = tuple(
            detection
            for detection in analysis.object_detections
            if window.event_start_seconds
            <= detection.timestamp_seconds
            <= window.event_end_seconds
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
        image_attachment = None
        if include_snapshot and event_detections:
            first_detection = min(
                event_detections,
                key=lambda detection: detection.timestamp_seconds,
            )
            image_attachment = detection_snapshot(source, first_detection)

        padding_note = []
        if window.missing_pre_roll:
            padding_note.append("pre-roll is shorter than requested")
        if window.missing_post_roll:
            padding_note.append("post-roll is shorter than requested")
        note = "; ".join(padding_note) if padding_note else "Full event padding available"
        send_embed(
            webhook_url,
            "Motion detected",
            [
                ("Input clip", str(input_clip_path), False),
                ("Event start", _format_embed_timestamp(event_time), False),
                ("Event end", _format_embed_timestamp(event_end_time), False),
                ("Motion score", f"{window.peak_score:.5f}", True),
                ("Motion threshold", f"{detector_config.motion_threshold:.5f}", True),
                ("Detected types", object_summary, False),
                ("Bounding boxes", box_summary, False),
                ("Merged events", str(window.event_count), True),
                ("Output clip", str(output_clip_path), False),
                ("Clip coverage", note, False),
                ("Disk usage", disk_usage_value(motion_root), False),
            ],
            color=0xED4245,
            image_attachment=image_attachment,
            mention_user_id=discord_user_id,
        )
    logger.info("Wrote %d motion clip(s) for %s", len(output_paths), source)
    return tuple(output_paths)

