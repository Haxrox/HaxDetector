import json
import os
import re
import subprocess
from datetime import date, datetime, time
from math import ceil
from pathlib import Path

from haxdetector.models import MotionRegion, ObjectDetection

OBJECT_BOX_ALPHA = 0.35
OBJECT_LABEL_ALPHA = 0.75
OBJECT_LABEL_BACKGROUND_ALPHA = 0.35
MOTION_BOX_ALPHA = 0.35


class CorruptMediaError(RuntimeError):
    """Raised when a media file is empty, truncated, or unreadable by ffprobe."""


def probe_video(path: Path, ffprobe: str = "ffprobe") -> float:
    if not path.is_file():
        raise CorruptMediaError(f"Media file does not exist: {path}")

    size = path.stat().st_size
    if size <= 0:
        raise CorruptMediaError(f"Media file is empty (0 bytes): {path}")

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except subprocess.CalledProcessError as error:
        stderr = (error.stderr or "").strip()
        detail = f": {stderr}" if stderr else f" (exit status {error.returncode})"
        raise CorruptMediaError(
            f"ffprobe failed on {path} ({size} bytes){detail}"
        ) from error


    payload = json.loads(result.stdout or "{}")
    fmt = payload.get("format") or {}
    raw_duration = fmt.get("duration")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError) as error:
        raise CorruptMediaError(
            f"ffprobe returned invalid duration {raw_duration!r} for {path}"
        ) from error

    if duration <= 0.0:
        raise CorruptMediaError(
            f"ffprobe reported non-positive duration ({duration}s) for {path}"
        )

    return duration



def source_start_time(path: Path) -> datetime:
    date_match = None
    try:
        date_match = date.fromisoformat(path.parent.name)
    except ValueError:
        pass

    time_match = re.search(r"-(\d{2})-(\d{2})-(\d{2})$", path.stem)
    if date_match is not None and time_match is not None:
        hours, minutes, seconds = (int(value) for value in time_match.groups())
        try:
            return datetime.combine(
                date_match,
                time(hours, minutes, seconds),
            ).astimezone()
        except ValueError:
            pass

    return datetime.fromtimestamp(path.stat().st_mtime).astimezone()


def format_event_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d_%H-%M-%S%z")


def extract_clip(
    source: Path,
    destination: Path,
    start_seconds: float,
    end_seconds: float,
    ffmpeg: str = "ffmpeg",
    detections: tuple[ObjectDetection, ...] = (),
    object_hold_seconds: float = 0.75,
    motion_regions: tuple[MotionRegion, ...] = (),
    motion_hold_seconds: float = 0.5,
    max_width: int | None = None,
    crf: int = 22,
) -> None:
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Clip interval must have a positive duration")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.stem}.partial{destination.suffix}")
    filters = []
    clip_duration = end_seconds - start_seconds
    # FFmpeg keeps source PTS in the filter graph after output-side -ss seeking.
    # Use source timestamps here; clip-relative intervals disappear on later clips.
    for detection in detections:
        visible_start = max(start_seconds, detection.timestamp_seconds)
        visible_end = min(end_seconds, detection.timestamp_seconds + object_hold_seconds)
        if visible_end <= visible_start:
            continue
        enabled = (
            f"'between(t\\,{visible_start:.3f}\\,{visible_end:.3f})'"
        )
        box_width = max(1, detection.x2 - detection.x1)
        box_height = max(1, detection.y2 - detection.y1)
        label = f"{detection.label} {detection.confidence:.0%}"
        reference_width = (
            max_width if max_width is not None and max_width > 0 else 1280
        )
        overlay_scale = max(1.0, detection.frame_width / reference_width)
        box_thickness = max(3, ceil(3 * overlay_scale))
        filters.append(
            f"drawbox=x={detection.x1}:y={detection.y1}:"
            f"w={box_width}:h={box_height}:color=lime@{OBJECT_BOX_ALPHA}:t={box_thickness}:"
            f"enable={enabled}"
        )
        filters.append(
            f"drawtext=text='{label}':expansion=none:"
            f"fontcolor=white@{OBJECT_LABEL_ALPHA}:"
            f"fontsize={round(28 * overlay_scale)}:"
            f"box=1:boxcolor=black@{OBJECT_LABEL_BACKGROUND_ALPHA}:boxborderw=5:"
            f"fix_bounds=1:x={detection.x1}:"
            f"y={max(0, detection.y1 - round(36 * overlay_scale))}:"
            f"enable={enabled}"
        )
    for region in motion_regions:
        visible_start = max(start_seconds, region.timestamp_seconds)
        visible_end = min(end_seconds, region.timestamp_seconds + motion_hold_seconds)
        if visible_end <= visible_start:
            continue
        enabled = f"'between(t\\,{visible_start:.3f}\\,{visible_end:.3f})'"
        box_width = max(1, region.x2 - region.x1)
        box_height = max(1, region.y2 - region.y1)
        reference_width = max_width if max_width is not None and max_width > 0 else 1280
        overlay_scale = max(1.0, region.frame_width / reference_width)
        box_thickness = max(3, ceil(3 * overlay_scale))
        filters.append(
            f"drawbox=x={region.x1}:y={region.y1}:"
            f"w={box_width}:h={box_height}:color=orange@{MOTION_BOX_ALPHA}:t={box_thickness}:"
            f"enable={enabled}"
        )
    if max_width is not None and max_width > 0:
        filters.append(f"scale='min({max_width},iw)':-2")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{clip_duration:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
    ]
    if filters:
        command.extend(["-vf", ",".join(filters)])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
    )
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            timeout=max(120, (end_seconds - start_seconds) * 4),
        )
        probe_video(temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
