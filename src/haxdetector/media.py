import json
import os
import re
import subprocess
from datetime import date, datetime, time
from pathlib import Path

from haxdetector.models import ObjectDetection


def probe_video(path: Path, ffprobe: str = "ffprobe") -> float:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    metadata = json.loads(result.stdout)
    duration = float(metadata["format"]["duration"])
    if duration <= 0:
        raise ValueError(f"Video has a non-positive duration: {path}")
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
) -> None:
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Clip interval must have a positive duration")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.stem}.partial{destination.suffix}")
    filters = []
    clip_duration = end_seconds - start_seconds
    for detection in detections:
        relative_start = max(0.0, detection.timestamp_seconds - start_seconds)
        relative_end = min(clip_duration, relative_start + object_hold_seconds)
        if relative_end <= relative_start:
            continue
        enabled = (
            f"'between(t\\,{relative_start:.3f}\\,{relative_end:.3f})'"
        )
        box_width = max(1, detection.x2 - detection.x1)
        box_height = max(1, detection.y2 - detection.y1)
        label = f"{detection.label} {detection.confidence:.0%}"
        filters.append(
            f"drawbox=x={detection.x1}:y={detection.y1}:"
            f"w={box_width}:h={box_height}:color=lime@0.95:t=3:"
            f"enable={enabled}"
        )
        filters.append(
            f"drawtext=text='{label}':fontcolor=white:fontsize=20:"
            f"box=1:boxcolor=black@0.75:x={detection.x1}:"
            f"y={max(0, detection.y1 - 28)}:enable={enabled}"
        )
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
            "22",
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

