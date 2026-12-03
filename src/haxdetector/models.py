from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectorConfig:
    sample_fps: float = 4.0
    motion_threshold: float = 0.003
    min_component_ratio: float = 0.0005
    min_motion_samples: int = 2
    event_gap_seconds: float = 2.0
    warmup_seconds: float = 2.0
    resize_width: int = 640
    history: int = 180
    variance_threshold: float = 24.0

    def __post_init__(self) -> None:
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be greater than zero")
        if not 0 < self.motion_threshold <= 1:
            raise ValueError("motion_threshold must be between zero and one")
        if not 0 < self.min_component_ratio <= 1:
            raise ValueError("min_component_ratio must be between zero and one")
        if self.min_motion_samples < 1:
            raise ValueError("min_motion_samples must be at least one")
        if self.event_gap_seconds < 0:
            raise ValueError("event_gap_seconds cannot be negative")
        if self.warmup_seconds < 0:
            raise ValueError("warmup_seconds cannot be negative")
        if self.resize_width < 1:
            raise ValueError("resize_width must be positive")


@dataclass(frozen=True)
class InputDirectory:
    path: Path
    webhook_url: str | None = None
    motion_threshold: float | None = None
    object_confidence_threshold: float | None = None


@dataclass(frozen=True)
class MotionEvent:
    start_seconds: float
    end_seconds: float
    peak_score: float


@dataclass(frozen=True)
class ObjectDetection:
    timestamp_seconds: float
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    frame_width: int
    frame_height: int


@dataclass(frozen=True)
class MotionWindow:
    clip_start_seconds: float
    clip_end_seconds: float
    event_start_seconds: float
    event_end_seconds: float
    peak_score: float
    event_count: int
    missing_pre_roll: bool
    missing_post_roll: bool


@dataclass(frozen=True)
class VideoAnalysis:
    duration_seconds: float
    max_motion_score: float
    events: tuple[MotionEvent, ...]
    object_detections: tuple[ObjectDetection, ...] = ()

