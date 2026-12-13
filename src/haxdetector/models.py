from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectorConfig:
    sample_fps: float = 6.0
    resize_width: int = 960
    history: int = 300
    variance_threshold: float = 20.0
    warmup_seconds: float = 2.0
    min_component_ratio: float = 0.001
    motion_threshold: float = 0.003
    max_motion_threshold: float = 0.65
    min_motion_samples: int = 2
    event_gap_seconds: float = 3.0
    blur_kernel_size: int = 3
    close_kernel_size: int = 5
    ignore_shadows: bool = True
    # Normalized (x1, y1, x2, y2) rectangles in [0.0, 1.0].
    ignore_zones: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be greater than zero")
        if self.resize_width < 1 or self.history < 1:
            raise ValueError("resize_width and history must be positive")
        if self.variance_threshold <= 0:
            raise ValueError("variance_threshold must be greater than zero")
        if self.warmup_seconds < 0 or self.event_gap_seconds < 0:
            raise ValueError("warmup_seconds and event_gap_seconds cannot be negative")
        if not 0 < self.min_component_ratio <= 1:
            raise ValueError("min_component_ratio must be greater than 0 and at most 1")
        if not 0 < self.motion_threshold <= self.max_motion_threshold <= 1:
            raise ValueError(
                "motion thresholds must satisfy 0 < motion_threshold "
                "<= max_motion_threshold <= 1"
            )
        if self.min_motion_samples < 1:
            raise ValueError("min_motion_samples must be at least one")
        if self.blur_kernel_size < 0 or self.close_kernel_size < 1:
            raise ValueError(
                "blur_kernel_size cannot be negative and close_kernel_size must be positive"
            )
        for zone in self.ignore_zones:
            if (
                len(zone) != 4
                or not all(0.0 <= coordinate <= 1.0 for coordinate in zone)
                or zone[0] > zone[2]
                or zone[1] > zone[3]
            ):
                raise ValueError(
                    "ignore_zones must be normalized (x1, y1, x2, y2) rectangles"
                )


@dataclass(frozen=True)
class InputDirectory:
    path: Path
    webhook_url: str | None = None
    motion_threshold: float | None = None
    object_confidence_threshold: float | None = None
    object_classes: tuple[str, ...] | None = None
    ignored_motion_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class VlmConfig:
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11434"
    model: str = "gemma4:e4b"
    timeout_seconds: float = 30.0
    max_image_width: int = 960
    fail_open: bool = False
    verify_unclassified_motion: bool = True
    suppress_false_positives: bool = True
    ignored_motion_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class VlmClassification:
    confirmed: bool
    motion_type: str  # person | vehicle | animal | package | foliage_wind | lighting_shadow | camera_noise | other
    summary: str


@dataclass(frozen=True)
class MotionEvent:
    start_seconds: float
    end_seconds: float
    peak_score: float
    peak_timestamp_seconds: float = 0.0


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
    peak_timestamp_seconds: float = 0.0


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
class MotionRegion:
    timestamp_seconds: float
    x1: int
    y1: int
    x2: int
    y2: int
    frame_width: int
    frame_height: int


@dataclass(frozen=True)
class VideoAnalysis:
    duration_seconds: float
    max_motion_score: float
    events: tuple[MotionEvent, ...]
    object_detections: tuple[ObjectDetection, ...] = ()
    motion_regions: tuple[MotionRegion, ...] = ()
