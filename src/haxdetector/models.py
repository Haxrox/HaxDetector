from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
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
    event_gap_seconds: float = 10.0
    blur_kernel_size: int = 3
    close_kernel_size: int = 5
    ignore_shadows: bool = True
    # Normalized (x1, y1, x2, y2) rectangles in [0.0, 1.0].
    ignore_zones: tuple[tuple[float, float, float, float], ...] = ()
    # Normalized ((x, y), ...) polygons in [0.0, 1.0]; when non-empty, only motion
    # and object detections anchored inside these polygons are retained.
    include_zones: tuple[tuple[tuple[float, float], ...], ...] = ()
    # Minimum fraction of foreground MOG2 pixels inside an object detection box to
    # treat the object as actively moving (filters out parked cars).
    min_object_motion_overlap: float = 0.05
    # Optional staged moov-atom repair via external untrunc binary (disabled by default).
    repair_missing_moov: bool = False
    untrunc_bin: str = "untrunc"
    repair_dir: Path | None = None
    repair_timeout_seconds: float = 120.0
    repair_reference_map: dict[str, Path] | None = None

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
        for polygon in self.include_zones:
            if len(polygon) < 3 or any(
                len(point) != 2 or not all(0.0 <= coord <= 1.0 for coord in point)
                for point in polygon
            ):
                raise ValueError(
                    "include_zones must contain polygons with at least 3 normalized (x, y) points"
                )
        if not 0.0 <= self.min_object_motion_overlap <= 1.0:
            raise ValueError(
                "min_object_motion_overlap must be between 0.0 and 1.0"
            )
        if not self.untrunc_bin.strip():
            raise ValueError("untrunc_bin must be a non-empty string")
        if self.repair_timeout_seconds <= 0:
            raise ValueError("repair_timeout_seconds must be greater than zero")


@dataclass(frozen=True)
class InputDirectory:
    path: Path
    webhook_url: str | None = None
    motion_threshold: float | None = None
    object_confidence_threshold: float | None = None
    object_classes: tuple[str, ...] | None = None
    ignore_zones: tuple[tuple[float, float, float, float], ...] = ()
    include_zones: tuple[tuple[tuple[float, float], ...], ...] = ()
    min_object_motion_overlap: float | None = None
    event_gap_seconds: float | None = None
    ignored_motion_types: tuple[str, ...] = ()
    allowed_motion_types: tuple[str, ...] | None = None
    vlm_prompt: str | None = None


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
    default_prompt: str | None = None


@dataclass(frozen=True)
class VlmClassification:
    confirmed: bool
    motion_type: str  # person | vehicle | wildlife | pet | package | foliage_wind | lighting_shadow | camera_noise | other
    summary: str
    bbox: tuple[int, int, int, int] | None = None
    custom_answer: str | None = None
    custom_match: bool | None = None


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
class TrackerConfig:
    enabled: bool = True
    track_high_thresh: float = 0.40
    track_low_thresh: float = 0.15
    new_track_thresh: float = 0.45
    match_thresh: float = 0.85  # max allowed cost (1.0 - IoU)
    track_buffer: int = 6       # lost frames (~3s at 2 FPS)
    min_track_hits: int = 3     # kills 1-2 frame IR/shadow glitches
    min_net_displacement_ratio: float = 0.05  # kills swaying trees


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
    track_id: int | None = None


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


class MotionPriority(IntEnum):
    PERSON = 1
    VEHICLE = 2
    WILDLIFE = 3
    PACKAGE = 4
    PET = 5
    OTHER = 6
    NOISE = 7


_PRIORITY_LABELS: dict[str, MotionPriority] = {
    "person": MotionPriority.PERSON,
    "car": MotionPriority.VEHICLE,
    "truck": MotionPriority.VEHICLE,
    "bus": MotionPriority.VEHICLE,
    "motorcycle": MotionPriority.VEHICLE,
    "bicycle": MotionPriority.VEHICLE,
    "vehicle": MotionPriority.VEHICLE,
    "wildlife": MotionPriority.WILDLIFE,
    "animal": MotionPriority.WILDLIFE,
    "bear": MotionPriority.WILDLIFE,
    "raccoon": MotionPriority.WILDLIFE,
    "coyote": MotionPriority.WILDLIFE,
    "deer": MotionPriority.WILDLIFE,
    "fox": MotionPriority.WILDLIFE,
    "bobcat": MotionPriority.WILDLIFE,
    "cougar": MotionPriority.WILDLIFE,
    "wolf": MotionPriority.WILDLIFE,
    "skunk": MotionPriority.WILDLIFE,
    "opossum": MotionPriority.WILDLIFE,
    "elk": MotionPriority.WILDLIFE,
    "moose": MotionPriority.WILDLIFE,
    "horse": MotionPriority.WILDLIFE,
    "sheep": MotionPriority.WILDLIFE,
    "cow": MotionPriority.WILDLIFE,
    "package": MotionPriority.PACKAGE,
    "backpack": MotionPriority.PACKAGE,
    "handbag": MotionPriority.PACKAGE,
    "suitcase": MotionPriority.PACKAGE,
    "pet": MotionPriority.PET,
    "dog": MotionPriority.PET,
    "cat": MotionPriority.PET,
    "bird": MotionPriority.OTHER,
    "other": MotionPriority.OTHER,
    "unverified": MotionPriority.OTHER,
    "unclassified": MotionPriority.OTHER,
    "foliage_wind": MotionPriority.NOISE,
    "lighting_shadow": MotionPriority.NOISE,
    "camera_noise": MotionPriority.NOISE,
}

_PRIORITY_NAMES: dict[MotionPriority, str] = {
    MotionPriority.PERSON: "Person",
    MotionPriority.VEHICLE: "Vehicle",
    MotionPriority.WILDLIFE: "Wildlife",
    MotionPriority.PACKAGE: "Package",
    MotionPriority.PET: "Pet",
    MotionPriority.OTHER: "Other",
    MotionPriority.NOISE: "Noise",
}

_PRIORITY_COLORS: dict[MotionPriority, int] = {
    MotionPriority.PERSON: 0xED4245,
    MotionPriority.VEHICLE: 0xE67E22,
    MotionPriority.WILDLIFE: 0xF1C40F,
    MotionPriority.PACKAGE: 0x9B59B6,
    MotionPriority.PET: 0x3498DB,
    MotionPriority.OTHER: 0x95A5A6,
    MotionPriority.NOISE: 0x607D8B,
}


def priority_for_label(label: str | None) -> MotionPriority:
    if label is None:
        return MotionPriority.OTHER
    return _PRIORITY_LABELS.get(label.strip().lower(), MotionPriority.OTHER)


def priority_display_name(priority: MotionPriority) -> str:
    return _PRIORITY_NAMES[priority]


def priority_color(priority: MotionPriority) -> int:
    return _PRIORITY_COLORS[priority]


def effective_event_priority(
    event_detections: Sequence[ObjectDetection],
    vlm_result: VlmClassification | None,
) -> MotionPriority:
    if vlm_result is not None:
        normalized = vlm_result.motion_type.strip().lower()
        if normalized in {"other", "unverified"} and event_detections:
            return min(priority_for_label(d.label) for d in event_detections)
        return priority_for_label(vlm_result.motion_type)
    if event_detections:
        return min(priority_for_label(d.label) for d in event_detections)
    return MotionPriority.OTHER
