import argparse
import json
import logging
import os
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

from haxdetector.models import DetectorConfig, InputDirectory, VlmConfig
from haxdetector.object_detector import (
    COCO_CLASSES,
    ObjectDetector,
    load_object_detector,
)
from haxdetector.state import StateStore
from haxdetector.vlm import MOTION_TYPES
from haxdetector.watcher import DirectoryWatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="haxdetector",
        description="Watch video directories and create motion clips.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="JSON configuration file",
    )
    parser.add_argument(
        "--input-dir",
        action="append",
        type=Path,
        dest="input_dirs",
        help="Input directory; repeat to replace the configured input_dirs list",
    )
    parser.add_argument("--motion-dir", type=Path)
    parser.add_argument("--state-db", type=Path)
    parser.add_argument("--default-webhook-url")
    parser.add_argument("--discord-user-id")
    # Legacy webhook flags remain accepted as default-webhook fallbacks.
    parser.add_argument("--motion-webhook-url")
    parser.add_argument(
        "--no-motion-webhook-url",
        default=None,
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
    )
    parser.add_argument("--motion-only", action="store_true")
    parser.add_argument("--object-sample-fps", type=float, default=None)
    parser.add_argument(
        "--object-confidence-threshold",
        type=float,
        default=None,
        help="Minimum object detector score for retaining an object detection",
    )
    parser.add_argument("--object-nms-threshold", type=float, default=None)
    parser.add_argument(
        "--include-snapshot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Attach an annotated detection snapshot to motion webhooks",
    )
    parser.add_argument("--poll-seconds", type=float, default=None)
    parser.add_argument("--stable-seconds", type=float, default=None)
    parser.add_argument("--stable-observations", type=int, default=None)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Cap concurrent directory workers (default: one per input directory)",
    )
    parser.add_argument("--sample-fps", type=float, default=None)
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=None,
        help="Minimum foreground-area ratio that qualifies as motion",
    )
    parser.add_argument("--min-component-ratio", type=float, default=None)
    parser.add_argument("--min-motion-samples", type=int, default=None)
    parser.add_argument("--event-gap-seconds", type=float, default=None)
    parser.add_argument("--warmup-seconds", type=float, default=None)
    parser.add_argument("--pre-roll-seconds", type=float, default=None)
    parser.add_argument("--post-roll-seconds", type=float, default=None)

    # VLM overrides
    parser.add_argument(
        "--vlm-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Ollama VLM motion classification",
    )
    parser.add_argument(
        "--vlm-url",
        default=None,
        help="Ollama base URL for VLM verification (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="Ollama vision-language model tag (default: gemma4:e4b)",
    )

    parser.add_argument("--once", action="store_true", help="Scan once, then exit")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-dir", type=Path)
    return parser


def _validate_include_zones(zones: Any, field_name: str) -> None:
    if not isinstance(zones, list):
        raise ValueError(f"{field_name} must be a list of polygons")
    for polygon in zones:
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError(
                f"{field_name} must contain polygons with at least 3 normalized [x, y] points"
            )
        for point in polygon:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    isinstance(coord, bool) or not isinstance(coord, (int, float))
                    for coord in point
                )
            ):
                raise ValueError(
                    f"{field_name} must contain polygons with at least 3 normalized [x, y] points"
                )
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"{field_name} must contain polygons with at least 3 normalized [x, y] points"
                )


def load_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(
            f"Configuration file not found: {path}; copy config.example.json "
            "to config.json and edit it"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error

    if not isinstance(config, dict):
        raise ValueError("Configuration JSON must contain an object")

    supported_keys = {
        "input_dirs", "motion_dir", "state_db", "motion_webhook_url",
        "no_motion_webhook_url", "model_path", "log_dir", "max_workers",
        "include_snapshot", "motion_threshold", "object_confidence_threshold",
        "object_sample_fps", "object_nms_threshold", "default_webhook_url",
        "discord_user_id", "poll_seconds", "stable_seconds",
        "stable_observations", "pre_roll_seconds", "post_roll_seconds",
        "detector", "vlm",
    }
    unknown_keys = set(config) - supported_keys
    if unknown_keys:
        raise ValueError(
            "Unsupported configuration key(s): " + ", ".join(sorted(unknown_keys))
        )

    input_dirs = config.get("input_dirs")
    if input_dirs is not None and (
        not isinstance(input_dirs, list)
        or not input_dirs
        or any(not isinstance(item, dict) for item in input_dirs)
    ):
        raise ValueError("input_dirs must be a non-empty list of input objects")

    input_numeric_keys = {
        "motion_threshold",
        "object_confidence_threshold",
        "min_object_motion_overlap",
        "event_gap_seconds",
    }
    allowed_input_keys = {
        "dir", "webhook", "motion_threshold", "object_confidence_threshold",
        "object_classes", "ignore_zones", "include_zones",
        "min_object_motion_overlap", "event_gap_seconds",
        "ignored_motion_types", "allowed_motion_types", "vlm_prompt",
    }
    for index, item in enumerate(input_dirs or []):
        unknown_input_keys = set(item) - allowed_input_keys
        if unknown_input_keys:
            raise ValueError(
                f"input_dirs[{index}] has unsupported setting(s): "
                + ", ".join(sorted(unknown_input_keys))
            )
        input_path = item.get("dir")
        if not isinstance(input_path, str) or not input_path.strip():
            raise ValueError(f"input_dirs[{index}].dir must be a non-empty path")
        webhook = item.get("webhook")
        if webhook is not None and (not isinstance(webhook, str) or not webhook.strip()):
            raise ValueError(
                f"input_dirs[{index}].webhook must be a non-empty string or null"
            )
        vlm_prompt = item.get("vlm_prompt")
        if vlm_prompt is not None and not isinstance(vlm_prompt, str):
            raise ValueError(
                f"input_dirs[{index}].vlm_prompt must be a string or null"
            )
        classes = item.get("object_classes")
        if classes is not None:
            if (
                not isinstance(classes, list)
                or not classes
                or any(not isinstance(label, str) or not label for label in classes)
            ):
                raise ValueError(
                    f"input_dirs[{index}].object_classes must be a non-empty list"
                )
            unknown_classes = set(classes) - set(COCO_CLASSES)
            if unknown_classes:
                raise ValueError(
                    f"input_dirs[{index}].object_classes contains unknown COCO class(es): "
                    + ", ".join(sorted(unknown_classes))
                )
        ignore_zones = item.get("ignore_zones")
        if ignore_zones is not None:
            if not isinstance(ignore_zones, list):
                raise ValueError(
                    f"input_dirs[{index}].ignore_zones must be a list of normalized rectangles"
                )
            for zone in ignore_zones:
                if (
                    not isinstance(zone, list)
                    or len(zone) != 4
                    or any(
                        isinstance(coordinate, bool)
                        or not isinstance(coordinate, (int, float))
                        for coordinate in zone
                    )
                ):
                    raise ValueError(
                        f"input_dirs[{index}].ignore_zones must contain normalized "
                        "(x1, y1, x2, y2) rectangles"
                    )
                x1, y1, x2, y2 = (float(coordinate) for coordinate in zone)
                if (
                    not all(0.0 <= coordinate <= 1.0 for coordinate in (x1, y1, x2, y2))
                    or x1 > x2
                    or y1 > y2
                ):
                    raise ValueError(
                        f"input_dirs[{index}].ignore_zones must contain normalized "
                        "(x1, y1, x2, y2) rectangles"
                    )
        include_zones = item.get("include_zones")
        if include_zones is not None:
            _validate_include_zones(
                include_zones,
                f"input_dirs[{index}].include_zones",
            )
        ignored_types = item.get("ignored_motion_types")
        if ignored_types is not None:
            if (
                not isinstance(ignored_types, list)
                or any(not isinstance(value, str) or not value for value in ignored_types)
            ):
                raise ValueError(
                    f"input_dirs[{index}].ignored_motion_types must be a list of motion types"
                )
            unknown_types = set(ignored_types) - MOTION_TYPES
            if unknown_types:
                raise ValueError(
                    f"input_dirs[{index}].ignored_motion_types contains unknown motion type(s): "
                    + ", ".join(sorted(unknown_types))
                )
        allowed_types = item.get("allowed_motion_types")
        if allowed_types is not None:
            if (
                not isinstance(allowed_types, list)
                or not allowed_types
                or any(not isinstance(value, str) or not value for value in allowed_types)
            ):
                raise ValueError(
                    f"input_dirs[{index}].allowed_motion_types must be a non-empty list of motion types"
                )
            unknown_allowed = set(allowed_types) - MOTION_TYPES
            if unknown_allowed:
                raise ValueError(
                    f"input_dirs[{index}].allowed_motion_types contains unknown motion type(s): "
                    + ", ".join(sorted(unknown_allowed))
                )
        for key in input_numeric_keys:
            value = item.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"input_dirs[{index}].{key} must be a number or null")
            if key == "motion_threshold" and value is not None and not 0 < value <= 1:
                raise ValueError(
                    f"input_dirs[{index}].motion_threshold must be greater than 0 "
                    "and at most 1"
                )
            if (
                key == "object_confidence_threshold"
                and value is not None
                and not 0 < value < 1
            ):
                raise ValueError(
                    f"input_dirs[{index}].object_confidence_threshold must be "
                    "greater than 0 and less than 1"
                )
            if (
                key == "min_object_motion_overlap"
                and value is not None
                and not 0.0 <= value <= 1.0
            ):
                raise ValueError(
                    f"input_dirs[{index}].min_object_motion_overlap must be "
                    "between 0.0 and 1.0"
                )
            if key == "event_gap_seconds" and value is not None and value < 0:
                raise ValueError(
                    f"input_dirs[{index}].event_gap_seconds cannot be negative"
                )

    numeric_keys = {
        "motion_threshold", "object_confidence_threshold", "object_sample_fps",
        "object_nms_threshold", "poll_seconds", "stable_seconds",
        "pre_roll_seconds", "post_roll_seconds",
    }
    for key in numeric_keys:
        value = config.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        if key == "motion_threshold" and not 0 < value <= 1:
            raise ValueError("motion_threshold must be greater than 0 and at most 1")
        if key in {"object_confidence_threshold", "object_nms_threshold"} and not (
            0 < value < 1
        ):
            raise ValueError(f"{key} must be greater than 0 and less than 1")
        if key in {"object_sample_fps", "poll_seconds"} and value <= 0:
            raise ValueError(f"{key} must be greater than zero")
        if key in {"stable_seconds", "pre_roll_seconds", "post_roll_seconds"} and value < 0:
            raise ValueError(f"{key} cannot be negative")

    for key in (
        "motion_dir", "state_db", "motion_webhook_url", "no_motion_webhook_url",
        "model_path", "log_dir", "default_webhook_url",
    ):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a non-empty string or null")
    discord_user_id = config.get("discord_user_id")
    if discord_user_id is not None and (
        isinstance(discord_user_id, bool) or not str(discord_user_id).isdigit()
    ):
        raise ValueError("discord_user_id must be a numeric Discord user ID or null")
    max_workers = config.get("max_workers")
    if max_workers is not None and (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
    ):
        raise ValueError("max_workers must be a positive integer")
    stable_observations = config.get("stable_observations")
    if stable_observations is not None and (
        isinstance(stable_observations, bool)
        or not isinstance(stable_observations, int)
        or stable_observations < 1
    ):
        raise ValueError("stable_observations must be a positive integer")
    if "include_snapshot" in config and not isinstance(config["include_snapshot"], bool):
        raise ValueError("include_snapshot must be a boolean")

    detector = config.get("detector")
    if detector is not None:
        if not isinstance(detector, dict):
            raise ValueError("detector must be an object")
        allowed_detector_keys = {
            "sample_fps", "resize_width", "history", "variance_threshold",
            "warmup_seconds", "min_component_ratio", "motion_threshold",
            "max_motion_threshold", "min_motion_samples", "event_gap_seconds",
            "blur_kernel_size", "close_kernel_size", "ignore_shadows",
            "ignore_zones", "include_zones", "min_object_motion_overlap",
            "repair_missing_moov", "untrunc_bin", "repair_dir",
            "repair_timeout_seconds", "repair_reference_map",
        }
        extra = set(detector) - allowed_detector_keys
        if extra:
            raise ValueError("detector has unsupported setting(s): " + ", ".join(sorted(extra)))
        numeric = allowed_detector_keys - {
            "ignore_shadows", "ignore_zones", "include_zones",
            "repair_missing_moov", "untrunc_bin", "repair_dir",
            "repair_reference_map",
        }
        for key in numeric:
            value = detector.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"detector.{key} must be a number")
        if "sample_fps" in detector and detector["sample_fps"] <= 0:
            raise ValueError("detector.sample_fps must be greater than zero")
        for key in ("resize_width", "history", "min_motion_samples", "close_kernel_size"):
            value = detector.get(key)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"detector.{key} must be a positive integer")
        for key in ("warmup_seconds", "event_gap_seconds"):
            value = detector.get(key)
            if value is not None and value < 0:
                raise ValueError(f"detector.{key} cannot be negative")
        for key in ("motion_threshold", "max_motion_threshold", "min_component_ratio"):
            value = detector.get(key)
            if value is not None and not 0 < value <= 1:
                raise ValueError(f"detector.{key} must be greater than 0 and at most 1")
        threshold = detector.get("motion_threshold", 0.006)
        max_threshold = detector.get("max_motion_threshold", 0.35)
        if max_threshold < threshold:
            raise ValueError("detector.max_motion_threshold must be at least motion_threshold")
        for key in ("variance_threshold",):
            value = detector.get(key)
            if value is not None and value <= 0:
                raise ValueError(f"detector.{key} must be greater than zero")
        blur = detector.get("blur_kernel_size")
        if blur is not None and (not isinstance(blur, int) or blur < 0):
            raise ValueError("detector.blur_kernel_size must be a non-negative integer")
        for key in ("ignore_shadows",):
            if key in detector and not isinstance(detector[key], bool):
                raise ValueError(f"detector.{key} must be a boolean")
        zones = detector.get("ignore_zones", [])
        if not isinstance(zones, list):
            raise ValueError("detector.ignore_zones must be a list")
        for zone in zones:
            if (
                not isinstance(zone, list)
                or len(zone) != 4
                or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in zone)
                or any(value < 0 or value > 1 for value in zone)
                or zone[0] > zone[2]
                or zone[1] > zone[3]
            ):
                raise ValueError("detector.ignore_zones entries must be normalized rectangles")
        include_zones = detector.get("include_zones")
        if include_zones is not None:
            _validate_include_zones(include_zones, "detector.include_zones")
        min_overlap = detector.get("min_object_motion_overlap")
        if min_overlap is not None and not 0.0 <= min_overlap <= 1.0:
            raise ValueError("detector.min_object_motion_overlap must be between 0.0 and 1.0")
        if "repair_missing_moov" in detector and not isinstance(detector["repair_missing_moov"], bool):
            raise ValueError("detector.repair_missing_moov must be a boolean")
        untrunc_bin = detector.get("untrunc_bin")
        if untrunc_bin is not None and (not isinstance(untrunc_bin, str) or not untrunc_bin.strip()):
            raise ValueError("detector.untrunc_bin must be a non-empty string")
        repair_dir = detector.get("repair_dir")
        if repair_dir is not None and (not isinstance(repair_dir, str) or not repair_dir.strip()):
            raise ValueError("detector.repair_dir must be a non-empty string or null")
        repair_timeout = detector.get("repair_timeout_seconds")
        if repair_timeout is not None and repair_timeout <= 0:
            raise ValueError("detector.repair_timeout_seconds must be greater than zero")
        repair_ref_map = detector.get("repair_reference_map")
        if repair_ref_map is not None:
            if not isinstance(repair_ref_map, dict) or any(
                not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                for k, v in repair_ref_map.items()
            ):
                raise ValueError(
                    "detector.repair_reference_map must map camera names to non-empty paths"
                )

    vlm = config.get("vlm")
    if vlm is not None:
        if not isinstance(vlm, dict):
            raise ValueError("vlm must be an object")
        allowed_vlm_keys = {
            "enabled", "base_url", "model", "timeout_seconds", "max_image_width",
            "fail_open", "verify_unclassified_motion", "suppress_false_positives",
            "ignored_motion_types", "default_prompt",
        }
        extra = set(vlm) - allowed_vlm_keys
        if extra:
            raise ValueError("vlm has unsupported setting(s): " + ", ".join(sorted(extra)))
        ignored_types = vlm.get("ignored_motion_types")
        if ignored_types is not None:
            if (
                not isinstance(ignored_types, list)
                or any(not isinstance(value, str) or not value for value in ignored_types)
            ):
                raise ValueError("vlm.ignored_motion_types must be a list of motion types")
            unknown_types = set(ignored_types) - MOTION_TYPES
            if unknown_types:
                raise ValueError(
                    "vlm.ignored_motion_types contains unknown motion type(s): "
                    + ", ".join(sorted(unknown_types))
                )
        for key in ("enabled", "fail_open", "verify_unclassified_motion", "suppress_false_positives"):
            if key in vlm and not isinstance(vlm[key], bool):
                raise ValueError(f"vlm.{key} must be a boolean")
        for key in ("base_url", "model"):
            value = vlm.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"vlm.{key} must be a non-empty string")
        default_prompt = vlm.get("default_prompt")
        if default_prompt is not None and not isinstance(default_prompt, str):
            raise ValueError("vlm.default_prompt must be a string or null")
        timeout = vlm.get("timeout_seconds")
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0
        ):
            raise ValueError("vlm.timeout_seconds must be greater than zero")
        image_width = vlm.get("max_image_width")
        if image_width is not None and (
            isinstance(image_width, bool) or not isinstance(image_width, int) or image_width < 1
        ):
            raise ValueError("vlm.max_image_width must be a positive integer")
    return config


def _config_path(value: str, config_file: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_file.parent / path


def _default_motion_dir(input_dirs: tuple[Path, ...]) -> Path:
    input_parents = {path.resolve().parent for path in input_dirs}
    if len(input_parents) != 1:
        raise ValueError(
            "input directories must share a parent when motion_dir is omitted; "
            "set motion_dir in the JSON config or use --motion-dir"
        )
    return input_parents.pop() / "Motion"


def _build_detector_config(
    raw: dict[str, Any] | None,
    args: argparse.Namespace,
    config_file: Path | None = None,
) -> DetectorConfig:
    defaults = DetectorConfig()
    section = raw or {}

    raw_zones = section.get("ignore_zones", defaults.ignore_zones)
    ignore_zones = tuple(
        (float(z[0]), float(z[1]), float(z[2]), float(z[3]))
        for z in (raw_zones or ())
    )
    raw_include_zones = section.get("include_zones", defaults.include_zones)
    include_zones = tuple(
        tuple((float(p[0]), float(p[1])) for p in polygon)
        for polygon in (raw_include_zones or ())
    )

    sample_fps = (
        args.sample_fps
        if args.sample_fps is not None
        else float(section.get("sample_fps", defaults.sample_fps))
    )
    motion_threshold = (
        args.motion_threshold
        if args.motion_threshold is not None
        else float(section.get("motion_threshold", defaults.motion_threshold))
    )
    min_component_ratio = (
        args.min_component_ratio
        if args.min_component_ratio is not None
        else float(section.get("min_component_ratio", defaults.min_component_ratio))
    )
    min_motion_samples = (
        args.min_motion_samples
        if args.min_motion_samples is not None
        else int(section.get("min_motion_samples", defaults.min_motion_samples))
    )
    event_gap_seconds = (
        args.event_gap_seconds
        if args.event_gap_seconds is not None
        else float(section.get("event_gap_seconds", defaults.event_gap_seconds))
    )
    warmup_seconds = (
        args.warmup_seconds
        if args.warmup_seconds is not None
        else float(section.get("warmup_seconds", defaults.warmup_seconds))
    )

    return DetectorConfig(
        sample_fps=sample_fps,
        resize_width=int(section.get("resize_width", defaults.resize_width)),
        history=int(section.get("history", defaults.history)),
        variance_threshold=float(
            section.get("variance_threshold", defaults.variance_threshold)
        ),
        warmup_seconds=warmup_seconds,
        min_component_ratio=min_component_ratio,
        motion_threshold=motion_threshold,
        max_motion_threshold=float(
            section.get("max_motion_threshold", defaults.max_motion_threshold)
        ),
        min_motion_samples=min_motion_samples,
        event_gap_seconds=event_gap_seconds,
        blur_kernel_size=int(
            section.get("blur_kernel_size", defaults.blur_kernel_size)
        ),
        close_kernel_size=int(
            section.get("close_kernel_size", defaults.close_kernel_size)
        ),
        ignore_shadows=bool(
            section.get("ignore_shadows", defaults.ignore_shadows)
        ),
        ignore_zones=ignore_zones,
        include_zones=include_zones,
        min_object_motion_overlap=float(
            section.get("min_object_motion_overlap", defaults.min_object_motion_overlap)
        ),
        repair_missing_moov=bool(
            section.get("repair_missing_moov", defaults.repair_missing_moov)
        ),
        untrunc_bin=str(section.get("untrunc_bin", defaults.untrunc_bin)),
        repair_dir=(
            _config_path(section["repair_dir"], config_file)
            if section.get("repair_dir") is not None and config_file is not None
            else (Path(section["repair_dir"]).expanduser() if section.get("repair_dir") is not None else defaults.repair_dir)
        ),
        repair_timeout_seconds=float(
            section.get("repair_timeout_seconds", defaults.repair_timeout_seconds)
        ),
        repair_reference_map=(
            {
                key: (
                    _config_path(value, config_file)
                    if config_file is not None
                    else Path(value).expanduser()
                )
                for key, value in section["repair_reference_map"].items()
            }
            if section.get("repair_reference_map") is not None
            else defaults.repair_reference_map
        ),
    )


def _build_vlm_config(
    raw: dict[str, Any] | None,
    args: argparse.Namespace,
) -> VlmConfig:
    defaults = VlmConfig()
    section = raw or {}

    enabled = (
        args.vlm_enabled
        if args.vlm_enabled is not None
        else bool(section.get("enabled", defaults.enabled))
    )
    base_url = (
        args.vlm_url
        if args.vlm_url is not None
        else str(section.get("base_url", defaults.base_url))
    )
    model = (
        args.vlm_model
        if args.vlm_model is not None
        else str(section.get("model", defaults.model))
    )

    return VlmConfig(
        enabled=enabled,
        base_url=base_url,
        model=model,
        timeout_seconds=float(
            section.get("timeout_seconds", defaults.timeout_seconds)
        ),
        max_image_width=int(
            section.get("max_image_width", defaults.max_image_width)
        ),
        fail_open=bool(section.get("fail_open", defaults.fail_open)),
        verify_unclassified_motion=bool(
            section.get(
                "verify_unclassified_motion",
                defaults.verify_unclassified_motion,
            )
        ),
        suppress_false_positives=bool(
            section.get(
                "suppress_false_positives",
                defaults.suppress_false_positives,
            )
        ),
        ignored_motion_types=tuple(section.get("ignored_motion_types") or ()),
        default_prompt=((section.get("default_prompt") or "").strip() or None),
    )


def configure_logging(log_dir: Path, log_level: str) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "HaxDetector.log"
    file_handler = TimedRotatingFileHandler(
        log_path,
        when="midnight",
        backupCount=90,
        encoding="utf-8",
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="[%(asctime)s][%(levelname)s] %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[file_handler, stream_handler],
        force=True,
    )

    latest_log = log_dir / "latest.log"
    try:
        if latest_log.is_symlink():
            if os.readlink(latest_log) != log_path.name:
                latest_log.unlink()
                latest_log.symlink_to(log_path.name)
        elif latest_log.exists():
            logging.getLogger(__name__).error(
                "Cannot create latest log symlink because a non-symlink exists: %s",
                latest_log,
            )
        else:
            latest_log.symlink_to(log_path.name)
    except OSError:
        logging.getLogger(__name__).exception(
            "Could not create latest log symlink at %s",
            latest_log,
        )


def _log_startup_summary(
    logger: logging.Logger,
    *,
    config_file: Path,
    args: argparse.Namespace,
    input_directories: tuple[InputDirectory, ...],
    detector_config: DetectorConfig,
    object_detector: ObjectDetector | None,
    vlm_config: VlmConfig,
) -> None:
    logger.info("=== HaxDetector Startup Configuration ===")
    logger.info("Config file: %s", config_file)
    logger.info(
        "Runtime: mode=%s | log_level=%s | log_dir=%s | motion_dir=%s | state_db=%s",
        "single-scan (--once)" if args.once else "continuous-watcher",
        args.log_level.upper(),
        args.log_dir,
        args.motion_dir,
        args.state_db,
    )
    logger.info(
        "Watcher & Clip Settings: poll=%.1fs | stable=%.1fs (%d obs) | max_workers=%s | "
        "pre_roll=%.1fs | post_roll=%.1fs | include_snapshot=%s",
        args.poll_seconds,
        args.stable_seconds,
        args.stable_observations,
        args.max_workers if args.max_workers is not None else len(input_directories),
        args.pre_roll_seconds,
        args.post_roll_seconds,
        args.include_snapshot,
    )

    for idx, item in enumerate(input_directories, start=1):
        logger.info(
            "Input [%d/%d]: dir=%s | webhook=%s | motion_threshold=%s | "
            "object_conf=%s | object_classes=%s | ignore_zones=%d | include_zones=%d | "
            "min_object_motion_overlap=%s | event_gap=%s | allowed_motion_types=%s | vlm_prompt=%s",
            idx,
            len(input_directories),
            item.path,
            "custom" if item.webhook_url else "default",
            item.motion_threshold if item.motion_threshold is not None else "global",
            (
                item.object_confidence_threshold
                if item.object_confidence_threshold is not None
                else "global"
            ),
            ",".join(item.object_classes) if item.object_classes else "all",
            len(item.ignore_zones),
            len(item.include_zones),
            (
                item.min_object_motion_overlap
                if item.min_object_motion_overlap is not None
                else "global"
            ),
            (
                f"{item.event_gap_seconds:.1f}s"
                if item.event_gap_seconds is not None
                else "global"
            ),
            (
                ",".join(item.allowed_motion_types)
                if item.allowed_motion_types is not None
                else "all"
            ),
            "custom" if item.vlm_prompt else "built-in",
        )

    logger.info(
        "Stage 1 [Motion Detector]: algorithm=OpenCV MOG2 | sample_fps=%.2f | "
        "resize_width=%dpx | history=%d | var_threshold=%.1f | warmup=%.1fs | "
        "motion_range=[%.4f, %.4f] | min_samples=%d | min_component_ratio=%.5f | "
        "event_gap=%.1fs | blur_kernel=%d | close_kernel=%d | ignore_shadows=%s | "
        "ignore_zones=%d | include_zones=%d | min_object_motion_overlap=%.3f",
        detector_config.sample_fps,
        detector_config.resize_width,
        detector_config.history,
        detector_config.variance_threshold,
        detector_config.warmup_seconds,
        detector_config.motion_threshold,
        detector_config.max_motion_threshold,
        detector_config.min_motion_samples,
        detector_config.min_component_ratio,
        detector_config.event_gap_seconds,
        detector_config.blur_kernel_size,
        detector_config.close_kernel_size,
        detector_config.ignore_shadows,
        len(detector_config.ignore_zones),
        len(detector_config.include_zones),
        detector_config.min_object_motion_overlap,
    )
    logger.info(
        "Moov Repair: enabled=%s | untrunc_bin=%s | repair_dir=%s | "
        "timeout=%.1fs | reference_overrides=%d",
        detector_config.repair_missing_moov,
        detector_config.untrunc_bin,
        detector_config.repair_dir or Path("/tmp/haxdetector-repaired"),
        detector_config.repair_timeout_seconds,
        len(detector_config.repair_reference_map or {}),
    )

    if object_detector is None:
        logger.info("Stage 2 [Object Detector]: DISABLED (--motion-only)")
    else:
        logger.info(
            "Stage 2 [Object Detector]: class=%s | model=%s | sample_fps=%.2f | "
            "conf_threshold=%.2f | nms_threshold=%.2f",
            type(object_detector).__name__,
            args.model_path,
            args.object_sample_fps,
            args.object_confidence_threshold,
            args.object_nms_threshold,
        )

    if not vlm_config.enabled:
        logger.info(
            "Stage 3 [VLM Verifier]: DISABLED (configured model=%s @ %s)",
            vlm_config.model,
            vlm_config.base_url,
        )
    else:
        logger.info(
            "Stage 3 [VLM Verifier]: ENABLED | endpoint=%s | model=%s | "
            "timeout=%.1fs | max_image_width=%dpx | fail_open=%s | "
            "verify_unclassified=%s | suppress_false_positives=%s | prompt=%s",
            vlm_config.base_url,
            vlm_config.model,
            vlm_config.timeout_seconds,
            vlm_config.max_image_width,
            vlm_config.fail_open,
            vlm_config.verify_unclassified_motion,
            vlm_config.suppress_false_positives,
            "custom" if vlm_config.default_prompt else "built-in",
        )
    logger.info("=========================================")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    motion_threshold_cli = args.motion_threshold
    object_confidence_threshold_cli = args.object_confidence_threshold
    config_file = args.config.expanduser().resolve()
    try:
        config = load_config(config_file)
    except ValueError as error:
        parser.error(str(error))

    detector_section = config.get("detector") if isinstance(config.get("detector"), dict) else {}
    vlm_section = config.get("vlm") if isinstance(config.get("vlm"), dict) else {}

    # Support both top-level legacy keys and nested "detector" keys in config.json.
    if args.motion_threshold is None:
        args.motion_threshold = detector_section.get(
            "motion_threshold", config.get("motion_threshold")
        )
    try:
        detector_config = _build_detector_config(detector_section, args, config_file=config_file)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    args.motion_threshold = detector_config.motion_threshold

    vlm_config = _build_vlm_config(vlm_section, args)

    if args.object_sample_fps is None:
        args.object_sample_fps = float(config.get("object_sample_fps", 2.0))
    if args.object_confidence_threshold is None:
        args.object_confidence_threshold = config.get("object_confidence_threshold")
    if args.object_confidence_threshold is None:
        args.object_confidence_threshold = 0.45
    if args.object_nms_threshold is None:
        args.object_nms_threshold = float(config.get("object_nms_threshold", 0.45))

    if args.poll_seconds is None:
        args.poll_seconds = float(config.get("poll_seconds", 15.0))
    if args.stable_seconds is None:
        args.stable_seconds = float(config.get("stable_seconds", 60.0))
    if args.stable_observations is None:
        args.stable_observations = int(config.get("stable_observations", 3))
    if args.pre_roll_seconds is None:
        args.pre_roll_seconds = float(config.get("pre_roll_seconds", 60.0))
    if args.post_roll_seconds is None:
        args.post_roll_seconds = float(config.get("post_roll_seconds", 60.0))

    args.default_webhook_url = (
        args.default_webhook_url
        or config.get("default_webhook_url")
        or args.motion_webhook_url
        or config.get("motion_webhook_url")
        or args.no_motion_webhook_url
        or config.get("no_motion_webhook_url")
    )
    if args.discord_user_id is None:
        args.discord_user_id = config.get("discord_user_id")

    if args.input_dirs is None:
        input_directories = tuple(
            InputDirectory(
                path=_config_path(item["dir"], config_file),
                webhook_url=item.get("webhook"),
                motion_threshold=(
                    None
                    if motion_threshold_cli is not None
                    else item.get("motion_threshold")
                ),
                object_confidence_threshold=(
                    None
                    if object_confidence_threshold_cli is not None
                    else item.get("object_confidence_threshold")
                ),
                object_classes=(
                    tuple(item["object_classes"])
                    if item.get("object_classes") is not None
                    else None
                ),
                ignore_zones=tuple(
                    tuple(float(coordinate) for coordinate in zone)
                    for zone in (item.get("ignore_zones") or ())
                ),
                include_zones=tuple(
                    tuple((float(point[0]), float(point[1])) for point in polygon)
                    for polygon in (item.get("include_zones") or ())
                ),
                min_object_motion_overlap=item.get("min_object_motion_overlap"),
                event_gap_seconds=item.get("event_gap_seconds"),
                ignored_motion_types=tuple(item.get("ignored_motion_types") or ()),
                allowed_motion_types=(
                    tuple(item["allowed_motion_types"])
                    if item.get("allowed_motion_types") is not None
                    else None
                ),
                vlm_prompt=((item.get("vlm_prompt") or "").strip() or None),
            )
            for item in (config.get("input_dirs") or [])
        )
    else:
        input_directories = tuple(
            InputDirectory(path=path.expanduser()) for path in args.input_dirs
        )
    args.input_dirs = tuple(item.path for item in input_directories)

    if not args.input_dirs:
        parser.error("provide at least one --input-dir or configure input_dirs")

    if args.motion_dir is None:
        configured_motion_dir = config.get("motion_dir")
        if configured_motion_dir:
            args.motion_dir = _config_path(configured_motion_dir, config_file)
        else:
            try:
                args.motion_dir = _default_motion_dir(args.input_dirs)
            except ValueError as error:
                parser.error(str(error))

    defaults = {
        "state_db": None,
        "model_path": "models/yolo26s.onnx",
        "log_dir": "logs",
    }
    for argument, key in (
        ("state_db", "state_db"),
        ("model_path", "model_path"),
        ("log_dir", "log_dir"),
    ):
        if getattr(args, argument) is None:
            value = config.get(key) or defaults[key]
            if value is not None:
                setattr(args, argument, _config_path(value, config_file))
        else:
            setattr(args, argument, getattr(args, argument).expanduser())

    if args.motion_dir is not None:
        args.motion_dir = args.motion_dir.expanduser()

    if args.state_db is None:
        args.state_db = config_file.parent / ".haxdetector" / "state.sqlite3"

    if not args.default_webhook_url and any(
        input_dir.webhook_url is None for input_dir in input_directories
    ):
        parser.error(
            "configure default_webhook_url or set webhook on every input directory"
        )
    if args.discord_user_id is not None:
        args.discord_user_id = str(args.discord_user_id)
        if not args.discord_user_id.isdigit():
            parser.error("--discord-user-id must be a numeric Discord user ID")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be greater than zero")
    if args.object_sample_fps <= 0:
        parser.error("--object-sample-fps must be greater than zero")
    if not 0 < args.motion_threshold <= 1:
        parser.error("--motion-threshold must be greater than 0 and at most 1")
    if not 0 < args.object_confidence_threshold < 1:
        parser.error(
            "--object-confidence-threshold must be greater than 0 and less than 1"
        )
    if args.max_workers is None:
        args.max_workers = config.get("max_workers")
    if args.max_workers is not None and args.max_workers < 1:
        parser.error("--max-workers must be at least one")
    if args.include_snapshot is None:
        args.include_snapshot = config.get("include_snapshot", True)
    if not args.motion_only and not args.model_path.is_file():
        parser.error(
            f"model not found: {args.model_path}; run scripts/download_model.py "
            "or pass --motion-only"
        )

    configure_logging(args.log_dir, args.log_level)
    logger = logging.getLogger(__name__)

    object_detector = None
    if not args.motion_only:
        object_detector = load_object_detector(
            args.model_path,
            args.object_confidence_threshold,
            args.object_nms_threshold,
        )

    _log_startup_summary(
        logger,
        config_file=config_file,
        args=args,
        input_directories=input_directories,
        detector_config=detector_config,
        object_detector=object_detector,
        vlm_config=vlm_config,
    )

    state = StateStore(args.state_db)
    try:
        watcher = DirectoryWatcher(
            input_directories,
            args.motion_dir,
            state,
            detector_config,
            args.default_webhook_url or "",
            args.stable_seconds,
            args.stable_observations,
            args.poll_seconds,
            args.pre_roll_seconds,
            args.post_roll_seconds,
            object_detector=object_detector,
            object_sample_fps=args.object_sample_fps,
            max_workers=args.max_workers,
            include_snapshot=args.include_snapshot,
            discord_user_id=args.discord_user_id,
            vlm_config=vlm_config,
        )
        if args.once:
            watcher.scan_once(force_ready=True)
        else:
            watcher.run_forever()
    finally:
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
