import argparse
import json
import logging
import os
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

from haxdetector.models import DetectorConfig
from haxdetector.object_detector import YoloXDetector
from haxdetector.state import StateStore
from haxdetector.watcher import DirectoryWatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="haxdetector",
        description="Watch completed HaxArlo videos and create motion clips.",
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
    parser.add_argument("--object-sample-fps", type=float, default=2.0)
    parser.add_argument("--object-confidence-threshold", type=float, default=0.35)
    parser.add_argument("--object-nms-threshold", type=float, default=0.45)
    parser.add_argument(
        "--include-snapshot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Attach an annotated detection snapshot to motion webhooks",
    )
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--stable-seconds", type=float, default=60.0)
    parser.add_argument("--stable-observations", type=int, default=3)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Cap concurrent directory workers (default: one per input directory)",
    )
    parser.add_argument("--sample-fps", type=float, default=4.0)
    parser.add_argument("--motion-threshold", type=float, default=0.003)
    parser.add_argument("--min-component-ratio", type=float, default=0.0005)
    parser.add_argument("--min-motion-samples", type=int, default=2)
    parser.add_argument("--event-gap-seconds", type=float, default=2.0)
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    parser.add_argument("--pre-roll-seconds", type=float, default=60.0)
    parser.add_argument("--post-roll-seconds", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="Scan once, then exit")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-dir", type=Path)
    return parser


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
        "input_dirs",
        "motion_dir",
        "state_db",
        "motion_webhook_url",
        "no_motion_webhook_url",
        "model_path",
        "log_dir",
        "max_workers",
        "include_snapshot",
    }
    unknown_keys = set(config) - supported_keys
    if unknown_keys:
        raise ValueError(
            "Unsupported configuration key(s): "
            + ", ".join(sorted(unknown_keys))
        )
    input_dirs = config.get("input_dirs")
    if input_dirs is not None and (
        not isinstance(input_dirs, list)
        or not input_dirs
        or any(not isinstance(item, str) or not item for item in input_dirs)
    ):
        raise ValueError("input_dirs must be a non-empty list of directory paths")
    for key in supported_keys - {"input_dirs", "max_workers", "include_snapshot"}:
        value = config.get(key)
        if value is not None and (
            not isinstance(value, str) or not value
        ):
            raise ValueError(f"{key} must be a non-empty string or null")
    max_workers = config.get("max_workers")
    if max_workers is not None and (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
    ):
        raise ValueError("max_workers must be a positive integer")
    include_snapshot = config.get("include_snapshot")
    if "include_snapshot" in config and not isinstance(include_snapshot, bool):
        raise ValueError("include_snapshot must be a boolean")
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_file = args.config.expanduser().resolve()
    try:
        config = load_config(config_file)
    except ValueError as error:
        parser.error(str(error))

    if args.input_dirs is None:
        args.input_dirs = tuple(
            _config_path(value, config_file)
            for value in (config.get("input_dirs") or [])
        )
    else:
        args.input_dirs = tuple(path.expanduser() for path in args.input_dirs)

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
        "model_path": "models/object_detection_yolox_2022nov_int8.onnx",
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

    if args.motion_webhook_url is None:
        args.motion_webhook_url = config.get("motion_webhook_url")
    if args.no_motion_webhook_url is None:
        args.no_motion_webhook_url = config.get("no_motion_webhook_url")
    if args.state_db is None:
        args.state_db = Path.home() / ".local" / "state" / "haxdetector" / "state.sqlite3"

    if not args.motion_webhook_url or not args.no_motion_webhook_url:
        parser.error(
            "both motion and no-motion webhook URLs are required via flags or JSON config"
        )
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be greater than zero")
    if args.object_sample_fps <= 0:
        parser.error("--object-sample-fps must be greater than zero")
    if args.max_workers is None:
        args.max_workers = config.get("max_workers")
    if args.max_workers is not None and args.max_workers < 1:
        parser.error("--max-workers must be at least one")
    if args.include_snapshot is None:
        args.include_snapshot = config.get("include_snapshot", False)
    if not args.motion_only and not args.model_path.is_file():
        parser.error(
            f"model not found: {args.model_path}; run scripts/download_model.py "
            "or pass --motion-only"
        )

    configure_logging(args.log_dir, args.log_level)
    logging.getLogger(__name__).info("Writing rotating logs under %s", args.log_dir)
    detector_config = DetectorConfig(
        sample_fps=args.sample_fps,
        motion_threshold=args.motion_threshold,
        min_component_ratio=args.min_component_ratio,
        min_motion_samples=args.min_motion_samples,
        event_gap_seconds=args.event_gap_seconds,
        warmup_seconds=args.warmup_seconds,
    )
    object_detector = None
    if not args.motion_only:
        object_detector = YoloXDetector(
            args.model_path,
            args.object_confidence_threshold,
            args.object_nms_threshold,
        )

    state = StateStore(args.state_db)
    try:
        watcher = DirectoryWatcher(
            args.input_dirs,
            args.motion_dir,
            state,
            detector_config,
            args.motion_webhook_url,
            args.no_motion_webhook_url,
            args.stable_seconds,
            args.stable_observations,
            args.poll_seconds,
            args.pre_roll_seconds,
            args.post_roll_seconds,
            object_detector=object_detector,
            object_sample_fps=args.object_sample_fps,
            max_workers=args.max_workers,
            include_snapshot=args.include_snapshot,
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

