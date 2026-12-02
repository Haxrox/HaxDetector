import argparse
import logging
import os
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from haxdetector.models import DetectorConfig
from haxdetector.object_detector import YoloXDetector
from haxdetector.state import StateStore
from haxdetector.watcher import DirectoryWatcher


def build_parser() -> argparse.ArgumentParser:
    input_dir = os.getenv("HAXDETECTOR_INPUT_DIR")
    motion_dir = os.getenv("HAXDETECTOR_MOTION_DIR")
    parser = argparse.ArgumentParser(
        prog="haxdetector",
        description="Watch completed HaxArlo videos and create motion clips.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(input_dir) if input_dir else None,
    )
    parser.add_argument(
        "--motion-dir",
        type=Path,
        default=Path(motion_dir) if motion_dir else None,
    )
    parser.add_argument("--state-db", type=Path)
    parser.add_argument("--motion-webhook-url", default=os.getenv("HAXDETECTOR_MOTION_WEBHOOK_URL"))
    parser.add_argument(
        "--no-motion-webhook-url",
        default=os.getenv("HAXDETECTOR_NO_MOTION_WEBHOOK_URL"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.getenv(
                "HAXDETECTOR_MODEL_PATH",
                "models/object_detection_yolox_2022nov_int8.onnx",
            )
        ),
    )
    parser.add_argument("--motion-only", action="store_true")
    parser.add_argument("--object-sample-fps", type=float, default=2.0)
    parser.add_argument("--object-confidence-threshold", type=float, default=0.35)
    parser.add_argument("--object-nms-threshold", type=float, default=0.45)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--stable-seconds", type=float, default=60.0)
    parser.add_argument("--stable-observations", type=int, default=3)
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
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(os.getenv("HAXDETECTOR_LOG_DIR", "logs")),
    )
    return parser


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
    if args.input_dir is None:
        parser.error("--input-dir or HAXDETECTOR_INPUT_DIR is required")
    if args.motion_dir is None:
        parser.error("--motion-dir or HAXDETECTOR_MOTION_DIR is required")
    if not args.motion_webhook_url or not args.no_motion_webhook_url:
        parser.error(
            "both motion and no-motion webhook URLs are required via flags or environment"
        )
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be greater than zero")
    if args.object_sample_fps <= 0:
        parser.error("--object-sample-fps must be greater than zero")
    if not args.motion_only and not args.model_path.is_file():
        parser.error(
            f"model not found: {args.model_path}; run scripts/download_model.py "
            "or pass --motion-only"
        )

    configure_logging(args.log_dir, args.log_level)
    logging.getLogger(__name__).info("Writing rotating logs under %s", args.log_dir)
    args.motion_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.state_db or Path.home() / ".local" / "state" / "haxdetector" / "state.sqlite3"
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

    state = StateStore(state_path)
    try:
        watcher = DirectoryWatcher(
            args.input_dir,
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

