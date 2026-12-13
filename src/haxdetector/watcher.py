from collections import deque
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import logging
import time
from pathlib import Path
from threading import Event

from haxdetector.models import DetectorConfig, VlmConfig, InputDirectory
from haxdetector.media import CorruptMediaError, source_start_time
from haxdetector.object_detector import ObjectDetector
from haxdetector.processor import process_video
from haxdetector.state import StateStore

logger = logging.getLogger(__name__)
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi"}

def _recording_order(source: Path) -> tuple[float, str]:
    try:
        timestamp = source_start_time(source).timestamp()
    except (OSError, OverflowError):
        timestamp = float("inf")
    return timestamp, str(source)


class StabilityTracker:
    def __init__(self, stable_seconds: float, observations: int = 3):
        if stable_seconds < 0 or observations < 1:
            raise ValueError("Invalid file stability settings")
        self.stable_seconds = stable_seconds
        self.observations = observations
        self._seen: dict[Path, tuple[int, int, float, int]] = {}

    def observe(self, path: Path, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        stat = path.stat()
        current = (stat.st_size, stat.st_mtime_ns)
        previous = self._seen.get(path)
        if previous is None or previous[:2] != current:
            self._seen[path] = (*current, now, 1)
            return False

        size, mtime_ns, first_seen, count = previous
        count += 1
        self._seen[path] = (size, mtime_ns, first_seen, count)
        return count >= self.observations and now - first_seen >= self.stable_seconds

    def forget_missing(self, existing: set[Path]) -> None:
        for path in self._seen.keys() - existing:
            del self._seen[path]


class DirectoryWatcher:
    def __init__(
        self,
        input_roots: InputDirectory | Path | Sequence[InputDirectory | Path],
        motion_root: Path,
        state: StateStore,
        detector_config: DetectorConfig,
        default_webhook_url: str,
        stable_seconds: float = 60.0,
        stable_observations: int = 3,
        poll_seconds: float = 15.0,
        pre_roll_seconds: float = 60.0,
        post_roll_seconds: float = 60.0,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        object_detector: ObjectDetector | None = None,
        object_sample_fps: float = 2.0,
        max_workers: int | None = None,
        include_snapshot: bool = True,
        discord_user_id: str | None = None,
        vlm_config: VlmConfig | None = None,
    ):
        if isinstance(input_roots, (str, Path, InputDirectory)):
            input_roots = (input_roots,)
        input_directories = tuple(
            InputDirectory(
                path=Path(
                    item.path if isinstance(item, InputDirectory) else item
                ).resolve(),
                webhook_url=(
                    item.webhook_url if isinstance(item, InputDirectory) else None
                ),
                motion_threshold=(
                    item.motion_threshold if isinstance(item, InputDirectory) else None
                ),
                object_confidence_threshold=(
                    item.object_confidence_threshold
                    if isinstance(item, InputDirectory)
                    else None
                ),
                object_classes=(
                    item.object_classes if isinstance(item, InputDirectory) else None
                ),
                ignored_motion_types=(
                    item.ignored_motion_types
                    if isinstance(item, InputDirectory)
                    else ()
                ),
            )
            for item in input_roots
        )
        self.input_directories = input_directories
        self.input_roots = tuple(item.path for item in input_directories)
        self.input_directories_by_root = {
            item.path: item for item in input_directories
        }
        if not self.input_roots:
            raise ValueError("At least one input directory is required")
        if len({root.name for root in self.input_roots}) != len(self.input_roots):
            raise ValueError(
                "Input directories must have unique base names for output separation"
            )
        for index, input_root in enumerate(self.input_roots):
            if not input_root.is_dir():
                raise NotADirectoryError(input_root)
            for other_root in self.input_roots[index + 1 :]:
                if (
                    input_root in other_root.parents
                    or other_root in input_root.parents
                ):
                    raise ValueError("Input directories must not overlap or nest")

        self.motion_root = motion_root.resolve()
        for input_root in self.input_roots:
            output_root = self.motion_root / input_root.name
            if output_root == input_root or input_root in output_root.parents:
                raise ValueError(
                    f"Motion output for {input_root.name} must not be inside its input directory"
                )
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero")
        if max_workers is not None and (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, int)
            or max_workers < 1
        ):
            raise ValueError("max_workers must be at least one")
        self.state = state
        self.detector_config = detector_config
        self.default_webhook_url = default_webhook_url
        self.discord_user_id = discord_user_id
        self.stability = StabilityTracker(stable_seconds, stable_observations)
        self.poll_seconds = poll_seconds
        self.pre_roll_seconds = pre_roll_seconds
        self.post_roll_seconds = post_roll_seconds
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.object_detector = object_detector
        self.object_sample_fps = object_sample_fps
        self.max_workers = max_workers
        self.include_snapshot = include_snapshot
        self.vlm_config = vlm_config

    def _process_candidate(
        self,
        input_root: Path,
        source: Path,
    ) -> None:
        logger.info("Processing video %s", source)

        input_config = self.input_directories_by_root[input_root]
        detector_config = self.detector_config
        if input_config.motion_threshold is not None:
            detector_config = replace(
                detector_config,
                motion_threshold=input_config.motion_threshold,
            )
        object_confidence_threshold = input_config.object_confidence_threshold
        if object_confidence_threshold is None and self.object_detector is not None:
            object_confidence_threshold = getattr(
                self.object_detector,
                "confidence_threshold",
                None,
            )
        process_video(
            input_root,
            self.motion_root / input_root.name,
            source,
            detector_config,
            self.default_webhook_url,
            self.pre_roll_seconds,
            self.post_roll_seconds,
            self.ffmpeg,
            self.ffprobe,
            self.object_detector,
            self.object_sample_fps,
            self.include_snapshot,
            input_webhook_url=input_config.webhook_url,
            object_confidence_threshold=object_confidence_threshold,
            object_classes=input_config.object_classes,
            ignored_motion_types=input_config.ignored_motion_types,
            discord_user_id=self.discord_user_id,
            vlm_config=self.vlm_config,
        )

    def _mark_failed(
        self,
        source: Path,
        fingerprint: str | None,
        error: Exception,
    ) -> None:
        try:
            if fingerprint is not None and source.exists():
                self.state.mark_failed(source, fingerprint, str(error))
        except OSError:
            logger.warning("Source disappeared while being processed: %s", source)

    def scan_once(self, force_ready: bool = False) -> int:
        candidates = [
            (input_root, path.resolve())
            for input_root in self.input_roots
            for path in input_root.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        ]
        existing = {source for _root, source in candidates}
        self.stability.forget_missing(existing)
        jobs_by_root = {root: deque() for root in self.input_roots}
        for input_root, source in sorted(
            candidates,
            key=lambda item: _recording_order(item[1]),
        ):
            fingerprint = None
            try:
                fingerprint = self.state.fingerprint(source)
                if self.state.is_complete(source, fingerprint):
                    self.stability._seen.pop(source, None)
                    continue
                if not self.state.should_retry(source, fingerprint):
                    continue
                if not force_ready and not self.stability.observe(source):
                    continue
                jobs_by_root[input_root].append((source, fingerprint))
            except Exception as error:
                logger.exception("Failed to process %s: %s", source, error)
                self._mark_failed(source, fingerprint, error)

        completed_count = 0
        with ThreadPoolExecutor(
            max_workers=min(
                len(self.input_roots),
                self.max_workers or len(self.input_roots),
            ),
            thread_name_prefix="haxdetector",
        ) as executor:
            futures = {}

            def submit_next(input_root: Path) -> None:
                jobs = jobs_by_root[input_root]
                while jobs:
                    source, fingerprint = jobs.popleft()
                    try:
                        self.state.mark_processing(source, fingerprint)
                        future = executor.submit(
                            self._process_candidate,
                            input_root,
                            source,
                        )
                    except Exception as error:
                        logger.exception("Failed to process %s: %s", source, error)
                        self._mark_failed(source, fingerprint, error)
                        continue
                    futures[future] = (input_root, source, fingerprint)
                    break

            for input_root in self.input_roots:
                submit_next(input_root)

            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    input_root, source, fingerprint = futures.pop(future)
                    try:
                        future.result()
                        self.state.mark_complete(source, fingerprint)
                        completed_count += 1
                    except CorruptMediaError as error:
                        logger.warning("Skipping unreadable video %s: %s", source, error)
                        self.state.mark_skipped(source, fingerprint, str(error))
                        completed_count += 1
                    except Exception as error:
                        logger.exception("Failed to process %s: %s", source, error)
                        self._mark_failed(source, fingerprint, error)
                    submit_next(input_root)
        return completed_count

    def run_forever(self, stop_event: Event | None = None) -> None:
        stop_event = stop_event or Event()
        while not stop_event.is_set():
            self.scan_once()
            stop_event.wait(self.poll_seconds)
