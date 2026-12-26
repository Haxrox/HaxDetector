from collections import deque
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import logging
import time
from pathlib import Path
from threading import Event

from haxdetector.models import DetectorConfig, VlmConfig, InputDirectory
from haxdetector.media import (
    CorruptMediaError,
    MissingMoovAtomError,
    probe_video,
    repair_missing_moov_video,
    source_start_time,
)
from haxdetector.object_detector import ObjectDetector
from haxdetector.processor import process_video
from haxdetector.state import StateStore
from haxdetector.webhook import human_bytes, send_embed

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
                ignore_zones=(
                    item.ignore_zones if isinstance(item, InputDirectory) else ()
                ),
                include_zones=(
                    item.include_zones if isinstance(item, InputDirectory) else ()
                ),
                min_object_motion_overlap=(
                    item.min_object_motion_overlap
                    if isinstance(item, InputDirectory)
                    else None
                ),
                event_gap_seconds=(
                    item.event_gap_seconds
                    if isinstance(item, InputDirectory)
                    else None
                ),
                ignored_motion_types=(
                    item.ignored_motion_types
                    if isinstance(item, InputDirectory)
                    else ()
                ),
                allowed_motion_types=(
                    item.allowed_motion_types
                    if isinstance(item, InputDirectory)
                    else None
                ),
                vlm_prompt=(
                    item.vlm_prompt
                    if isinstance(item, InputDirectory)
                    else None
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

    def _find_repair_reference(
        self,
        input_root: Path,
        source: Path,
        detector_config: DetectorConfig,
    ) -> Path | None:
        source_resolved = source.resolve()
        ref_map = detector_config.repair_reference_map or {}
        mapped = ref_map.get(input_root.name)
        if mapped is not None:
            candidate = Path(mapped)
            if candidate.is_file() and candidate.resolve() != source_resolved:
                try:
                    probe_video(candidate, self.ffprobe)
                    return candidate
                except CorruptMediaError:
                    logger.warning(
                        "Configured repair reference for %s failed probe: %s",
                        input_root.name,
                        candidate,
                    )
        siblings = []
        for path in input_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            try:
                if path.resolve() == source_resolved:
                    continue
                stat = path.stat()
                if stat.st_size <= 0:
                    continue
                siblings.append((stat.st_mtime_ns, path))
            except OSError:
                continue
        for _mtime, candidate in sorted(siblings, key=lambda item: item[0], reverse=True):
            try:
                probe_video(candidate, self.ffprobe)
                return candidate
            except CorruptMediaError:
                continue
        return None

    def _run_process_video(
        self,
        source_root: Path,
        camera_name: str,
        target: Path,
        input_config: InputDirectory,
        detector_config: DetectorConfig,
        object_confidence_threshold: float | None,
    ) -> None:
        process_video(
            source_root,
            self.motion_root / camera_name,
            target,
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
            allowed_motion_types=input_config.allowed_motion_types,
            discord_user_id=self.discord_user_id,
            vlm_config=self.vlm_config,
            vlm_prompt=input_config.vlm_prompt,
        )

    def _process_candidate(
        self,
        input_root: Path,
        source: Path,
    ) -> None:
        logger.info("Processing video %s", source)

        input_config = self.input_directories_by_root[input_root]
        detector_config = self.detector_config
        detector_overrides = {}
        if input_config.motion_threshold is not None:
            detector_overrides["motion_threshold"] = input_config.motion_threshold
        if input_config.ignore_zones:
            detector_overrides["ignore_zones"] = (
                detector_config.ignore_zones + input_config.ignore_zones
            )
        if input_config.include_zones:
            detector_overrides["include_zones"] = input_config.include_zones
        if input_config.min_object_motion_overlap is not None:
            detector_overrides["min_object_motion_overlap"] = (
                input_config.min_object_motion_overlap
            )
        if input_config.event_gap_seconds is not None:
            detector_overrides["event_gap_seconds"] = input_config.event_gap_seconds
        if detector_overrides:
            detector_config = replace(detector_config, **detector_overrides)
        object_confidence_threshold = input_config.object_confidence_threshold
        if object_confidence_threshold is None and self.object_detector is not None:
            object_confidence_threshold = getattr(
                self.object_detector,
                "confidence_threshold",
                None,
            )
        try:
            self._run_process_video(
                input_root,
                input_root.name,
                source,
                input_config,
                detector_config,
                object_confidence_threshold,
            )
        except MissingMoovAtomError as error:
            if not detector_config.repair_missing_moov:
                raise
            reference = self._find_repair_reference(input_root, source, detector_config)
            if reference is None:
                logger.warning(
                    "No healthy reference video found to repair missing moov atom in %s",
                    source,
                )
                raise
            repair_dir = detector_config.repair_dir or Path("/tmp/haxdetector-repaired")
            logger.info(
                "Attempting staged moov repair for %s using reference %s",
                source,
                reference,
            )
            repaired = repair_missing_moov_video(
                source,
                reference,
                repair_dir,
                untrunc_bin=detector_config.untrunc_bin,
                ffprobe=self.ffprobe,
                timeout_seconds=detector_config.repair_timeout_seconds,
            )
            self._run_process_video(
                repaired.parent,
                input_root.name,
                repaired,
                input_config,
                detector_config,
                object_confidence_threshold,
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

    def _collect_ready_jobs(
        self,
        force_ready: bool = False,
        busy_roots: set[Path] | None = None,
    ) -> dict[Path, deque[tuple[Path, str]]]:
        candidates = [
            (input_root, path.resolve())
            for input_root in self.input_roots
            for path in input_root.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        ]
        existing = {source for _root, source in candidates}
        self.stability.forget_missing(existing)
        jobs_by_root: dict[Path, deque[tuple[Path, str]]] = {
            root: deque() for root in self.input_roots
        }
        for input_root, source in sorted(
            candidates,
            key=lambda item: _recording_order(item[1]),
        ):
            if busy_roots and input_root in busy_roots:
                continue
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
        return jobs_by_root

    def _notify_unreadable_video(
        self,
        input_root: Path,
        source: Path,
        error: CorruptMediaError,
    ) -> None:
        input_config = self.input_directories_by_root[input_root]
        webhook_url = input_config.webhook_url or self.default_webhook_url
        try:
            relative = source.resolve().relative_to(input_root.resolve())
            input_clip_path = str(Path(input_root.name) / relative)
        except ValueError:
            input_clip_path = str(source)
        try:
            size_value = human_bytes(source.stat().st_size)
        except OSError:
            size_value = "Unavailable"
        fields = (
            ("Input clip", input_clip_path, False),
            ("Camera", input_root.name, True),
            ("File size", size_value, True),
            ("Reason", str(error), False),
        )
        try:
            send_embed(
                webhook_url,
                "Unreadable video skipped",
                fields,
                color=0xE67E22,
            )
        except Exception as notify_error:
            logger.warning(
                "Could not send Discord alert for unreadable video %s: %s",
                source,
                notify_error,
            )

    def _finish_future(
        self,
        input_root: Path,
        source: Path,
        fingerprint: str,
        future,
    ) -> int:
        try:
            future.result()
            self.state.mark_complete(source, fingerprint)
            return 1
        except MissingMoovAtomError as error:
            logger.warning(
                "Skipping %s: non-empty file missing moov atom (recoverable via untrunc with a healthy clip from the same camera): %s",
                source,
                error,
            )
            self.state.mark_skipped(source, fingerprint, str(error))
            self._notify_unreadable_video(input_root, source, error)
            return 1
        except CorruptMediaError as error:
            logger.warning("Skipping unreadable video %s: %s", source, error)
            self.state.mark_skipped(source, fingerprint, str(error))
            self._notify_unreadable_video(input_root, source, error)
            return 1
        except Exception as error:
            logger.exception("Failed to process %s: %s", source, error)
            self._mark_failed(source, fingerprint, error)
            return 0

    def scan_once(self, force_ready: bool = False) -> int:
        jobs_by_root = self._collect_ready_jobs(force_ready=force_ready)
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
                    completed_count += self._finish_future(
                        input_root,
                        source,
                        fingerprint,
                        future,
                    )
                    submit_next(input_root)
        return completed_count

    def run_forever(self, stop_event: Event | None = None) -> None:
        stop_event = stop_event or Event()
        max_workers = min(
            len(self.input_roots),
            self.max_workers or len(self.input_roots),
        )
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="haxdetector",
        ) as executor:
            futures = {}
            while not stop_event.is_set():
                busy_roots = {root for root, _src, _fp in futures.values()}
                if len(busy_roots) < len(self.input_roots):
                    jobs_by_root = self._collect_ready_jobs(
                        force_ready=False,
                        busy_roots=busy_roots,
                    )
                    for input_root in self.input_roots:
                        if input_root in busy_roots:
                            continue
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
                            busy_roots.add(input_root)
                            break
                if futures:
                    completed, _ = wait(
                        futures,
                        timeout=self.poll_seconds,
                        return_when=FIRST_COMPLETED,
                    )
                    for future in completed:
                        input_root, source, fingerprint = futures.pop(future)
                        self._finish_future(input_root, source, fingerprint, future)
                else:
                    stop_event.wait(self.poll_seconds)
