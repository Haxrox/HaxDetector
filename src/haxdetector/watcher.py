import logging
import time
from pathlib import Path
from threading import Event

from haxdetector.models import DetectorConfig
from haxdetector.media import probe_video
from haxdetector.object_detector import YoloXDetector
from haxdetector.processor import process_video
from haxdetector.state import StateStore

logger = logging.getLogger(__name__)
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi"}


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
        input_root: Path,
        motion_root: Path,
        state: StateStore,
        detector_config: DetectorConfig,
        motion_webhook_url: str,
        no_motion_webhook_url: str,
        stable_seconds: float = 60.0,
        stable_observations: int = 3,
        poll_seconds: float = 15.0,
        pre_roll_seconds: float = 60.0,
        post_roll_seconds: float = 60.0,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        object_detector: YoloXDetector | None = None,
        object_sample_fps: float = 2.0,
    ):
        self.input_root = input_root.resolve()
        self.motion_root = motion_root.resolve()
        if not self.input_root.is_dir():
            raise NotADirectoryError(self.input_root)
        if self.motion_root == self.input_root or self.input_root in self.motion_root.parents:
            raise ValueError("motion_dir must not be inside input_dir")
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero")
        self.state = state
        self.detector_config = detector_config
        self.motion_webhook_url = motion_webhook_url
        self.no_motion_webhook_url = no_motion_webhook_url
        self.stability = StabilityTracker(stable_seconds, stable_observations)
        self.poll_seconds = poll_seconds
        self.pre_roll_seconds = pre_roll_seconds
        self.post_roll_seconds = post_roll_seconds
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.object_detector = object_detector
        self.object_sample_fps = object_sample_fps

    def scan_once(self, force_ready: bool = False) -> int:
        candidates = {
            path.resolve()
            for path in self.input_root.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        }
        self.stability.forget_missing(candidates)
        completed_count = 0
        for source in sorted(candidates):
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
                self.state.mark_processing(source, fingerprint)
                if force_ready:
                    probe_video(source, self.ffprobe)

                process_video(
                    self.input_root,
                    self.motion_root,
                    source,
                    self.detector_config,
                    self.motion_webhook_url,
                    self.no_motion_webhook_url,
                    self.pre_roll_seconds,
                    self.post_roll_seconds,
                    self.ffmpeg,
                    self.ffprobe,
                    self.object_detector,
                    self.object_sample_fps,
                )
                self.state.mark_complete(source, fingerprint)
                completed_count += 1
            except Exception as error:
                logger.exception("Failed to process %s: %s", source, error)
                try:
                    if fingerprint is not None and source.exists():
                        self.state.mark_failed(source, fingerprint, str(error))
                except OSError:
                    logger.warning("Source disappeared while being processed: %s", source)
        return completed_count

    def run_forever(self, stop_event: Event | None = None) -> None:
        stop_event = stop_event or Event()
        while not stop_event.is_set():
            self.scan_once()
            stop_event.wait(self.poll_seconds)

