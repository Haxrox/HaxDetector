from collections.abc import Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

from haxdetector.models import ObjectDetection, TrackerConfig

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


def _box_to_xyah(det: ObjectDetection) -> np.ndarray:
    w = max(1.0, float(det.x2 - det.x1))
    h = max(1.0, float(det.y2 - det.y1))
    return np.array([det.x1 + w / 2.0, det.y1 + h / 2.0, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(mean: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = float(mean[0]), float(mean[1]), max(1e-3, float(mean[2])), max(1.0, float(mean[3]))
    w = a * h
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _assign(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    matches: list[tuple[int, int]] = []
    if linear_sum_assignment is not None:
        r_ind, c_ind = linear_sum_assignment(cost)
        matched_r, matched_c = set(), set()
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= max_cost:
                matches.append((int(r), int(c)))
                matched_r.add(int(r))
                matched_c.add(int(c))
    else:
        pairs = sorted(
            ((float(cost[r, c]), r, c) for r in range(rows) for c in range(cols) if cost[r, c] <= max_cost),
            key=lambda item: item[0],
        )
        matched_r, matched_c = set(), set()
        for _, r, c in pairs:
            if r not in matched_r and c not in matched_c:
                matches.append((r, c))
                matched_r.add(r)
                matched_c.add(c)
    unmatched_r = [r for r in range(rows) if r not in matched_r]
    unmatched_c = [c for c in range(cols) if c not in matched_c]
    return matches, unmatched_r, unmatched_c


class _KalmanBox:
    def __init__(self, xyah: np.ndarray) -> None:
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = xyah
        h = max(1.0, float(xyah[3]))
        self.cov = np.diag([
            (0.1 * h) ** 2, (0.1 * h) ** 2, 1e-2 ** 2, (0.1 * h) ** 2,
            (0.15 * h) ** 2, (0.15 * h) ** 2, 1e-3 ** 2, (0.15 * h) ** 2,
        ])

    def predict(self) -> None:
        h = max(1.0, float(self.mean[3]))
        q = np.diag([
            (0.08 * h) ** 2, (0.08 * h) ** 2, 1e-2 ** 2, (0.08 * h) ** 2,
            (0.05 * h) ** 2, (0.05 * h) ** 2, 1e-3 ** 2, (0.05 * h) ** 2,
        ])
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + q

    def update(self, xyah: np.ndarray) -> None:
        h = max(1.0, float(self.mean[3]))
        r = np.diag([(0.05 * h) ** 2, (0.05 * h) ** 2, 1e-1 ** 2, (0.05 * h) ** 2])
        s = self._H @ self.cov @ self._H.T + r
        k = self.cov @ self._H.T @ np.linalg.inv(s)
        self.mean = self.mean + k @ (xyah - self._H @ self.mean)
        self.cov = (np.eye(8) - k @ self._H) @ self.cov


@dataclass
class _Track:
    track_id: int
    label: str
    kf: _KalmanBox
    hit_count: int
    time_since_update: int
    first_center: tuple[float, float]
    last_center: tuple[float, float]
    frame_width: int
    active: bool = True


class ByteTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        self._history: dict[int, _Track] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def _new_track(self, det: ObjectDetection) -> _Track:
        tid = self._next_id
        self._next_id += 1
        center = ((det.x1 + det.x2) / 2.0, (det.y1 + det.y2) / 2.0)
        track = _Track(
            track_id=tid,
            label=det.label,
            kf=_KalmanBox(_box_to_xyah(det)),
            hit_count=1,
            time_since_update=0,
            first_center=center,
            last_center=center,
            frame_width=det.frame_width,
            active=True,
        )
        self._tracks[tid] = track
        self._history[tid] = track
        return track

    def _update_track(self, track: _Track, det: ObjectDetection) -> None:
        track.kf.update(_box_to_xyah(det))
        track.hit_count += 1
        track.time_since_update = 0
        track.last_center = ((det.x1 + det.x2) / 2.0, (det.y1 + det.y2) / 2.0)
        track.frame_width = det.frame_width
        track.active = True

    def _cost_matrix(self, tracks: list[_Track], dets: list[ObjectDetection]) -> np.ndarray:
        cost = np.ones((len(tracks), len(dets)), dtype=np.float64)
        for i, track in enumerate(tracks):
            t_box = _xyah_to_xyxy(track.kf.mean)
            for j, det in enumerate(dets):
                d_box = (float(det.x1), float(det.y1), float(det.x2), float(det.y2))
                cost[i, j] = 1.0 - _iou(t_box, d_box)
        return cost

    def update(
        self,
        detections: Sequence[ObjectDetection],
        timestamp_seconds: float,
    ) -> tuple[ObjectDetection, ...]:
        del timestamp_seconds
        for track in self._tracks.values():
            track.kf.predict()
            track.time_since_update += 1

        results: list[ObjectDetection] = []
        labels = sorted({t.label for t in self._tracks.values()} | {d.label for d in detections})

        for label in labels:
            pool = [t for t in self._tracks.values() if t.label == label]
            high = [d for d in detections if d.label == label and d.confidence >= self.config.track_high_thresh]
            low = [
                d for d in detections
                if d.label == label and self.config.track_low_thresh <= d.confidence < self.config.track_high_thresh
            ]

            matches_1, unmatched_t1, unmatched_h = _assign(
                self._cost_matrix(pool, high),
                self.config.match_thresh,
            )
            for ti, di in matches_1:
                self._update_track(pool[ti], high[di])
                results.append(replace(high[di], track_id=pool[ti].track_id))

            rem_active = [pool[ti] for ti in unmatched_t1 if pool[ti].active]
            matches_2, _, _ = _assign(
                self._cost_matrix(rem_active, low),
                self.config.match_thresh,
            )
            for ti, di in matches_2:
                self._update_track(rem_active[ti], low[di])
                results.append(replace(low[di], track_id=rem_active[ti].track_id))

            for di in unmatched_h:
                if high[di].confidence >= self.config.new_track_thresh:
                    track = self._new_track(high[di])
                    results.append(replace(high[di], track_id=track.track_id))

        for tid in list(self._tracks):
            track = self._tracks[tid]
            if track.time_since_update > 0:
                track.active = False
            if track.time_since_update > self.config.track_buffer:
                del self._tracks[tid]

        return tuple(results)

    def filter_confirmed(
        self,
        detections: Sequence[ObjectDetection],
    ) -> tuple[ObjectDetection, ...]:
        confirmed: list[ObjectDetection] = []
        for det in detections:
            if det.track_id is None:
                continue
            track = self._history.get(det.track_id)
            if track is None or track.hit_count < self.config.min_track_hits:
                continue
            if track.frame_width <= 0:
                continue
            disp = math.hypot(
                track.last_center[0] - track.first_center[0],
                track.last_center[1] - track.first_center[1],
            ) / float(track.frame_width)
            if disp >= self.config.min_net_displacement_ratio:
                confirmed.append(det)
        return tuple(confirmed)
