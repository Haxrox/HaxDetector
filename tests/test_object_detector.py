from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np
import pytest

from haxdetector.models import MotionRegion, ObjectDetection
from haxdetector.object_detector import (
    YoloXDetector,
    draw_detections,
    draw_motion_regions,
)


class FakeNet:
    def __init__(self):
        self.output = np.zeros((1, 8400, 85), dtype=np.float32)
        self.output[0, 0, :6] = [5.0, 5.0, 2.0, 2.0, 1.0, 0.9]
        self.input = None

    def setPreferableBackend(self, _backend):
        pass

    def setPreferableTarget(self, _target):
        pass

    def setInput(self, input_blob):
        self.input = input_blob

    def forward(self):
        return self.output


class ConcurrentFakeNet(FakeNet):
    def __init__(self):
        super().__init__()
        self.active_forwards = 0
        self.max_active_forwards = 0
        self.guard = threading.Lock()

    def forward(self):
        with self.guard:
            self.active_forwards += 1
            self.max_active_forwards = max(
                self.max_active_forwards,
                self.active_forwards,
            )
        time.sleep(0.02)
        with self.guard:
            self.active_forwards -= 1
        return self.output


def test_yolox_returns_confident_person_box_in_source_coordinates(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    net = FakeNet()
    monkeypatch.setattr(
        "haxdetector.object_detector.cv2.dnn.readNetFromONNX",
        lambda _path: net,
    )
    detector = YoloXDetector(model_path, confidence_threshold=0.35)

    detections = detector.detect(
        np.zeros((640, 640, 3), dtype=np.uint8),
        timestamp_seconds=12.5,
    )

    assert len(detections) == 1
    detection = detections[0]
    assert detection.label == "person"
    assert detection.confidence == pytest.approx(0.9)
    assert detection.timestamp_seconds == 12.5
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (10, 10, 70, 70)
    assert detection.frame_width == 640
    assert detection.frame_height == 640


def test_yolox_uses_per_call_confidence_threshold(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    net = FakeNet()
    monkeypatch.setattr(
        "haxdetector.object_detector.cv2.dnn.readNetFromONNX",
        lambda _path: net,
    )
    detector = YoloXDetector(model_path, confidence_threshold=0.8)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    assert len(detector.detect(frame, 0.0, confidence_threshold=0.85)) == 1
    assert detector.detect(frame, 0.0, confidence_threshold=0.95) == ()


def test_yolox_preserves_bgr_channels_without_normalizing(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    net = FakeNet()
    monkeypatch.setattr(
        "haxdetector.object_detector.cv2.dnn.readNetFromONNX",
        lambda _path: net,
    )
    detector = YoloXDetector(model_path)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    frame[0, 0] = (0, 0, 255)

    detector.detect(frame, 0.0)

    assert tuple(net.input[0, :, 0, 0]) == (0.0, 0.0, 255.0)


def test_draw_motion_regions_marks_the_detected_area_without_a_generic_label(
    monkeypatch,
):
    frame = np.full((100, 100, 3), (40, 80, 120), dtype=np.uint8)
    region = MotionRegion(1.0, 10, 20, 50, 60, 100, 100)
    monkeypatch.setattr(
        "haxdetector.object_detector.cv2.putText",
        lambda *_args, **_kwargs: pytest.fail("motion regions should have no text label"),
    )

    annotated = draw_motion_regions(frame, (region,))

    assert np.allclose(annotated[59, 49], (26, 110, 167), atol=1)
    assert tuple(frame[59, 49]) == (40, 80, 120)


def test_draw_object_boxes_are_semitransparent_and_keep_labels():
    frame = np.full((100, 100, 3), (40, 80, 120), dtype=np.uint8)
    detection = ObjectDetection(1.0, "person", 0.9, 10, 20, 50, 60, 100, 100)

    annotated = draw_detections(frame, (detection,))

    assert np.allclose(annotated[59, 49], (26, 141, 78), atol=1)
    assert tuple(frame[59, 49]) == (40, 80, 120)


def test_yolox_serializes_shared_network_inference(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    net = ConcurrentFakeNet()
    monkeypatch.setattr(
        "haxdetector.object_detector.cv2.dnn.readNetFromONNX",
        lambda _path: net,
    )
    detector = YoloXDetector(model_path)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(
            executor.map(
                lambda timestamp: detector.detect(frame, timestamp),
                (1.0, 2.0),
            )
        )

    assert len(results) == 2
    assert net.max_active_forwards == 1
