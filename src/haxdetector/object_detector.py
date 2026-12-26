from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from haxdetector.models import MotionRegion, ObjectDetection

# Prevent OpenCV DNN from spawning threads across all logical cores
cv2.setNumThreads(1)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

# Ignore static outdoor false-positive magnets (potted plants, chairs, benches, etc.)
SECURITY_CLASSES = frozenset({
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bird",
    "cat",
    "dog",
    "bear",
    "backpack",
    "handbag",
    "suitcase",
})


class YoloXDetector:
    input_size = 640
    strides = (8, 16, 32)

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        allowed_classes: frozenset[str] | set[str] | None = SECURITY_CLASSES,
        min_box_area_ratio: float = 0.0015,
        max_box_area_ratio: float = 0.85,
        rgb_input: bool = False,
    ):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Object detection model not found: {model_path}")
        if not 0 < confidence_threshold < 1:
            raise ValueError("confidence_threshold must be between zero and one")
        if not 0 < nms_threshold < 1:
            raise ValueError("nms_threshold must be between zero and one")
        if not (0.0 <= min_box_area_ratio < max_box_area_ratio <= 1.0):
            raise ValueError("Invalid min/max box area ratios")

        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.allowed_classes = (
            frozenset(allowed_classes) if allowed_classes is not None else None
        )
        self.min_box_area_ratio = min_box_area_ratio
        self.max_box_area_ratio = max_box_area_ratio
        self.rgb_input = rgb_input

        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._inference_lock = Lock()
        self._grids, self._expanded_strides = self._make_anchors()

    @classmethod
    def _make_anchors(cls) -> tuple[np.ndarray, np.ndarray]:
        grids = []
        expanded_strides = []
        for stride in cls.strides:
            size = cls.input_size // stride
            grid_y, grid_x = np.meshgrid(
                np.arange(size, dtype=np.float32),
                np.arange(size, dtype=np.float32),
                indexing="ij",
            )
            grids.append(np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2))
            expanded_strides.append(
                np.full((size * size, 1), stride, dtype=np.float32)
            )
        return np.concatenate(grids), np.concatenate(expanded_strides)

    def detect(
        self,
        frame: np.ndarray,
        timestamp_seconds: float,
        confidence_threshold: float | None = None,
    ) -> tuple[ObjectDetection, ...]:
        confidence_threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        if not 0 < confidence_threshold < 1:
            raise ValueError("confidence_threshold must be between zero and one")

        frame_height, frame_width = frame.shape[:2]
        frame_area = float(frame_width * frame_height)
        scale = min(
            self.input_size / frame_width,
            self.input_size / frame_height,
        )
        resized_width = max(1, round(frame_width * scale))
        resized_height = max(1, round(frame_height * scale))

        source_image = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if self.rgb_input else frame
        )
        resized = cv2.resize(
            source_image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        padded = np.full(
            (self.input_size, self.input_size, 3),
            114.0,
            dtype=np.float32,
        )
        padded[:resized_height, :resized_width] = resized
        blob = np.ascontiguousarray(np.transpose(padded, (2, 0, 1))[None, ...])

        with self._inference_lock:
            self.net.setInput(blob)
            raw = np.asarray(self.net.forward(), dtype=np.float32)
        if raw.size % 85:
            raise ValueError(
                f"YOLOX model returned output shape {raw.shape}; expected predictions "
                "with 85 values each. Select the matching detector for this model."
            )
        outputs = raw.reshape(-1, 85)

        if outputs.shape[0] != self._grids.shape[0]:
            raise ValueError(
                f"Unexpected YOLOX output shape: {outputs.shape}; "
                f"expected {self._grids.shape[0]} predictions"
            )

        decoded = outputs.copy()
        decoded[:, :2] = (decoded[:, :2] + self._grids) * self._expanded_strides
        decoded[:, 2:4] = (
            np.exp(np.clip(decoded[:, 2:4], -10.0, 10.0))
            * self._expanded_strides
        )
        class_scores = decoded[:, 4:5] * decoded[:, 5:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
        selected = np.flatnonzero(scores >= confidence_threshold)
        if selected.size == 0:
            return ()

        centers = decoded[selected, :2]
        sizes = decoded[selected, 2:4]
        boxes = np.column_stack(
            (
                centers[:, 0] - sizes[:, 0] / 2,
                centers[:, 1] - sizes[:, 1] / 2,
                centers[:, 0] + sizes[:, 0] / 2,
                centers[:, 1] + sizes[:, 1] / 2,
            )
        )

        detections: list[ObjectDetection] = []
        for class_id in np.unique(class_ids[selected]):
            label = COCO_CLASSES[int(class_id)]
            if self.allowed_classes is not None and label not in self.allowed_classes:
                continue

            class_positions = np.flatnonzero(class_ids[selected] == class_id)
            class_boxes = boxes[class_positions]
            rects = [
                [
                    float(box[0]),
                    float(box[1]),
                    float(max(0.0, box[2] - box[0])),
                    float(max(0.0, box[3] - box[1])),
                ]
                for box in class_boxes
            ]
            class_scores_list = scores[selected[class_positions]].astype(float).tolist()
            keep = cv2.dnn.NMSBoxes(
                rects,
                class_scores_list,
                confidence_threshold,
                self.nms_threshold,
            )
            for kept_position in np.asarray(keep).reshape(-1):
                position = int(class_positions[int(kept_position)])
                box = boxes[position]
                x1 = max(0, min(frame_width - 1, round(box[0] / scale)))
                y1 = max(0, min(frame_height - 1, round(box[1] / scale)))
                x2 = max(x1 + 1, min(frame_width, round(box[2] / scale)))
                y2 = max(y1 + 1, min(frame_height, round(box[3] / scale)))

                box_area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                if not (
                    self.min_box_area_ratio <= box_area_ratio <= self.max_box_area_ratio
                ):
                    continue

                detections.append(
                    ObjectDetection(
                        timestamp_seconds=timestamp_seconds,
                        label=label,
                        confidence=float(scores[selected[position]]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                )

        return tuple(
            sorted(detections, key=lambda detection: detection.confidence, reverse=True)
        )


class Yolo11Detector:
    """Detector for Ultralytics YOLOv8, YOLO11, and YOLO26 ONNX exports."""

    input_size = 640

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        allowed_classes: frozenset[str] | set[str] | None = SECURITY_CLASSES,
        min_box_area_ratio: float = 0.0015,
        max_box_area_ratio: float = 0.85,
    ):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Object detection model not found: {model_path}")
        if not 0 < confidence_threshold < 1:
            raise ValueError("confidence_threshold must be between zero and one")
        if not 0 < nms_threshold < 1:
            raise ValueError("nms_threshold must be between zero and one")

        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.allowed_classes = (
            frozenset(allowed_classes) if allowed_classes is not None else None
        )
        self.min_box_area_ratio = min_box_area_ratio
        self.max_box_area_ratio = max_box_area_ratio

        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._inference_lock = Lock()

    def detect(
        self,
        frame: np.ndarray,
        timestamp_seconds: float,
        confidence_threshold: float | None = None,
    ) -> tuple[ObjectDetection, ...]:
        confidence_threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        if not 0 < confidence_threshold < 1:
            raise ValueError("confidence_threshold must be between zero and one")

        frame_height, frame_width = frame.shape[:2]
        frame_area = float(frame_width * frame_height)
        scale = min(
            self.input_size / frame_width,
            self.input_size / frame_height,
        )
        resized_width = max(1, round(frame_width * scale))
        resized_height = max(1, round(frame_height * scale))

        resized = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2
        padded = np.full(
            (self.input_size, self.input_size, 3),
            114.0,
            dtype=np.float32,
        )
        padded[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
        blob = np.ascontiguousarray(
            np.transpose(padded / 255.0, (2, 0, 1))[None, ...]
        )

        with self._inference_lock:
            self.net.setInput(blob)
            raw = np.asarray(self.net.forward(), dtype=np.float32)

        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 2:
            raise ValueError(f"Unexpected Ultralytics output shape: {raw.shape}")
        class_count = len(COCO_CLASSES)
        if raw.shape[0] == class_count + 4:
            outputs = raw.T
        elif raw.shape[1] == class_count + 4:
            outputs = raw
        else:
            raise ValueError(
                f"Unexpected Ultralytics output shape: {raw.shape}; "
                f"expected one dimension to be {class_count + 4}"
            )
        class_scores = outputs[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
        selected = np.flatnonzero(scores >= confidence_threshold)
        if selected.size == 0:
            return ()

        centers = outputs[selected, :2]
        sizes = outputs[selected, 2:4]
        boxes = np.column_stack(
            (
                centers[:, 0] - sizes[:, 0] / 2,
                centers[:, 1] - sizes[:, 1] / 2,
                centers[:, 0] + sizes[:, 0] / 2,
                centers[:, 1] + sizes[:, 1] / 2,
            )
        )

        detections: list[ObjectDetection] = []
        for class_id in np.unique(class_ids[selected]):
            label = COCO_CLASSES[int(class_id)]
            if self.allowed_classes is not None and label not in self.allowed_classes:
                continue

            class_positions = np.flatnonzero(class_ids[selected] == class_id)
            class_boxes = boxes[class_positions]
            rects = [
                [
                    float(box[0]),
                    float(box[1]),
                    float(max(0.0, box[2] - box[0])),
                    float(max(0.0, box[3] - box[1])),
                ]
                for box in class_boxes
            ]
            class_scores_list = scores[selected[class_positions]].astype(float).tolist()
            keep = cv2.dnn.NMSBoxes(
                rects,
                class_scores_list,
                confidence_threshold,
                self.nms_threshold,
            )
            for kept_position in np.asarray(keep).reshape(-1):
                position = int(class_positions[int(kept_position)])
                box = boxes[position]
                x1 = max(0, min(frame_width - 1, round((box[0] - pad_x) / scale)))
                y1 = max(0, min(frame_height - 1, round((box[1] - pad_y) / scale)))
                x2 = max(x1 + 1, min(frame_width, round((box[2] - pad_x) / scale)))
                y2 = max(y1 + 1, min(frame_height, round((box[3] - pad_y) / scale)))

                box_area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                if not (
                    self.min_box_area_ratio <= box_area_ratio <= self.max_box_area_ratio
                ):
                    continue

                detections.append(
                    ObjectDetection(
                        timestamp_seconds=timestamp_seconds,
                        label=label,
                        confidence=float(scores[selected[position]]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                )

        return tuple(
            sorted(detections, key=lambda detection: detection.confidence, reverse=True)
        )


ObjectDetector = YoloXDetector | Yolo11Detector


def load_object_detector(
    model_path: Path,
    confidence_threshold: float = 0.45,
    nms_threshold: float = 0.45,
) -> ObjectDetector:
    """Choose the output decoder and preprocessing for the selected ONNX model."""
    detector_type = (
        YoloXDetector
        if "yolox" in Path(model_path).name.casefold()
        else Yolo11Detector
    )
    return detector_type(
        model_path,
        confidence_threshold,
        nms_threshold,
        allowed_classes=None,
    )


def draw_detections(
    frame: np.ndarray,
    detections: tuple[ObjectDetection, ...],
) -> np.ndarray:
    annotated = frame.copy()
    overlay = frame.copy()
    for detection in detections:
        cv2.rectangle(
            overlay,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            (0, 255, 0),
            3,
        )
    if detections:
        annotated = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0.0)

    label_overlay = annotated.copy()
    for detection in detections:
        label = f"{detection.label} {detection.confidence:.0%}"
        baseline_y = max(24, detection.y1 - 8)
        cv2.putText(
            label_overlay,
            label,
            (detection.x1, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            label_overlay,
            label,
            (detection.x1, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    if detections:
        annotated = cv2.addWeighted(label_overlay, 0.75, annotated, 0.25, 0.0)
    return annotated


def draw_motion_regions(
    frame: np.ndarray,
    regions: tuple[MotionRegion, ...],
) -> np.ndarray:
    annotated = frame.copy()
    overlay = frame.copy()
    frame_height, frame_width = annotated.shape[:2]
    for region in regions:
        x1 = max(0, min(frame_width - 1, region.x1))
        y1 = max(0, min(frame_height - 1, region.y1))
        x2 = max(x1 + 1, min(frame_width, region.x2))
        y2 = max(y1 + 1, min(frame_height, region.y2))
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 165, 255), 3)
    if regions:
        annotated = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0.0)
    return annotated


def draw_vlm_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
) -> np.ndarray:
    annotated = frame.copy()
    frame_height, frame_width = annotated.shape[:2]
    x1 = max(0, min(frame_width - 1, bbox[0]))
    y1 = max(0, min(frame_height - 1, bbox[1]))
    x2 = max(x1 + 1, min(frame_width, bbox[2]))
    y2 = max(y1 + 1, min(frame_height, bbox[3]))
    cv2.rectangle(annotated, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 3)
    text = f"vlm: {label}"
    baseline_y = max(24, y1 - 8)
    cv2.putText(
        annotated,
        text,
        (x1, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        text,
        (x1, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def extract_frame(
    video_path: Path,
    timestamp_seconds: float,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_seconds) * 1000)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(
                f"Could not read frame at {timestamp_seconds:.3f}s from {video_path}"
            )
        return frame
    finally:
        capture.release()


def encode_jpeg(
    frame: np.ndarray,
    quality: int = 85,
) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode JPEG image")
    return encoded.tobytes()


def detection_snapshot(
    video_path: Path,
    detection: ObjectDetection,
    annotate: bool = True,
) -> bytes:
    frame = extract_frame(video_path, detection.timestamp_seconds)
    output = draw_detections(frame, (detection,)) if annotate else frame
    return encode_jpeg(output, quality=85)
