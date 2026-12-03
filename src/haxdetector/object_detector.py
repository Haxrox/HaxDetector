from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from haxdetector.models import ObjectDetection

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


class YoloXDetector:
    input_size = 640
    strides = (8, 16, 32)

    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.35,
        nms_threshold: float = 0.45,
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
        padded = np.full(
            (self.input_size, self.input_size, 3),
            114.0,
            dtype=np.float32,
        )
        padded[:resized_height, :resized_width] = resized
        blob = np.ascontiguousarray(np.transpose(padded, (2, 0, 1))[None, ...])

        with self._inference_lock:
            self.net.setInput(blob)
            outputs = np.asarray(self.net.forward(), dtype=np.float32).reshape(-1, 85)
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
                detections.append(
                    ObjectDetection(
                        timestamp_seconds=timestamp_seconds,
                        label=COCO_CLASSES[int(class_id)],
                        confidence=float(scores[selected[position]]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                )

        return tuple(sorted(detections, key=lambda detection: detection.confidence, reverse=True))


def draw_detections(
    frame: np.ndarray,
    detections: tuple[ObjectDetection, ...],
) -> np.ndarray:
    annotated = frame.copy()
    for detection in detections:
        cv2.rectangle(
            annotated,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            (0, 255, 0),
            3,
        )
        label = f"{detection.label} {detection.confidence:.0%}"
        baseline_y = max(24, detection.y1 - 8)
        cv2.putText(
            annotated,
            label,
            (detection.x1, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label,
            (detection.x1, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


def detection_snapshot(
    video_path: Path,
    detection: ObjectDetection,
) -> bytes:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, detection.timestamp_seconds * 1000)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(
                f"Could not read detection frame at {detection.timestamp_seconds:.3f}s "
                f"from {video_path}"
            )
    finally:
        capture.release()

    annotated = draw_detections(frame, (detection,))
    ok, encoded = cv2.imencode(
        ".jpg",
        annotated,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    if not ok:
        raise RuntimeError("OpenCV failed to encode the Discord detection snapshot")
    return encoded.tobytes()
