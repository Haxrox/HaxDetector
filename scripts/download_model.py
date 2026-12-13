import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

YOLOX_REVISION = "78c368f74ce73ee28fc7a1be418a598c71b58b52"

MODELS = {
    "yolo26s": (
        "yolo26s.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
        "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    ),
    "int8": (
        "object_detection_yolox_2022nov_int8.onnx",
        f"https://huggingface.co/opencv/object_detection_yolox/resolve/{YOLOX_REVISION}/object_detection_yolox_2022nov_int8.onnx?download=true",
        "01a3b0f400b30bc1e45230e991b2e499ab42622485a330021947333fbaf03935",
    ),
    "fp32": (
        "object_detection_yolox_2022nov.onnx",
        f"https://huggingface.co/opencv/object_detection_yolox/resolve/{YOLOX_REVISION}/object_detection_yolox_2022nov.onnx?download=true",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def download_verified(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest == expected_sha256:
            print(f"Model already verified: {destination}")
            return
        raise ValueError(f"Existing model has unexpected SHA-256: {destination}")

    temporary = destination.with_suffix(destination.suffix + ".partial")
    try:
        urllib.request.urlretrieve(url, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Downloaded model failed SHA-256 verification: {digest}")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(f"Downloaded and verified {destination}")


def export_to_onnx(pt_path: Path, imgsz: int = 640, opset: int = 17) -> Path:
    onnx_path = pt_path.with_suffix(".onnx")
    if onnx_path.exists():
        print(f"ONNX model already exists: {onnx_path}")
        return onnx_path

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required to export .pt weights to ONNX. "
            'Install it with: pip install -e ".[model-export]" --extra-index-url https://download.pytorch.org/whl/cpu'
        ) from error

    model = YOLO(str(pt_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, opset=opset))
    print(f"Exported ONNX model: {exported}")
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description="Download object detection model weights.")
    parser.add_argument("--model", "--precision", dest="model", choices=MODELS, default="yolo26s")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--export-onnx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically export .pt weights to .onnx for OpenCV DNN",
    )
    args = parser.parse_args()

    filename, url, expected_sha256 = MODELS[args.model]
    destination = args.output_dir / filename
    download_verified(url, destination, expected_sha256)

    if destination.suffix == ".pt" and args.export_onnx:
        export_to_onnx(destination)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
