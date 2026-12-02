import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

REVISION = "78c368f74ce73ee28fc7a1be418a598c71b58b52"
MODELS = {
    "int8": (
        "object_detection_yolox_2022nov_int8.onnx",
        "01a3b0f400b30bc1e45230e991b2e499ab42622485a330021947333fbaf03935",
    ),
    "fp32": (
        "object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Apache-2.0 OpenCV Zoo YOLOX model.")
    parser.add_argument("--precision", choices=MODELS, default="int8")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    filename, expected_sha256 = MODELS[args.precision]
    destination = args.output_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest == expected_sha256:
            print(f"Model already verified: {destination}")
            return 0
        raise ValueError(f"Existing model has unexpected SHA-256: {destination}")

    url = (
        "https://huggingface.co/opencv/object_detection_yolox/resolve/"
        f"{REVISION}/{filename}?download=true"
    )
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
