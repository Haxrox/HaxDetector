#!/usr/bin/env python3
"""Render global and per-camera ignore_zones and include_zones onto preview images."""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi"}


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "camera"


def _find_latest_video(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    videos = [
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    ]
    if not videos:
        return None
    return max(videos, key=lambda p: p.stat().st_mtime)


def _load_frame(
    camera_dir: Path,
    image_path: Path | None,
    timestamp_seconds: float,
) -> tuple[np.ndarray, str]:
    if image_path is not None:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
        return frame, image_path.name

    video = _find_latest_video(camera_dir)
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        try:
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_seconds) * 1000.0)
                ok, frame = cap.read()
                if ok and frame is not None:
                    return frame, video.name
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if ok and frame is not None:
                    return frame, video.name
        finally:
            cap.release()

    # Fallback dark canvas if no image or video is available.
    canvas = np.full((720, 1280, 3), 28, dtype=np.uint8)
    return canvas, "blank canvas (no sample media found)"


def _draw_grid(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    grid_color = (90, 90, 90)
    label_color = (220, 220, 220)
    for step in range(1, 10):
        frac = step / 10.0
        x = round(frac * w)
        y = round(frac * h)
        cv2.line(frame, (x, 0), (x, h), grid_color, 1, cv2.LINE_AA)
        cv2.line(frame, (0, y), (w, y), grid_color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{frac:.1f}",
            (x + 3, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            label_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"{frac:.1f}",
            (4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            label_color,
            1,
            cv2.LINE_AA,
        )


def _render_zones(
    frame: np.ndarray,
    camera_name: str,
    source_label: str,
    global_ignore_zones: list[list[float]],
    camera_ignore_zones: list[list[float]],
    include_zones: list[list[list[float]]],
    show_grid: bool,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    overlay = canvas.copy()

    # Draw include_zones (polygons) in green.
    for idx, polygon in enumerate(include_zones, start=1):
        pts = np.array(
            [[round(p[0] * w), round(p[1] * h)] for p in polygon],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], (0, 200, 0))
    # Draw ignore_zones (rectangles) in red.
    all_ignore = [
        ("global ignore", z) for z in global_ignore_zones
    ] + [
        ("ignore", z) for z in camera_ignore_zones
    ]
    for _label, z in all_ignore:
        x1, y1 = round(z[0] * w), round(z[1] * h)
        x2, y2 = round(z[2] * w), round(z[3] * h)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 220), -1)

    canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0)

    if show_grid:
        _draw_grid(canvas)

    # Crisp borders and labels.
    for idx, polygon in enumerate(include_zones, start=1):
        pts = np.array(
            [[round(p[0] * w), round(p[1] * h)] for p in polygon],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        lx, ly = int(pts[0][0]) + 6, max(56, int(pts[0][1]) + 22)
        cv2.putText(
            canvas,
            f"include #{idx}",
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"include #{idx}",
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    for idx, (prefix, z) in enumerate(all_ignore, start=1):
        x1, y1 = round(z[0] * w), round(z[1] * h)
        x2, y2 = round(z[2] * w), round(z[3] * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        text = f"{prefix} #{idx}"
        tx, ty = x1 + 6, max(56, y1 + 22)
        cv2.putText(
            canvas,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 80, 255),
            1,
            cv2.LINE_AA,
        )

    # Header bar.
    header = (
        f"{camera_name} | source={source_label} | "
        f"ignore={len(all_ignore)} (red) | include={len(include_zones)} (green)"
    )
    cv2.rectangle(canvas, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        header,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render configured ignore_zones and include_zones for each camera."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Path to config.json (default: config.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("zone_previews"),
        help="Directory to write preview JPEGs (default: zone_previews)",
    )
    parser.add_argument(
        "--camera",
        default=None,
        help="Only preview camera directories whose name contains this substring",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional image file to overlay zones onto (best used with --camera)",
    )
    parser.add_argument(
        "--timestamp",
        type=float,
        default=1.0,
        help="Seconds into the latest video to grab a frame from (default: 1.0)",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Hide the 0.1-step normalized coordinate grid",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    detector = config.get("detector") or {}
    global_ignore = detector.get("ignore_zones") or []
    global_include = detector.get("include_zones") or []
    input_dirs = config.get("input_dirs") or []

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for item in input_dirs:
        camera_dir = Path(item["dir"])
        camera_name = camera_dir.name
        if args.camera and args.camera.lower() not in camera_name.lower():
            continue

        frame, source_label = _load_frame(camera_dir, args.image, args.timestamp)
        camera_ignore = item.get("ignore_zones") or []
        # Match watcher.py semantics: camera include_zones override global include_zones.
        camera_include = item.get("include_zones")
        effective_include = camera_include if camera_include else global_include

        preview = _render_zones(
            frame,
            camera_name,
            source_label,
            global_ignore,
            camera_ignore,
            effective_include,
            show_grid=not args.no_grid,
        )
        out_path = args.output_dir / f"{_sanitize_name(camera_name)}.jpg"
        cv2.imwrite(str(out_path), preview, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(
            f"Wrote {out_path} "
            f"(ignore={len(global_ignore) + len(camera_ignore)}, include={len(effective_include)})"
        )
        rendered += 1

    if rendered == 0:
        print("No matching cameras found.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
