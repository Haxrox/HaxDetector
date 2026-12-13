from pathlib import Path

from haxdetector import media
from haxdetector.models import MotionRegion, ObjectDetection


def test_extract_clip_uses_source_timestamps_and_translucent_boxes(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    destination = tmp_path / "output.mp4"
    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        Path(command[-1]).write_bytes(b"encoded clip")

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    monkeypatch.setattr(media, "probe_video", lambda _path: 3.0)

    media.extract_clip(
        source,
        destination,
        10.0,
        13.0,
        detections=(
            ObjectDetection(10.25, "person", 0.9, 20, 30, 80, 100, 1920, 1080),
        ),
        object_hold_seconds=0.75,
        motion_regions=(MotionRegion(10.5, 40, 50, 120, 150, 1920, 1080),),
        motion_hold_seconds=1.25,
        max_width=1280,
    )

    filters = captured["command"][captured["command"].index("-vf") + 1]
    assert "between(t\\,10.250\\,11.000)" in filters
    assert "between(t\\,10.500\\,11.750)" in filters
    assert "color=lime@0.65:t=5" in filters
    assert "color=orange@0.65:t=5" in filters
    assert destination.read_bytes() == b"encoded clip"
