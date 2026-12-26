from pathlib import Path

from haxdetector import media
from haxdetector.models import MotionRegion, ObjectDetection


def test_extract_clip_uses_source_timestamps_translucent_boxes_and_labels(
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
    assert "gte(t\\,10.250)*lt(t\\,11.000)" in filters
    assert "gte(t\\,10.500)*lt(t\\,11.750)" in filters
    assert "color=lime@0.35:t=5" in filters
    assert "drawtext=text='person 90%'" in filters
    assert "fontcolor=white@0.75" in filters
    assert "boxcolor=black@0.35" in filters
    assert "fontsize=42" in filters
    assert "color=orange@0.35:t=5" in filters
    assert "Motion" not in filters
    assert destination.read_bytes() == b"encoded clip"


def test_extract_clip_scales_saved_clip_labels_for_full_resolution_video(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    destination = tmp_path / "archive.mp4"
    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        Path(command[-1]).write_bytes(b"encoded clip")

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    monkeypatch.setattr(media, "probe_video", lambda _path: 3.0)

    media.extract_clip(
        source,
        destination,
        0.0,
        3.0,
        detections=(
            ObjectDetection(1.0, "person", 0.9, 20, 30, 80, 100, 1920, 1080),
        ),
    )

    filters = captured["command"][captured["command"].index("-vf") + 1]
    assert "drawtext=text='person 90%'" in filters
    assert "fontsize=42" in filters
    assert "scale=" not in filters


def test_extract_clip_uses_filter_script_for_huge_filter_graphs(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    destination = tmp_path / "archive.mp4"
    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        script_path = Path(command[command.index("-filter_script:v") + 1])
        captured["script_contents"] = script_path.read_text(encoding="utf-8")
        captured["script_path"] = script_path
        Path(command[-1]).write_bytes(b"encoded clip")

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    monkeypatch.setattr(media, "probe_video", lambda _path: 3.0)

    regions = tuple(
        MotionRegion(index * 0.01, 10, 20, 50, 60, 1920, 1080)
        for index in range(250)
    )
    media.extract_clip(
        source,
        destination,
        0.0,
        3.0,
        motion_regions=regions,
    )

    assert "-vf" not in captured["command"]
    assert "-filter_script:v" in captured["command"]
    assert "drawbox=" in captured["script_contents"]
    assert not captured["script_path"].exists()
    assert destination.read_bytes() == b"encoded clip"
