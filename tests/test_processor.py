from datetime import timedelta
from pathlib import Path

from haxdetector.models import (
    DetectorConfig,
    MotionEvent,
    ObjectDetection,
    VideoAnalysis,
)
import haxdetector.processor as processor


def _source_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    source_root = tmp_path / "input" / "Source One"
    source = source_root / "2026-07-19" / "Source One-00-28-01.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"untouched source")
    motion_root = tmp_path / "motion" / "Source One"
    return source_root, source, motion_root


def test_no_motion_uses_input_webhook_and_reports_score_and_disk(
    tmp_path, monkeypatch
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(120.0, 0.0012, ()),
    )
    monkeypatch.setattr(
        processor,
        "send_embed",
        lambda *args, **kwargs: sent.append((args, kwargs)),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(motion_threshold=0.003),
        "https://example.test/default",
        input_webhook_url="https://example.test/source-one",
    )

    assert clips == ()
    assert source.read_bytes() == b"untouched source"
    assert sent[0][0][0] == "https://example.test/source-one"
    assert sent[0][0][1] == "No motion detected"
    assert "mention_user_id" not in sent[0][1]
    field_values = {name: value for name, value, _inline in sent[0][0][2]}
    source_start = processor.source_start_time(source)
    assert "Input" not in field_values
    assert "Video" not in field_values
    assert field_values["Input clip"] == str(
        Path(source_root.name) / source.relative_to(source_root)
    )
    assert field_values["Video date"] == source_start.strftime("%Y-%m-%d")
    assert field_values["Source recording start"] == source_start.strftime(
        "%Y-%m-%d %H:%M:%S.%f"
    )[:-3]
    assert field_values["Maximum motion score"] == "0.00120"
    assert field_values["Motion threshold"] == "0.00300"
    assert "Source recording start" in field_values
    assert "% used" in field_values["Disk usage"]
    assert " / " in field_values["Disk usage"]


def test_motion_clip_includes_object_details_and_keeps_source(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []

    analysis_calls = []

    def fake_analyze(*args):
        analysis_calls.append(args)
        return VideoAnalysis(
            300.0,
            0.4,
            (MotionEvent(100.0, 110.0, 0.4),),
            (
                ObjectDetection(
                    timestamp_seconds=105.0,
                    label="person",
                    confidence=0.91,
                    x1=120,
                    y1=80,
                    x2=240,
                    y2=300,
                    frame_width=1920,
                    frame_height=1080,
                ),
                ObjectDetection(
                    timestamp_seconds=106.0,
                    label="car",
                    confidence=0.99,
                    x1=300,
                    y1=80,
                    x2=500,
                    y2=220,
                    frame_width=1920,
                    frame_height=1080,
                ),
            ),
        )

    monkeypatch.setattr(
        processor,
        "analyze_video",
        fake_analyze,
    )
    extracted = []

    def fake_extract(_source, destination, *_args):
        extracted.append(_args)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"motion clip")

    monkeypatch.setattr(processor, "extract_clip", fake_extract)
    snapshots = []
    monkeypatch.setattr(
        processor,
        "detection_snapshot",
        lambda *args: snapshots.append(args) or b"jpeg snapshot",
    )
    monkeypatch.setattr(
        processor,
        "send_embed",
        lambda *args, **kwargs: sent.append((args, kwargs)),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        input_webhook_url="https://example.test/source-one",
        object_confidence_threshold=0.91,
        discord_user_id="123456789012345678",
    )

    assert len(clips) == 1
    assert clips[0].parent == motion_root / "2026-07-19"
    assert clips[0].name.startswith(
        "Source One-00-28-01__motion-2026-07-19_00-29-"
    )
    assert clips[0].read_bytes() == b"motion clip"
    assert source.read_bytes() == b"untouched source"
    assert sent[0][0][0] == "https://example.test/source-one"
    assert sent[0][0][2][0][0] == "Input clip"
    assert analysis_calls[0][-1] == 0.91
    fields = {name: value for name, value, _inline in sent[0][0][2]}
    event_time = processor.source_start_time(source) + timedelta(seconds=100)
    event_end_time = processor.source_start_time(source) + timedelta(seconds=110)
    assert fields["Input clip"] == str(
        Path(source_root.name) / source.relative_to(source_root)
    )
    assert fields["Output clip"] == str(clips[0].relative_to(motion_root.parent))
    assert fields["Event start"] == event_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    assert fields["Event end"] == event_end_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    assert fields["Detected types"] == "car (99%), person (91%)"
    assert "car at +66.0s: (300,80)-(500,220), 99%" in fields["Bounding boxes"]
    assert extracted[0][3][0].label == "person"
    assert sent[0][1]["image_attachment"] == b"jpeg snapshot"
    assert sent[0][1]["mention_user_id"] == "123456789012345678"
    assert snapshots[0][1].timestamp_seconds == 105.0
    assert "% used" in fields["Disk usage"]

    processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        include_snapshot=True,
    )

    assert sent[1][1]["image_attachment"] == b"jpeg snapshot"
    assert len(snapshots) == 2


def test_unclassified_motion_saves_clip_and_sends_webhook(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01),),
        ),
    )

    def fake_extract(_source, destination, *_args):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"motion clip")

    sent = []
    monkeypatch.setattr(processor, "extract_clip", fake_extract)
    monkeypatch.setattr(
        processor,
        "send_embed",
        lambda *args, **kwargs: sent.append((args, kwargs)),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
    )

    assert len(clips) == 1
    assert clips[0].read_bytes() == b"motion clip"
    assert len(sent) == 1
    assert sent[0][0][1] == "Motion detected"
    field_values = {name: value for name, value, _inline in sent[0][0][2]}
    assert field_values["Detected types"] == "Unclassified motion (no object detected)"
    assert field_values["Bounding boxes"] == "No object box"


def test_each_motion_clip_gets_its_own_embed(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    detections = tuple(
        ObjectDetection(
            timestamp_seconds=timestamp,
            label="person",
            confidence=0.95,
            x1=120,
            y1=80,
            x2=240,
            y2=300,
            frame_width=1920,
            frame_height=1080,
        )
        for timestamp in (105.0, 305.0)
    )
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(
            500.0,
            0.02,
            (
                MotionEvent(100.0, 110.0, 0.02),
                MotionEvent(300.0, 310.0, 0.02),
            ),
            detections,
        ),
    )

    def fake_extract(_source, destination, *_args):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"motion clip")

    sent = []
    monkeypatch.setattr(processor, "extract_clip", fake_extract)
    monkeypatch.setattr(
        processor,
        "detection_snapshot",
        lambda *_args: b"first detection snapshot",
    )
    monkeypatch.setattr(
        processor,
        "send_embed",
        lambda *args, **kwargs: sent.append((args, kwargs)),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/default",
        discord_user_id="123456789012345678",
    )

    assert len(clips) == 2
    assert len(sent) == 2
    assert [call[0][1] for call in sent] == ["Motion detected", "Motion detected"]
    assert all(
        call[1]["image_attachment"] == b"first detection snapshot" for call in sent
    )

