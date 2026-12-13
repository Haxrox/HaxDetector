from datetime import timedelta
from pathlib import Path

import numpy as np

from haxdetector.models import (
    DetectorConfig,
    MotionEvent,
    MotionRegion,
    ObjectDetection,
    VideoAnalysis,
    VlmClassification,
    VlmConfig,
)
import haxdetector.processor as processor


def _source_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    source_root = tmp_path / "input" / "Source One"
    source = source_root / "2026-07-19" / "Source One-00-28-01.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"untouched source")
    motion_root = tmp_path / "motion" / "Source One"
    return source_root, source, motion_root


def _install_video_tools(monkeypatch, sent, extract_calls=None):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    if extract_calls is None:
        extract_calls = []

    def fake_extract(_source, destination, start_seconds, end_seconds, *args):
        destination.parent.mkdir(parents=True, exist_ok=True)
        extract_calls.append((destination, start_seconds, end_seconds, args))
        duration = end_seconds - start_seconds
        destination.write_bytes(b"v" * max(100, int(duration * 100)))

    def fake_send(*args, **kwargs):
        video_path = kwargs.get("video_attachment")
        sent.append(
            {
                "args": args,
                "kwargs": kwargs,
                "video_exists_during_send": (
                    video_path.exists() if video_path is not None else False
                ),
                "video_bytes_during_send": (
                    video_path.read_bytes() if video_path is not None else None
                ),
            }
        )

    monkeypatch.setattr(processor, "extract_clip", fake_extract)
    monkeypatch.setattr(processor, "extract_frame", lambda *_args: frame.copy())
    monkeypatch.setattr(processor, "draw_detections", lambda image, _items: image)
    monkeypatch.setattr(processor, "draw_motion_regions", lambda image, _items: image)
    monkeypatch.setattr(processor, "encode_jpeg", lambda _frame: b"annotated snapshot")
    monkeypatch.setattr(processor, "send_embed", fake_send)
    return extract_calls


def _field_values(sent_item):
    return {
        name: value
        for name, value, _inline in sent_item["args"][2]
    }


def test_no_motion_sends_no_embed_or_clip(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(120.0, 0.0012, ()),
    )
    _install_video_tools(monkeypatch, sent)

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(motion_threshold=0.003),
        "https://example.test/default",
        input_webhook_url="https://example.test/source-one",
    )

    assert clips == ()
    assert sent == []
    assert source.read_bytes() == b"untouched source"
    assert not motion_root.exists()


def test_important_motion_embed_contains_boxes_and_temporary_video(
    tmp_path, monkeypatch
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    detections = (
        ObjectDetection(105.0, "person", 0.91, 120, 80, 240, 300, 1920, 1080),
        ObjectDetection(106.0, "car", 0.99, 300, 80, 500, 220, 1920, 1080),
    )
    motion_regions = (MotionRegion(105.0, 100, 60, 250, 320, 1920, 1080),)
    analysis_calls = []

    def fake_analyze(*args):
        analysis_calls.append(args)
        return VideoAnalysis(
            300.0,
            0.04,
            (MotionEvent(100.0, 110.0, 0.04, 105.0),),
            detections,
            motion_regions,
        )

    monkeypatch.setattr(processor, "analyze_video", fake_analyze)
    extract_calls = _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(
            True,
            "person",
            "A person crosses the entrance.",
        ),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/default",
        input_webhook_url="https://example.test/source-one",
        object_confidence_threshold=0.91,
        discord_user_id="123456789012345678",
        vlm_config=VlmConfig(enabled=True),
    )

    assert len(clips) == 1
    assert clips[0].read_bytes()
    assert set(clips[0].read_bytes()) == {ord("v")}
    assert analysis_calls[0][-1] == 0.91
    assert len(sent) == 1
    message = sent[0]
    assert message["args"][1] == "Motion detected"
    assert message["kwargs"]["mention_user_id"] == "123456789012345678"
    assert message["kwargs"]["image_attachment"] == b"annotated snapshot"
    assert message["video_exists_during_send"]
    assert message["video_bytes_during_send"]
    assert not message["kwargs"]["video_attachment"].exists()

    fields = _field_values(message)
    source_start = processor.source_start_time(source)
    assert fields["Input clip"] == str(
        Path(source_root.name) / source.relative_to(source_root)
    )
    assert fields["Output clip"] == str(clips[0].relative_to(motion_root.parent))
    assert fields["Event start"] == (
        source_start + timedelta(seconds=100)
    ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    assert fields["Detected types"] == "car (99%), person (91%)"
    assert "car at +66.0s: (300,80)-(500,220), 99%" in fields["Bounding boxes"]
    assert "motion at +65.0s: (100,60)-(250,320)" in fields["Bounding boxes"]
    assert fields["Motion type"] == "Person"
    assert fields["AI summary"] == "A person crosses the entrance."
    assert "Discord motion clip" in fields

    archive_calls = [call for call in extract_calls if call[0] == clips[0]]
    assert len(archive_calls) == 1
    assert tuple(item.label for item in archive_calls[0][3][1]) == ("person", "car")
    assert archive_calls[0][3][3] == motion_regions


def test_false_positive_sends_embed_and_clip_without_ping_or_archive(
    tmp_path, monkeypatch
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    region = MotionRegion(105.0, 10, 20, 50, 60, 64, 64)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01, 105.0),),
            motion_regions=(region,),
        ),
    )
    extract_calls = _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(
            False,
            "foliage_wind",
            "Wind moves the bushes.",
        ),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        discord_user_id="123456789012345678",
        vlm_config=VlmConfig(enabled=True, suppress_false_positives=True),
    )

    assert clips == ()
    assert len(sent) == 1
    message = sent[0]
    assert message["args"][1] == "Motion detected (unconfirmed)"
    assert message["kwargs"]["mention_user_id"] is None
    assert message["kwargs"]["image_attachment"] == b"annotated snapshot"
    assert message["video_exists_during_send"]
    assert not message["kwargs"]["video_attachment"].exists()
    fields = _field_values(message)
    assert fields["Motion type"] == "Foliage Wind"
    assert fields["AI summary"] == "Wind moves the bushes."
    assert fields["Output clip"] == "Clip saving suppressed for unconfirmed motion"
    assert "motion at +65.0s: (10,20)-(50,60)" in fields["Bounding boxes"]
    assert not any(call[0].parent == motion_root for call in extract_calls)


def test_discord_clip_duration_is_adjusted_to_fit_attachment_budget(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    calls = []

    def fake_extract(_source, destination, start, end, *args):
        duration = end - start
        calls.append((duration, args[-2], args[-1]))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"x" * int(duration * 700_000))

    monkeypatch.setattr(processor, "extract_clip", fake_extract)
    window = processor.MotionWindow(
        clip_start_seconds=0.0,
        clip_end_seconds=200.0,
        event_start_seconds=10.0,
        event_end_seconds=90.0,
        peak_score=0.1,
        event_count=1,
        missing_pre_roll=False,
        missing_post_roll=False,
        peak_timestamp_seconds=50.0,
    )

    result = processor._encode_discord_clip(
        tmp_path / "temporary",
        source,
        window,
        duration_seconds=200.0,
        detections=(),
        motion_regions=(),
        ffmpeg="ffmpeg",
        object_sample_fps=2.0,
    )

    assert result is not None
    path, duration, size = result
    assert path.exists()
    assert 3.0 < duration < processor.DISCORD_CLIP_MAX_SECONDS
    assert size <= processor.DISCORD_CLIP_MAX_BYTES
    assert size > processor.DISCORD_CLIP_MAX_BYTES * 0.75
    assert any(width == 1280 and crf == 28 for _, width, crf in calls)


def test_each_motion_window_gets_a_separate_embed(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    detections = tuple(
        ObjectDetection(timestamp, "person", 0.95, 10, 10, 50, 70, 100, 100)
        for timestamp in (105.0, 305.0)
    )
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args: VideoAnalysis(
            500.0,
            0.02,
            (
                MotionEvent(100.0, 110.0, 0.02, 105.0),
                MotionEvent(300.0, 310.0, 0.02, 305.0),
            ),
            detections,
        ),
    )
    _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(True, "person", "Person."),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/default",
        discord_user_id="123456789012345678",
        vlm_config=VlmConfig(enabled=True),
    )

    assert len(clips) == 2
    assert len(sent) == 2
    assert [message["args"][1] for message in sent] == [
        "Motion detected",
        "Motion detected",
    ]
    assert all(message["video_exists_during_send"] for message in sent)
    assert all(
        not message["kwargs"]["video_attachment"].exists() for message in sent
    )
