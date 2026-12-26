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


def _source_tree(
    tmp_path: Path,
    input_name: str = "Source One",
) -> tuple[Path, Path, Path]:
    source_root = tmp_path / "input" / input_name
    source = source_root / "2026-07-19" / "Source One-00-28-01.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"untouched source")
    motion_root = tmp_path / "motion" / input_name
    return source_root, source, motion_root


def _install_video_tools(monkeypatch, sent, extract_calls=None):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    if extract_calls is None:
        extract_calls = []

    def fake_extract(_source, destination, start_seconds, end_seconds, *args, **_kwargs):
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
        lambda *_args, **_kwargs: VideoAnalysis(120.0, 0.0012, ()),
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
    detector_config = DetectorConfig(sample_fps=6.0)
    object_sample_fps = 2.0
    detections = (
        ObjectDetection(105.0, "person", 0.91, 120, 80, 240, 300, 1920, 1080),
        ObjectDetection(106.0, "car", 0.99, 300, 80, 500, 220, 1920, 1080),
    )
    motion_regions = (MotionRegion(105.0, 100, 60, 250, 320, 1920, 1080),)
    analysis_calls = []

    def fake_analyze(*args, **_kwargs):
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
    vlm_calls = []

    def fake_classify(*args, **kwargs):
        vlm_calls.append((args, kwargs))
        return VlmClassification(
            True,
            "person",
            "A person crosses the entrance.",
        )

    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        fake_classify,
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        detector_config,
        "https://example.test/default",
        input_webhook_url="https://example.test/source-one",
        object_confidence_threshold=0.91,
        object_sample_fps=object_sample_fps,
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
    event_priority = processor.effective_event_priority(
        detections,
        VlmClassification(True, "person", "A person crosses the entrance."),
    )
    assert clips[0].name.startswith(f"P{int(event_priority)}-")
    assert source_root.name not in clips[0].name
    assert "_motion-" in clips[0].name
    assert clips[0].name.endswith("-01.mp4")
    assert fields["Input clip"] == str(
        Path(source_root.name) / source.relative_to(source_root)
    )
    assert fields["Output clip"] == str(clips[0].relative_to(motion_root.parent))
    assert fields["Event start"] == (
        source_start + timedelta(seconds=100)
    ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    for removed in (
        "Motion score",
        "Motion threshold",
        "Bounding boxes",
        "Detected types",
        "Clip coverage",
    ):
        assert removed not in fields
    assert vlm_calls[0][1]["stage1_hint"] is None
    assert fields["Motion type"] == "Person"
    assert fields["AI summary"] == "A person crosses the entrance."
    assert "Discord motion clip" in fields

    archive_calls = [call for call in extract_calls if call[0] == clips[0]]
    assert len(archive_calls) == 1
    assert tuple(item.label for item in archive_calls[0][3][1]) == ("person", "car")
    assert archive_calls[0][3][2] == 1.0 / object_sample_fps
    assert archive_calls[0][3][3] == motion_regions
    assert archive_calls[0][3][4] == 1.0 / detector_config.sample_fps
    discord_calls = [call for call in extract_calls if call[0] != clips[0]]
    assert discord_calls
    assert all(call[3][2] == 1.0 / object_sample_fps for call in discord_calls)
    assert all(
        call[3][4] == 1.0 / detector_config.sample_fps for call in discord_calls
    )


def test_camera_noise_sends_embed_and_discord_clip_without_ping_or_archive(
    tmp_path, monkeypatch
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    region = MotionRegion(105.0, 10, 20, 50, 60, 64, 64)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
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
            "camera_noise",
            "Rain creates movement near the lens.",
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
    assert message["args"][1] == "Motion detected"
    assert message["kwargs"]["mention_user_id"] is None
    assert message["kwargs"]["image_attachment"] == b"annotated snapshot"
    assert message["video_exists_during_send"]
    assert not message["kwargs"]["video_attachment"].exists()
    fields = _field_values(message)
    assert fields["Motion type"] == "Camera Noise"
    assert fields["AI summary"] == "Rain creates movement near the lens."
    assert fields["Output clip"] == "Clip saving suppressed for unconfirmed motion"
    for removed in (
        "Motion score",
        "Motion threshold",
        "Bounding boxes",
        "Detected types",
        "Clip coverage",
    ):
        assert removed not in fields
    assert not any(call[0].parent == motion_root for call in extract_calls)


def test_foliage_wind_is_ignored_for_all_cameras(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    extract_calls = _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01, 105.0),),
        ),
    )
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
        vlm_config=VlmConfig(
            enabled=True,
            suppress_false_positives=False,
            ignored_motion_types=("foliage_wind",),
        ),
    )

    assert clips == ()
    assert sent == []
    assert extract_calls == []
    assert not tuple(motion_root.rglob("*.mp4"))


def test_lighting_shadow_is_ignored_for_garage_camera(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(
        tmp_path,
        "Essential Spotlight - Garage",
    )
    sent = []
    extract_calls = _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01, 105.0),),
        ),
    )
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(
            False,
            "lighting_shadow",
            "A moving shadow crosses the garage floor.",
        ),
    )

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        ignored_motion_types=("lighting_shadow",),
        vlm_config=VlmConfig(
            enabled=True,
            suppress_false_positives=False,
            ignored_motion_types=("foliage_wind",),
        ),
    )

    assert clips == ()
    assert sent == []
    assert extract_calls == []
    assert not tuple(motion_root.rglob("*.mp4"))


def test_unclassified_motion_saves_local_and_discord_clips_without_ping(
    tmp_path,
    monkeypatch,
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01, 105.0),),
        ),
    )
    _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(
            False,
            "unverified",
            "VLM verification unavailable.",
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

    assert len(clips) == 1
    assert clips[0].is_file()
    assert len(sent) == 1
    message = sent[0]
    assert message["args"][1] == "Motion detected"
    assert message["kwargs"]["mention_user_id"] is None
    assert message["video_exists_during_send"]
    assert _field_values(message)["Motion type"] == "Unverified"
    assert _field_values(message)["Output clip"] != "Clip saving suppressed for unconfirmed motion"


def test_discord_embed_is_skipped_when_motion_clip_cannot_be_encoded(
    tmp_path,
    monkeypatch,
):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.01,
            (MotionEvent(100.0, 110.0, 0.01, 105.0),),
        ),
    )
    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(True, "person", "A person."),
    )
    monkeypatch.setattr(processor, "_encode_discord_clip", lambda *_args, **_kwargs: None)

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        vlm_config=VlmConfig(enabled=True),
    )

    assert len(clips) == 1
    assert clips[0].is_file()
    assert sent == []


def test_discord_clip_duration_is_adjusted_to_fit_attachment_budget(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    calls = []

    def fake_extract(_source, destination, start, end, *args, **_kwargs):
        duration = end - start
        calls.append((start, end, args[-2], args[-1]))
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
        target_timestamp_seconds=80.0,
    )

    assert result is not None
    path, duration, size = result
    assert path.exists()
    assert 3.0 < duration < processor.DISCORD_CLIP_MAX_SECONDS
    assert size <= processor.DISCORD_CLIP_MAX_BYTES
    assert size > processor.DISCORD_CLIP_MAX_BYTES * 0.75
    assert all(start == 10.0 for start, _end, _, _ in calls)
    assert calls[0][:2] == (10.0, 13.0)
    assert any(width == 1280 and crf == 28 for _, _, width, crf in calls)


def test_allowed_motion_types_only_records_and_sends_matching_confirmed_vlm(
    tmp_path, monkeypatch
):
    source_root, source, motion_root = _source_tree(tmp_path, "Arlo2 - Entrance")
    sent = []
    extract_calls = _install_video_tools(monkeypatch, sent)
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.05,
            (MotionEvent(100.0, 110.0, 0.05, 105.0),),
        ),
    )

    for vlm_response in (
        VlmClassification(False, "lighting_shadow", "Shadow moved."),
        VlmClassification(False, "unverified", "VLM timed out."),
        VlmClassification(True, "animal", "A cat walked by."),
    ):
        monkeypatch.setattr(
            processor,
            "classify_motion_frame",
            lambda *_args, _resp=vlm_response, **_kwargs: _resp,
        )
        clips = processor.process_video(
            source_root,
            motion_root,
            source,
            DetectorConfig(),
            "https://example.test/motion",
            allowed_motion_types=("person", "vehicle"),
            vlm_config=VlmConfig(enabled=True),
        )
        assert clips == ()
        assert sent == []
        assert extract_calls == []

    monkeypatch.setattr(
        processor,
        "classify_motion_frame",
        lambda *_args, **_kwargs: VlmClassification(
            True, "person", "A person walked up to the door."
        ),
    )
    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/motion",
        allowed_motion_types=("person", "vehicle"),
        vlm_config=VlmConfig(enabled=True),
    )
    assert len(clips) == 1
    assert len(sent) == 1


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
        lambda *_args, **_kwargs: VideoAnalysis(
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


def test_motion_type_omitted_when_vlm_not_run(tmp_path, monkeypatch):
    source_root, source, motion_root = _source_tree(tmp_path)
    sent = []
    detections = (
        ObjectDetection(105.0, "person", 0.95, 10, 10, 50, 70, 100, 100),
    )
    monkeypatch.setattr(
        processor,
        "analyze_video",
        lambda *_args, **_kwargs: VideoAnalysis(
            300.0,
            0.02,
            (MotionEvent(100.0, 110.0, 0.02, 105.0),),
            detections,
        ),
    )
    _install_video_tools(monkeypatch, sent)

    clips = processor.process_video(
        source_root,
        motion_root,
        source,
        DetectorConfig(),
        "https://example.test/default",
        vlm_config=None,
    )

    assert len(clips) == 1
    assert len(sent) == 1
    fields = _field_values(sent[0])
    assert "Motion type" not in fields
    for removed in (
        "Motion score",
        "Motion threshold",
        "Bounding boxes",
        "Detected types",
        "Clip coverage",
    ):
        assert removed not in fields
