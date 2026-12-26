import base64
import json

import cv2
import numpy as np

from haxdetector.models import MotionRegion, VlmConfig
from haxdetector.vlm import (
    ALLOWED_MOTION_TYPES,
    CONTACT_SHEET_PROMPT,
    DEFAULT_CLASSIFICATION_PROMPT,
    _JSON_RESPONSE_SPEC,
    _compute_motion_crop_box,
    build_motion_contact_sheet,
    classify_motion_frame,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_vlm_receives_one_resized_still_per_motion_window(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data)
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "motion_type": "person",
                            "confirmed": True,
                            "summary": "A person walks past the entrance.",
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    frame = np.zeros((600, 1200, 3), dtype=np.uint8)

    result = classify_motion_frame(
        frame,
        VlmConfig(base_url="http://ollama.test", max_image_width=960),
    )

    payload = captured["payload"]
    images = payload["messages"][0]["images"]
    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(images[0]), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert captured["url"] == "http://ollama.test/api/chat"
    assert captured["timeout"] == 30.0
    assert len(payload["messages"]) == 1
    assert len(images) == 1
    assert decoded.shape[:2] == (480, 960)
    assert result.confirmed
    assert result.motion_type == "person"
    assert result.summary == "A person walks past the entrance."


def test_nonimportant_motion_type_cannot_be_confirmed(monkeypatch):
    monkeypatch.setattr(
        "haxdetector.vlm.urllib.request.urlopen",
        lambda *_args, **_kwargs: FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "motion_type": "foliage_wind",
                            "confirmed": True,
                            "summary": "A bush moves in the wind.",
                        }
                    )
                }
            }
        ),
    )

    result = classify_motion_frame(
        np.zeros((64, 64, 3), dtype=np.uint8),
        VlmConfig(),
    )

    assert not result.confirmed
    assert result.motion_type == "foliage_wind"


def test_contact_sheet_highlights_motion_and_uses_temporal_prompt(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "motion_type": "vehicle",
                            "confirmed": True,
                            "summary": "A car pulls into the driveway.",
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    before = np.zeros((200, 400, 3), dtype=np.uint8)
    peak = before.copy()
    peak[80:140, 160:240] = 255
    after = before.copy()
    region = MotionRegion(1.0, 160, 80, 240, 140, 400, 200)

    sheet = build_motion_contact_sheet(
        before,
        peak,
        after,
        motion_regions=(region,),
        max_width=640,
    )
    # Cropped region keeps natural aspect ratio (~4:3 -> 480x640 across 2x2 grid).
    assert sheet.shape == (480, 640, 3)

    full_sheet = build_motion_contact_sheet(
        before,
        peak,
        after,
        motion_regions=(region,),
        max_width=640,
        crop_to_motion=False,
    )
    assert full_sheet.shape == (320, 640, 3)

    result = classify_motion_frame(
        sheet,
        VlmConfig(max_image_width=640),
        is_contact_sheet=True,
    )
    assert result.confirmed
    assert captured["payload"]["messages"][0]["content"].startswith(
        CONTACT_SHEET_PROMPT
    )


def test_contact_sheet_crops_out_distant_static_objects():
    before = np.zeros((400, 800, 3), dtype=np.uint8)
    # Bright static "parked car" on the far right side of the frame.
    before[150:380, 600:780] = (0, 255, 0)
    peak = before.copy()
    after = before.copy()
    # Small motion on the far left side of the frame.
    peak[180:240, 40:100] = (255, 255, 255)
    region = MotionRegion(1.0, 40, 180, 100, 240, 800, 400)

    cx1, cy1, cx2, cy2 = _compute_motion_crop_box(800, 400, (region,))
    assert cx2 < 600  # Parked car on the right is completely excluded.
    assert cx1 <= 40 and cy1 <= 180 and cy2 >= 240

    sheet = build_motion_contact_sheet(
        before,
        peak,
        after,
        motion_regions=(region,),
        max_width=640,
        crop_to_motion=True,
    )
    # BEFORE panel (top-left, below header bar) should have no green parked car pixels.
    before_panel = sheet[30 : sheet.shape[0] // 2, 0 : sheet.shape[1] // 2]
    assert int(before_panel[:, :, 1].max()) == 0


def test_response_schema_toggles_custom_fields(monkeypatch):
    captured = []

    def fake_urlopen(request, timeout):
        captured.append(json.loads(request.data))
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "motion_type": "person",
                            "confirmed": True,
                            "summary": "Person at door.",
                            "bbox": None,
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    classify_motion_frame(frame, VlmConfig())
    base_schema = captured[0]["format"]
    assert base_schema["type"] == "object"
    assert base_schema["additionalProperties"] is False
    assert base_schema["properties"]["motion_type"]["enum"] == list(ALLOWED_MOTION_TYPES)
    assert "summary" in base_schema["properties"]
    assert "bbox" in base_schema["properties"]
    assert "custom_answer" not in base_schema["properties"]
    assert "custom_match" not in base_schema["properties"]

    classify_motion_frame(frame, VlmConfig(), custom_prompt="Is the gate open?")
    custom_schema = captured[1]["format"]
    assert custom_schema["additionalProperties"] is False
    assert "custom_answer" in custom_schema["properties"]
    assert "custom_match" in custom_schema["properties"]
    assert "custom_answer" in custom_schema["required"]
    assert "custom_match" in custom_schema["required"]


def test_custom_default_and_camera_prompts_append_locked_spec(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "motion_type": "vehicle",
                            "confirmed": True,
                            "summary": "A van pulls up.",
                            "bbox": [100, 200, 500, 600],
                            "custom_answer": "Delivery van visible.",
                            "custom_match": True,
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    result = classify_motion_frame(
        np.zeros((100, 200, 3), dtype=np.uint8),
        VlmConfig(default_prompt="Custom base instructions."),
        custom_prompt="Is it a delivery van?",
    )

    content = captured["payload"]["messages"][0]["content"]
    assert content.startswith("Custom base instructions.")
    assert "Is it a delivery van?" in content
    assert _JSON_RESPONSE_SPEC in content
    assert result.summary == "A van pulls up."
    assert result.custom_answer == "Delivery van visible."
    assert result.custom_match is True


def test_bbox_scaling_and_invalid_bbox_handling(monkeypatch):
    responses = [
        {"motion_type": "person", "confirmed": True, "summary": "Ok", "bbox": [100, 250, 600, 750]},
        {"motion_type": "person", "confirmed": True, "summary": "Bad", "bbox": [500, 500, 400, 600]},
        {"motion_type": "person", "confirmed": True, "summary": "Bool", "bbox": [True, 0, 100, 100]},
        {"motion_type": "person", "confirmed": True, "summary": "Missing"},
    ]
    idx = {"i": 0}

    def fake_urlopen(*_args, **_kwargs):
        item = responses[idx["i"]]
        idx["i"] += 1
        return FakeResponse({"message": {"content": json.dumps(item)}})

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    frame = np.zeros((400, 800, 3), dtype=np.uint8)

    r1 = classify_motion_frame(frame, VlmConfig())
    assert r1.bbox == (80, 100, 480, 300)
    assert classify_motion_frame(frame, VlmConfig()).bbox is None
    assert classify_motion_frame(frame, VlmConfig()).bbox is None
    assert classify_motion_frame(frame, VlmConfig()).bbox is None


def test_custom_match_and_unknown_motion_type_fallback(monkeypatch):
    responses = [
        {
            "motion_type": "mystery_blob",
            "confirmed": True,
            "summary": "Unknown",
            "bbox": None,
            "custom_answer": "Unsure",
            "custom_match": "yes",
        },
        {
            "motion_type": "pet",
            "confirmed": True,
            "summary": "Cat",
            "bbox": None,
            "custom_answer": "No collar",
            "custom_match": False,
        },
    ]
    idx = {"i": 0}

    def fake_urlopen(*_args, **_kwargs):
        item = responses[idx["i"]]
        idx["i"] += 1
        return FakeResponse({"message": {"content": json.dumps(item)}})

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    r1 = classify_motion_frame(frame, VlmConfig(), custom_prompt="Has collar?")
    assert r1.motion_type == "other"
    assert r1.confirmed is False
    assert r1.custom_match is None

    r2 = classify_motion_frame(frame, VlmConfig(), custom_prompt="Has collar?")
    assert r2.motion_type == "pet"
    assert r2.custom_match is False


def test_blank_default_prompt_falls_back_to_builtin(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {"motion_type": "other", "confirmed": False, "summary": "Fallback", "bbox": None}
                    )
                }
            }
        )

    monkeypatch.setattr("haxdetector.vlm.urllib.request.urlopen", fake_urlopen)
    classify_motion_frame(
        np.zeros((64, 64, 3), dtype=np.uint8),
        VlmConfig(default_prompt="   \n  "),
    )

    assert captured["payload"]["messages"][0]["content"].startswith(
        DEFAULT_CLASSIFICATION_PROMPT
    )
