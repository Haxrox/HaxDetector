import base64
import json

import cv2
import numpy as np

from haxdetector.models import VlmConfig
from haxdetector.vlm import classify_motion_frame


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
