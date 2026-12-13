import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from haxdetector.webhook import disk_usage_value, human_bytes, send_embed


def test_human_bytes_uses_readable_units():
    assert human_bytes(1024 * 1024) == "1.0 MB"


def test_disk_usage_includes_percent_and_used_over_total(tmp_path, monkeypatch):
    class Usage:
        total = 1000
        used = 250
        free = 750

    monkeypatch.setattr("haxdetector.webhook.shutil.disk_usage", lambda _path: Usage())

    assert disk_usage_value(tmp_path) == "25.0% used (250.0 B / 1000.0 B)"


def test_send_embed_posts_discord_embed(monkeypatch):
    captured = {}

    class Response:
        def __init__(self, status=204, body=b""):
            self.status = status
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["user_agent"] = request.get_header("User-agent")
        captured["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)
    send_embed(
        "https://discord.example/webhook",
        "No motion detected",
        [("Disk usage", "50.0% used (1 GB / 2 GB)", False)],
        color=0x5865F2,
    )

    assert captured["url"] == "https://discord.example/webhook"
    assert captured["user_agent"] == "HaxDetector/0.1.0"
    assert captured["payload"]["allowed_mentions"] == {"parse": [], "users": []}
    assert captured["payload"]["embeds"][0]["title"] == "No motion detected"
    assert captured["payload"]["embeds"][0]["fields"][0]["name"] == "Disk usage"


def test_send_embed_pings_only_configured_user(monkeypatch):
    captured = {}

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)
    send_embed(
        "https://discord.example/webhook",
        "Motion detected",
        [("Input", "Source One", True)],
        color=0xED4245,
        mention_user_id="123456789012345678",
    )

    assert captured["payload"]["content"] == "<@123456789012345678>"
    assert captured["payload"]["allowed_mentions"] == {
        "parse": [],
        "users": ["123456789012345678"],
    }


def test_send_embed_uploads_detection_snapshot(monkeypatch):
    captured = {}

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def fake_urlopen(request, timeout):
        captured["content_type"] = request.get_header("Content-type")
        captured["data"] = request.data
        return Response()

    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)
    send_embed(
        "https://discord.example/webhook",
        "Motion detected",
        [("Input", "Source One", True)],
        color=0xED4245,
        image_attachment=b"fake-jpeg-data",
    )

    assert captured["content_type"].startswith("multipart/form-data; boundary=")
    assert b'"url": "attachment://detection.jpg"' in captured["data"]
    assert b'filename="detection.jpg"' in captured["data"]
    assert b"fake-jpeg-data" in captured["data"]


def test_send_embed_posts_video_after_embed(tmp_path, monkeypatch):
    captured = []

    class Response:
        def __init__(self, status=204, body=b""):
            self.status = status
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return self.body

    def fake_urlopen(request, timeout):
        captured.append(
            {
                "content_type": request.get_header("Content-type"),
                "data": request.data,
                "method": request.get_method(),
                "url": request.full_url,
            }
        )
        if len(captured) == 1:
            return Response(200, b'{"id":"123456789012345678"}')
        return Response()

    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"fake-mp4-data")
    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)

    send_embed(
        "https://discord.example/webhook",
        "Motion detected",
        [("Motion type", "Person", True)],
        color=0xED4245,
        image_attachment=b"fake-jpeg-data",
        video_attachment=video_path,
        mention_user_id="123456789012345678",
    )

    assert len(captured) == 2
    embed_request, video_request = captured
    assert embed_request["content_type"].startswith("multipart/form-data; boundary=")
    assert "wait=true" in embed_request["url"]
    assert b'url": "attachment://detection.jpg"' in embed_request["data"]
    assert b'name="files[0]"; filename="detection.jpg"' in embed_request["data"]
    assert b"fake-jpeg-data" in embed_request["data"]
    assert b"<@123456789012345678>" in embed_request["data"]
    assert b"motion.mp4" not in embed_request["data"]

    assert video_request["content_type"].startswith("multipart/form-data; boundary=")
    assert b'filename="motion.mp4"' in video_request["data"]
    assert b"fake-mp4-data" in video_request["data"]
    assert b"Motion clip" in video_request["data"]
    assert b"123456789012345678" not in video_request["data"]
    assert video_request["method"] == "POST"


def test_video_follow_up_failure_removes_unmatched_embed(monkeypatch, tmp_path, caplog):
    calls = []

    class Response:
        def __init__(self, status=204, body=b""):
            self.status = status
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return self.body

    def fake_urlopen(request, timeout):
        calls.append((request.get_method(), request.full_url))
        if request.get_method() == "DELETE":
            return Response()
        if len([method for method, _url in calls if method == "POST"]) == 2:
            raise RuntimeError("video upload failed")
        if "wait=true" in request.full_url:
            return Response(200, b'{"id":"123456789012345678"}')
        return Response()

    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"fake-mp4-data")
    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="motion video upload failed"):
        send_embed(
            "https://discord.example/webhook",
            "Motion detected",
            [("Motion type", "Person", True)],
            color=0xED4245,
            video_attachment=video_path,
        )

    assert [method for method, _url in calls] == ["POST", "POST", "DELETE"]
    assert calls[-1][1].endswith("/messages/123456789012345678")
    assert "removed the unmatched Discord embed" in caplog.text


def test_send_embed_reports_discord_error_body_without_webhook_url(
    monkeypatch,
):
    webhook_url = "https://discord.example/webhook/private-token"

    def fake_urlopen(_request, timeout):
        raise HTTPError(
            webhook_url,
            403,
            "Forbidden",
            {
                "Server": "cloudflare",
                "CF-Ray": "abc123-YVR",
                "Content-Type": "text/html; charset=utf-8",
            },
            BytesIO(b'{"message":"Missing Access","code":50001}'),
        )

    monkeypatch.setattr("haxdetector.webhook.urllib.request.urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="HTTP 403") as error:
        send_embed(
            webhook_url,
            "Motion detected",
            [("Input", "Source One", True)],
            color=0xED4245,
        )

    assert "Missing Access" in str(error.value)
    assert "HTTP 403" in str(error.value)
    assert "cf-ray=abc123-YVR" in str(error.value)
    assert "server=cloudflare" in str(error.value)
    assert "private-token" not in str(error.value)

