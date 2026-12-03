from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from scripts import test_webhook


WEBHOOK_URL = "https://discord.com/api/webhooks/123456/private-token"
INPUT_WEBHOOK_URL = "https://discord.com/api/webhooks/789012/input-token"


def test_validate_webhook_url_rejects_non_discord_host():
    with pytest.raises(ValueError, match="HTTPS Discord webhook URL"):
        test_webhook.validate_webhook_url(
            "https://example.com/api/webhooks/123/token",
            "motion_webhook_url",
        )


def test_resolve_targets_routes_input_webhooks_and_uses_default_fallback():
    config = {
        "default_webhook_url": WEBHOOK_URL,
        "input_dirs": [
            {"dir": "/inputs/source-one", "webhook": INPUT_WEBHOOK_URL},
            {"dir": "/inputs/source-two"},
        ],
    }

    assert test_webhook.resolve_targets(config, "default") == [
        ("default", WEBHOOK_URL)
    ]
    assert test_webhook.resolve_targets(config, "default", "/inputs/source-one") == [
        ("input /inputs/source-one", INPUT_WEBHOOK_URL)
    ]
    assert test_webhook.resolve_targets(config, "default", "/inputs/source-two") == [
        ("input /inputs/source-two", WEBHOOK_URL)
    ]
    assert test_webhook.resolve_targets(config, "both") == [
        ("default", WEBHOOK_URL),
        ("input /inputs/source-one", INPUT_WEBHOOK_URL),
    ]


def test_resolve_targets_uses_legacy_motion_url_as_default():
    assert test_webhook.resolve_targets(
        {
            "motion_webhook_url": WEBHOOK_URL,
            "no_motion_webhook_url": INPUT_WEBHOOK_URL,
        },
        "no-motion",
    ) == [("no-motion", WEBHOOK_URL)]


def test_urllib_reports_cloudflare_details_without_exposing_token(
    monkeypatch, capsys
):
    def fake_urlopen(_request, timeout):
        raise HTTPError(
            WEBHOOK_URL,
            403,
            "Forbidden",
            {"Server": "cloudflare", "CF-Ray": "abc123"},
            BytesIO(b"Error 1010: blocked client"),
        )

    monkeypatch.setattr(test_webhook.urllib.request, "urlopen", fake_urlopen)

    succeeded = test_webhook.send_with_urllib(WEBHOOK_URL, "motion", 5)

    output = capsys.readouterr().out
    assert not succeeded
    assert "HTTP 403" in output
    assert "cf-ray" in output
    assert "Error 1010" in output
    assert "private-token" not in output


def test_urllib_sends_test_embed_with_non_ping_mentions(monkeypatch, capsys):
    captured = {}

    class Response:
        status = 204
        headers = {"Server": "cloudflare", "CF-Ray": "def456"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _size):
            return b""

    def fake_urlopen(request, timeout):
        captured["user_agent"] = request.get_header("User-agent")
        captured["payload"] = test_webhook.json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(test_webhook.urllib.request, "urlopen", fake_urlopen)

    succeeded = test_webhook.send_with_urllib(WEBHOOK_URL, "motion", 7)

    assert succeeded
    assert captured["user_agent"] == "HaxDetector/0.1.0"
    assert captured["payload"]["allowed_mentions"] == {"parse": []}
    assert captured["payload"]["embeds"][0]["title"] == "HaxDetector webhook test"
    assert captured["timeout"] == 7
    assert "HTTP 204" in capsys.readouterr().out


def test_discord_py_client_uses_timeout_and_closes_session(capsys):
    captured = {}

    class FakeSession:
        def request(self, method, url, **kwargs):
            captured["timeout"] = kwargs["timeout"]

        def close(self):
            captured["closed"] = True

    class FakeWebhook:
        def __init__(self, session):
            self.session = session

        def send(self, **kwargs):
            captured["send_kwargs"] = kwargs
            self.session.request("POST", "https://discord.com/api/webhooks")
            return SimpleNamespace(id=123)

    class FakeSyncWebhook:
        @staticmethod
        def from_url(url, *, session):
            captured["webhook_url"] = url
            return FakeWebhook(session)

    class FakeEmbed:
        def __init__(self, **kwargs):
            captured["embed"] = kwargs

    class FakeAllowedMentions:
        @staticmethod
        def none():
            return "no mentions"

    class FakeHTTPException(Exception):
        pass

    fake_discord = SimpleNamespace(
        SyncWebhook=FakeSyncWebhook,
        Embed=FakeEmbed,
        AllowedMentions=FakeAllowedMentions,
        HTTPException=FakeHTTPException,
    )
    fake_requests = SimpleNamespace(
        Session=FakeSession,
        exceptions=SimpleNamespace(RequestException=OSError),
    )

    succeeded = test_webhook.send_with_discord_py(
        WEBHOOK_URL,
        "motion",
        9,
        fake_discord,
        fake_requests,
    )

    assert succeeded
    assert captured["timeout"] == 9
    assert captured["closed"]
    assert captured["send_kwargs"]["wait"] is True
    assert captured["send_kwargs"]["allowed_mentions"] == "no mentions"
    assert captured["embed"]["title"] == "HaxDetector webhook test"
    assert "private-token" not in capsys.readouterr().out


def test_discord_py_reports_invalid_webhook_url_without_echoing_it(capsys):
    class FakeSession:
        def close(self):
            pass

    class FakeSyncWebhook:
        @staticmethod
        def from_url(_url, *, session):
            raise ValueError("Invalid webhook URL given.")

    fake_discord = SimpleNamespace(
        SyncWebhook=FakeSyncWebhook,
        Embed=lambda **_kwargs: None,
    )
    fake_requests = SimpleNamespace(Session=FakeSession)

    succeeded = test_webhook.send_with_discord_py(
        WEBHOOK_URL,
        "motion",
        9,
        fake_discord,
        fake_requests,
    )

    assert not succeeded
    output = capsys.readouterr().out
    assert "invalid webhook URL format" in output
    assert "private-token" not in output
