#!/usr/bin/env python3
"""Send a diagnostic embed to a configured Discord webhook."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
WEBHOOK_KEYS = {
    "motion": "motion_webhook_url",
    "no-motion": "no_motion_webhook_url",
}
DISPLAY_HEADERS = ("server", "cf-ray", "content-type", "retry-after")
MAX_BODY_CHARS = 2048


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a test embed to one or both configured Discord webhooks."
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--target",
        choices=("motion", "no-motion", "both"),
        default="motion",
        help="Which configured webhook to test (default: motion).",
    )
    parser.add_argument(
        "--client",
        choices=("urllib", "discord-py", "both"),
        default="urllib",
        help="HTTP client to test; discord-py requires the webhook-test extra.",
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser.parse_args(argv)


def validate_webhook_url(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Configuration must contain a non-empty {key}.")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or parsed.hostname
        not in {"discord.com", "discordapp.com", "canary.discord.com"}
        or not parsed.path.startswith("/api/webhooks/")
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"{key} must be an HTTPS Discord webhook URL.")
    return value


def load_config(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
    except FileNotFoundError as error:
        raise ValueError(
            f"Config file not found: {path}. Copy config.example.json to config.json "
            "and add your webhook URLs."
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Config file is not valid JSON: {path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")
    return config


def _redact(value: str, webhook_url: str) -> str:
    return value.replace(webhook_url, "<redacted webhook URL>")


def _report_response(
    client: str,
    target: str,
    status: int,
    headers: Any,
    body: str,
    webhook_url: str,
) -> None:
    print(f"[{client}] {target}: HTTP {status}")
    normalized_headers = (
        {str(key).lower(): value for key, value in headers.items()}
        if headers
        else {}
    )
    for name in DISPLAY_HEADERS:
        if name in normalized_headers:
            print(f"  {name}: {json.dumps(str(normalized_headers[name]))}")
    safe_body = _redact(body, webhook_url)[:MAX_BODY_CHARS]
    if safe_body:
        print(f"  body: {json.dumps(safe_body)}")
    else:
        print("  body: <empty>")


def _test_embed_description(client: str) -> str:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"Webhook connectivity test via {client} at {timestamp}."


def send_with_urllib(webhook_url: str, target: str, timeout: float) -> bool:
    payload = {
        "embeds": [
            {
                "title": "HaxDetector webhook test",
                "description": _test_embed_description("urllib"),
                "color": 0x5865F2,
            }
        ],
        "allowed_mentions": {"parse": []},
    }
    request = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "HaxDetector/0.1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(MAX_BODY_CHARS + 1).decode(
                "utf-8", errors="replace"
            )
            _report_response(
                "urllib",
                target,
                response.status,
                response.headers,
                body,
                webhook_url,
            )
            return 200 <= response.status < 300
    except HTTPError as error:
        try:
            body = error.read(MAX_BODY_CHARS + 1).decode(
                "utf-8", errors="replace"
            )
            _report_response(
                "urllib",
                target,
                error.code,
                error.headers,
                body,
                webhook_url,
            )
        finally:
            error.close()
        return False
    except URLError as error:
        reason = _redact(str(error.reason), webhook_url)
        print(f"[urllib] {target}: network error: {reason}")
        return False


def send_with_discord_py(
    webhook_url: str,
    target: str,
    timeout: float,
    discord: Any,
    requests: Any,
) -> bool:
    embed = discord.Embed(
        title="HaxDetector webhook test",
        description=_test_embed_description("discord.py"),
        color=0x5865F2,
        timestamp=datetime.now(timezone.utc),
    )

    class TimeoutSession(requests.Session):
        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            kwargs.setdefault("timeout", timeout)
            return super().request(method, url, **kwargs)

    session = TimeoutSession()
    try:
        webhook = discord.SyncWebhook.from_url(webhook_url, session=session)
        try:
            message = webhook.send(
                embed=embed,
                allowed_mentions=discord.AllowedMentions.none(),
                wait=True,
            )
        except discord.HTTPException as error:
            response = getattr(error, "response", None)
            headers = getattr(response, "headers", {})
            body = str(getattr(error, "text", ""))
            _report_response(
                "discord.py",
                target,
                error.status,
                headers,
                body,
                webhook_url,
            )
            print(f"  Discord error code: {error.code}")
            return False
        except requests.exceptions.RequestException as error:
            print(
                "[discord.py] "
                f"{target}: network error ({type(error).__name__}): "
                f"{_redact(str(error), webhook_url)}"
            )
            return False
    except ValueError:
        print(f"[discord.py] {target}: invalid webhook URL format.")
        return False
    finally:
        session.close()

    message_id = getattr(message, "id", None)
    suffix = f" (message {message_id})" if message_id is not None else ""
    print(f"[discord.py] {target}: accepted{suffix}")
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.timeout <= 0:
        print("--timeout must be greater than zero.", file=sys.stderr)
        return 2

    try:
        config = load_config(args.config)
        selected_targets = (
            tuple(WEBHOOK_KEYS)
            if args.target == "both"
            else (args.target,)
        )
        webhooks = {
            target: validate_webhook_url(
                config.get(WEBHOOK_KEYS[target]), WEBHOOK_KEYS[target]
            )
            for target in selected_targets
        }
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    discord = None
    requests = None
    if args.client in {"discord-py", "both"}:
        try:
            import discord as discord_module
            import requests as requests_module
        except ImportError:
            print(
                "The discord-py client is not installed. Run "
                "'.venv/bin/python -m pip install -e \".[webhook-test]\"'.",
                file=sys.stderr,
            )
            return 2
        discord = discord_module
        requests = requests_module

    clients = ("urllib", "discord-py") if args.client == "both" else (args.client,)
    failures = 0
    for target, webhook_url in webhooks.items():
        for client in clients:
            if client == "urllib":
                succeeded = send_with_urllib(webhook_url, target, args.timeout)
            else:
                succeeded = send_with_discord_py(
                    webhook_url,
                    target,
                    args.timeout,
                    discord,
                    requests,
                )
            failures += not succeeded
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
