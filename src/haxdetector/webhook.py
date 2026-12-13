import json
import logging
import shutil
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


def human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if amount < 1024 or unit == "PB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} PB"


def disk_usage_value(path: Path) -> str:
    usage = shutil.disk_usage(path)
    percent = usage.used / usage.total * 100 if usage.total else 0.0
    return (
        f"{percent:.1f}% used "
        f"({human_bytes(usage.used)} / {human_bytes(usage.total)})"
    )


def send_embed(
    webhook_url: str,
    title: str,
    fields: Iterable[tuple[str, str, bool]],
    color: int,
    image_attachment: bytes | None = None,
    timeout: float = 10.0,
    mention_user_id: str | None = None,
    video_attachment: Path | None = None,
) -> None:
    embed = {
        "title": title,
        "color": color,
        "fields": [
            {"name": name, "value": value[:1024] or "\u200b", "inline": inline}
            for name, value, inline in fields
        ],
    }
    payload = {
        "embeds": [embed],
        "allowed_mentions": {
            "parse": [],
            "users": [mention_user_id] if mention_user_id else [],
        },
    }
    if mention_user_id:
        payload["content"] = f"<@{mention_user_id}>"
    attachments: list[tuple[str, str, bytes]] = []
    if image_attachment is not None:
        attachments.append(("detection.jpg", "image/jpeg", image_attachment))
    if image_attachment is not None:
        embed["image"] = {"url": "attachment://detection.jpg"}

    _post_webhook(webhook_url, payload, attachments, timeout)

    if video_attachment is not None:
        try:
            _post_webhook(
                webhook_url,
                {
                    "content": "Motion clip",
                    "allowed_mentions": {"parse": [], "users": []},
                },
                [("motion.mp4", "video/mp4", video_attachment.read_bytes())],
                timeout,
            )
        except Exception as error:
            logger.warning("Discord embed sent, but motion video upload failed: %s", error)


def _post_webhook(
    webhook_url: str,
    payload: dict[str, object],
    attachments: list[tuple[str, str, bytes]],
    timeout: float,
) -> None:
    if not attachments:
        data = json.dumps(payload).encode("utf-8")
        content_type = "application/json"
    else:
        boundary = f"HaxDetector{uuid.uuid4().hex}"
        separator = f"--{boundary}\r\n".encode("ascii")
        parts = [
            separator,
            b'Content-Disposition: form-data; name="payload_json"\r\n',
            b"Content-Type: application/json\r\n\r\n",
            json.dumps(payload).encode("utf-8"),
            b"\r\n",
        ]
        for index, (filename, mime_type, file_bytes) in enumerate(attachments):
            parts.extend(
                [
                    separator,
                    (
                        f'Content-Disposition: form-data; name="files[{index}]"; '
                        f'filename="{filename}"\r\n'
                    ).encode("ascii"),
                    f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"),
                    file_bytes,
                    b"\r\n",
                ]
            )
        parts.append(f"--{boundary}--\r\n".encode("ascii"))
        data = b"".join(parts)
        content_type = f"multipart/form-data; boundary={boundary}"

    request = urllib.request.Request(
        webhook_url,
        data=data,
        headers={
            "Content-Type": content_type,
            "User-Agent": "HaxDetector/0.1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(
                    f"Discord webhook returned HTTP {response.status}"
                )
    except urllib.error.HTTPError as error:
        try:
            response_body = error.read(2048).decode("utf-8", errors="replace").strip()
        finally:
            error.close()
        response_headers = {
            str(name).lower(): value
            for name, value in (error.headers.items() if error.headers else ())
        }
        diagnostic_headers = ", ".join(
            f"{name}={response_headers[name]}"
            for name in ("server", "cf-ray", "content-type")
            if name in response_headers
        )
        header_details = f" ({diagnostic_headers})" if diagnostic_headers else ""
        details = f": {response_body}" if response_body else ""
        raise RuntimeError(
            f"Discord webhook returned HTTP {error.code}{header_details}{details}"
        ) from error

