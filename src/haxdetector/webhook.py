import json
import logging
import shutil
import uuid
import urllib.error
import urllib.parse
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

    response_body = _post_webhook(
        webhook_url,
        payload,
        attachments,
        timeout,
        wait_for_message=video_attachment is not None,
    )
    if video_attachment is not None:
        message_id = _extract_message_id(response_body)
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
            if message_id is None:
                logger.error(
                    "Motion video upload failed and Discord returned no message ID, "
                    "so the unmatched embed could not be removed"
                )
            else:
                try:
                    _delete_webhook_message(webhook_url, message_id, timeout)
                except Exception as cleanup_error:
                    logger.error(
                        "Motion video upload failed and the embed could not be removed "
                        "(cleanup error type: %s)",
                        type(cleanup_error).__name__,
                    )
                else:
                    logger.warning(
                        "Motion video upload failed; removed the unmatched Discord embed"
                    )
            raise RuntimeError("Discord motion video upload failed") from error


def _extract_message_id(response_body: bytes) -> str | None:
    try:
        message = json.loads(response_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    message_id = message.get("id") if isinstance(message, dict) else None
    if isinstance(message_id, (int, str)) and str(message_id).isdigit():
        return str(message_id)
    return None


def _delete_webhook_message(
    webhook_url: str,
    message_id: str,
    timeout: float,
) -> None:
    parts = urllib.parse.urlsplit(webhook_url)
    message_path = (
        f"{parts.path.rstrip('/')}/messages/"
        f"{urllib.parse.quote(message_id, safe='')}"
    )
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    delete_url = urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            message_path,
            urllib.parse.urlencode([(key, value) for key, value in query if key != "wait"]),
            parts.fragment,
        )
    )
    request = urllib.request.Request(
        delete_url,
        headers={"User-Agent": "HaxDetector/0.1.0"},
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(
                    f"Discord webhook message deletion returned HTTP {response.status}"
                )
    except urllib.error.HTTPError as error:
        error.close()
        raise RuntimeError(
            f"Discord webhook message deletion returned HTTP {error.code}"
        ) from error


def _post_webhook(
    webhook_url: str,
    payload: dict[str, object],
    attachments: list[tuple[str, str, bytes]],
    timeout: float,
    wait_for_message: bool = False,
) -> bytes:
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

    request_url = webhook_url
    if wait_for_message:
        parts = urllib.parse.urlsplit(webhook_url)
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        query = [(key, value) for key, value in query if key != "wait"]
        query.append(("wait", "true"))
        request_url = urllib.parse.urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                parts.path,
                urllib.parse.urlencode(query),
                parts.fragment,
            )
        )

    request = urllib.request.Request(
        request_url,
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
            return response.read() if wait_for_message else b""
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

