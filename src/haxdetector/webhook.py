import json
import shutil
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable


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
    if image_attachment is None:
        data = json.dumps(payload).encode("utf-8")
        content_type = "application/json"
    else:
        filename = "detection.jpg"
        embed["image"] = {"url": f"attachment://{filename}"}
        boundary = f"HaxDetector{uuid.uuid4().hex}"
        separator = f"--{boundary}\r\n".encode("ascii")
        data = b"".join(
            (
                separator,
                b'Content-Disposition: form-data; name="payload_json"\r\n',
                b"Content-Type: application/json\r\n\r\n",
                json.dumps(payload).encode("utf-8"),
                b"\r\n",
                separator,
                (
                    'Content-Disposition: form-data; name="files[0]"; '
                    f'filename="{filename}"\r\n'
                ).encode("ascii"),
                b"Content-Type: image/jpeg\r\n\r\n",
                image_attachment,
                b"\r\n",
                f"--{boundary}--\r\n".encode("ascii"),
            )
        )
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

