import base64
import json
import logging
import urllib.error
import urllib.request

import cv2
import numpy as np

from haxdetector.models import VlmClassification, VlmConfig

logger = logging.getLogger(__name__)

FALSE_POSITIVE_MOTION_TYPES = frozenset(
    {
        "foliage_wind",
        "lighting_shadow",
        "camera_noise",
    }
)
IMPORTANT_MOTION_TYPES = frozenset({"person", "vehicle", "animal", "package"})
MOTION_TYPES = IMPORTANT_MOTION_TYPES | FALSE_POSITIVE_MOTION_TYPES | {"other"}

CLASSIFICATION_PROMPT = (
    "You are a security camera motion classifier. Inspect this frame captured when motion was detected "
    "and classify what caused the motion. Only confirm an important security event involving "
    "a person, vehicle, animal, or package; routine or non-actionable motion must be unconfirmed.\n"
    "Choose exactly one motion_type from:\n"
    '- "person": human walking, standing, or partially visible\n'
    '- "vehicle": car, truck, van, motorcycle, or bicycle moving\n'
    '- "animal": dog, cat, bird, deer, raccoon, or other wildlife\n'
    '- "package": delivery item or box left/picked up\n'
    '- "foliage_wind": trees, bushes, grass, spiderwebs, or objects blowing in wind\n'
    '- "lighting_shadow": moving shadows, clouds, headlights, sun glare, or IR mode shift\n'
    '- "camera_noise": rain, snow, insects near lens, or video compression artifacts\n'
    '- "other": real physical motion that does not fit the categories above\n\n'
    'Respond ONLY with valid JSON: '
    '{"motion_type": "<category>", "confirmed": true or false, '
    '"summary": "<one concise sentence describing what is happening>"}'
)


def _encode_frame_for_vlm(frame: np.ndarray, max_width: int) -> str:
    height, width = frame.shape[:2]
    if max_width > 0 and width > max_width:
        resized_height = max(1, round(height * max_width / width))
        frame = cv2.resize(
            frame, (max_width, resized_height), interpolation=cv2.INTER_AREA
        )
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for VLM classification")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def classify_motion_frame(
    frame: np.ndarray,
    config: VlmConfig,
    stage1_hint: str | None = None,
) -> VlmClassification:
    encoded_image = _encode_frame_for_vlm(frame, config.max_image_width)
    prompt = CLASSIFICATION_PROMPT
    if stage1_hint:
        prompt += f"\nFast detector candidate hint (may be a false positive): {stage1_hint}"

    payload = {
        "model": config.model,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_predict": 140,
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [encoded_image],
            }
        ],
    }

    try:
        url = f"{config.base_url.rstrip('/')}/api/chat"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["message"]["content"].strip()
        parsed = json.loads(content)

        if not isinstance(parsed, dict):
            raise ValueError("Ollama response must be a JSON object")
        motion_type = str(parsed.get("motion_type", "unverified")).strip().lower()
        if motion_type not in MOTION_TYPES:
            raise ValueError(f"Unsupported motion type: {motion_type}")
        confirmed = (
            parsed.get("confirmed") is True
            and motion_type in IMPORTANT_MOTION_TYPES
        )
        summary = str(parsed.get("summary", "")).strip()[:1024]
        summary = summary or f"Classified as {motion_type}"

        return VlmClassification(
            confirmed=confirmed,
            motion_type=motion_type,
            summary=summary,
        )
    except urllib.error.HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace").strip()
        logger.warning(
            "Ollama VLM request failed (%s): %s; fail_open=%s",
            exc,
            response_body[:1000] or "empty response body",
            config.fail_open,
        )
        return VlmClassification(
            confirmed=config.fail_open,
            motion_type="unverified",
            summary="VLM verification unavailable",
        )
    except Exception as exc:
        logger.warning(
            "Ollama VLM classification failed (%s); fail_open=%s",
            exc,
            config.fail_open,
        )
        return VlmClassification(
            confirmed=config.fail_open,
            motion_type="unverified",
            summary="VLM verification unavailable",
        )
