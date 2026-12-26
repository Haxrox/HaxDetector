import base64
import json
import logging
import math
from threading import Lock
import urllib.error
import urllib.request

import cv2
import numpy as np

from haxdetector.models import MotionRegion, VlmClassification, VlmConfig

logger = logging.getLogger(__name__)

# Serialize local Ollama calls so concurrent camera workers do not queue behind
# each other and hit per-request HTTP timeouts.
_VLM_REQUEST_LOCK = Lock()

ALLOWED_MOTION_TYPES: tuple[str, ...] = (
    "person",
    "vehicle",
    "wildlife",
    "pet",
    "package",
    "foliage_wind",
    "lighting_shadow",
    "camera_noise",
    "other",
)
FALSE_POSITIVE_MOTION_TYPES = frozenset(
    {
        "foliage_wind",
        "lighting_shadow",
        "camera_noise",
    }
)
IMPORTANT_MOTION_TYPES = frozenset({"person", "vehicle", "wildlife", "pet", "package"})
MOTION_TYPES = frozenset(ALLOWED_MOTION_TYPES)

CLASSIFICATION_PROMPT = (
    "You are a security camera motion classifier. Inspect this frame captured when motion was detected "
    "and classify what caused the motion. Only confirm an important security event involving "
    "a person, vehicle, wildlife, pet, or package; routine or non-actionable motion must be unconfirmed.\n"
    "Choose exactly one motion_type from:\n"
    '- "person": human walking, standing, or partially visible\n'
    '- "vehicle": car, truck, van, motorcycle, or bicycle moving\n'
    '- "wildlife": raccoon, coyote, bear, deer, fox, cougar, bobcat, skunk, opossum, or other wild animals (excluding domestic cats, dogs, and birds)\n'
    '- "pet": domestic cat or dog\n'
    '- "package": delivery item or box left/picked up\n'
    '- "foliage_wind": trees, bushes, grass, spiderwebs, or objects blowing in wind\n'
    '- "lighting_shadow": moving shadows, clouds, headlights, sun glare, or IR mode shift\n'
    '- "camera_noise": rain, snow, insects near lens, or video compression artifacts\n'
    '- "other": birds or other real physical motion that does not fit the categories above'
)
DEFAULT_CLASSIFICATION_PROMPT = CLASSIFICATION_PROMPT

_JSON_RESPONSE_SPEC = (
    "\n\nRespond ONLY with valid JSON matching the required schema:\n"
    '- "motion_type": one of ' + ", ".join(ALLOWED_MOTION_TYPES) + "\n"
    '- "confirmed": true or false\n'
    '- "summary": one concise sentence describing what is happening\n'
    '- "bbox": [x1, y1, x2, y2] normalized integer coordinates in 0..1000 for the main subject, or null if unclear'
)

_JSON_CUSTOM_FIELDS_SPEC = (
    '\n- "custom_answer": brief answer to the camera-specific question (or null)\n'
    '- "custom_match": true, false, or null based only on visual evidence'
)


def _build_response_schema(has_custom_prompt: bool) -> dict[str, object]:
    properties: dict[str, object] = {
        "motion_type": {"type": "string", "enum": list(ALLOWED_MOTION_TYPES)},
        "confirmed": {"type": "boolean"},
        "summary": {"type": "string"},
        "bbox": {
            "anyOf": [
                {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                {"type": "null"},
            ]
        },
    }
    if has_custom_prompt:
        properties["custom_answer"] = {"type": ["string", "null"]}
        properties["custom_match"] = {"type": ["boolean", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties.keys()),
    }


def _parse_bbox(
    raw_bbox: object,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    if frame_width <= 0 or frame_height <= 0:
        return None
    coords: list[float] = []
    for value in raw_bbox:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value):
            return None
        coords.append(float(value))
    x1 = max(0, min(frame_width - 1, round(coords[0] * frame_width / 1000.0)))
    y1 = max(0, min(frame_height - 1, round(coords[1] * frame_height / 1000.0)))
    x2 = max(0, min(frame_width, round(coords[2] * frame_width / 1000.0)))
    y2 = max(0, min(frame_height, round(coords[3] * frame_height / 1000.0)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

CONTACT_SHEET_PROMPT = (
    "You are a security camera motion classifier. This 2x2 image shows a single motion event across time "
    "(cropped closely around the detected motion region when available):\n"
    "- Top-left: BEFORE (~1s earlier)\n"
    "- Top-right: PEAK (orange boxes outline where motion was detected)\n"
    "- Bottom-left: AFTER (~1s later)\n"
    "- Bottom-right: MOTION DIFF (brighter pixels indicate what actually changed between frames; static objects are black)\n\n"
    "CRITICAL: Only classify what actually MOVED or CHANGED between BEFORE, PEAK, and AFTER (matching the bright areas "
    "in MOTION DIFF and orange boxes on PEAK). Do NOT blame a static parked vehicle or unchanged object that stays "
    "in the same place across all three frames.\n"
    "Only confirm an important security event involving a person, vehicle, animal, or package that is actively moving "
    "or being delivered/picked up; routine or non-actionable motion must be unconfirmed.\n"
    "Choose exactly one motion_type from:\n"
    '- "person": human walking, standing, or moving\n'
    '- "vehicle": car, truck, van, RV, trailer, motorcycle, or bicycle actively moving/arriving/leaving\n'
    '- "animal": dog, cat, bird, deer, raccoon, or other wildlife moving\n'
    '- "package": delivery item or box left/picked up\n'
    '- "foliage_wind": trees, bushes, grass, spiderwebs, or objects blowing in wind\n'
    '- "lighting_shadow": moving shadows, clouds, headlights, sun glare, or IR mode shift\n'
    '- "camera_noise": rain, snow, insects near lens, or video compression artifacts\n'
    '- "other": real physical motion that does not fit the categories above\n\n'
    'Respond ONLY with valid JSON: '
    '{"motion_type": "<category>", "confirmed": true or false, '
    '"summary": "<one concise sentence describing what actually moved>"}'
)


def _compute_motion_crop_box(
    frame_width: int,
    frame_height: int,
    motion_regions: tuple[MotionRegion, ...],
    padding_ratio: float = 0.45,
    min_crop_ratio: float = 0.25,
) -> tuple[int, int, int, int]:
    """Return a padded pixel crop (x1, y1, x2, y2) covering detected motion regions."""
    valid_boxes: list[tuple[int, int, int, int]] = []
    for region in motion_regions:
        if region.frame_width <= 0 or region.frame_height <= 0:
            continue
        x1 = max(0, min(frame_width - 1, round(region.x1 * frame_width / region.frame_width)))
        y1 = max(0, min(frame_height - 1, round(region.y1 * frame_height / region.frame_height)))
        x2 = max(x1 + 1, min(frame_width, round(region.x2 * frame_width / region.frame_width)))
        y2 = max(y1 + 1, min(frame_height, round(region.y2 * frame_height / region.frame_height)))
        valid_boxes.append((x1, y1, x2, y2))

    if not valid_boxes:
        return 0, 0, frame_width, frame_height

    ux1 = min(box[0] for box in valid_boxes)
    uy1 = min(box[1] for box in valid_boxes)
    ux2 = max(box[2] for box in valid_boxes)
    uy2 = max(box[3] for box in valid_boxes)

    box_w = max(1, ux2 - ux1)
    box_h = max(1, uy2 - uy1)
    pad_x = max(20, round(box_w * padding_ratio))
    pad_y = max(20, round(box_h * padding_ratio))

    cx1 = ux1 - pad_x
    cy1 = uy1 - pad_y
    cx2 = ux2 + pad_x
    cy2 = uy2 + pad_y

    # Enforce a minimum crop size so tiny motion patches aren't over-zoomed into blur.
    min_w = min(frame_width, max(1, round(frame_width * min_crop_ratio)))
    min_h = min(frame_height, max(1, round(frame_height * min_crop_ratio)))
    if cx2 - cx1 < min_w:
        center_x = (cx1 + cx2) / 2.0
        cx1 = round(center_x - min_w / 2.0)
        cx2 = cx1 + min_w
    if cy2 - cy1 < min_h:
        center_y = (cy1 + cy2) / 2.0
        cy1 = round(center_y - min_h / 2.0)
        cy2 = cy1 + min_h

    # Shift inside frame bounds without shrinking when possible.
    if cx1 < 0:
        cx2 = min(frame_width, cx2 - cx1)
        cx1 = 0
    if cx2 > frame_width:
        cx1 = max(0, cx1 - (cx2 - frame_width))
        cx2 = frame_width
    if cy1 < 0:
        cy2 = min(frame_height, cy2 - cy1)
        cy1 = 0
    if cy2 > frame_height:
        cy1 = max(0, cy1 - (cy2 - frame_height))
        cy2 = frame_height

    return max(0, cx1), max(0, cy1), min(frame_width, cx2), min(frame_height, cy2)


def _draw_panel_label(panel: np.ndarray, label: str) -> np.ndarray:
    labeled = panel.copy()
    cv2.rectangle(labeled, (0, 0), (min(labeled.shape[1], 190), 26), (0, 0, 0), -1)
    cv2.putText(
        labeled,
        label,
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return labeled


def build_motion_contact_sheet(
    before_frame: np.ndarray,
    peak_frame: np.ndarray,
    after_frame: np.ndarray,
    motion_regions: tuple[MotionRegion, ...] = (),
    max_width: int = 960,
    crop_to_motion: bool = True,
) -> np.ndarray:
    """Combine before/peak/after frames and their motion diff into one 2x2 image.

    When ``crop_to_motion`` is True and ``motion_regions`` are provided, all four
    panels are cropped tightly around the union of detected motion (with context
    padding) so unrelated static objects elsewhere in the frame are excluded.
    """
    height, width = peak_frame.shape[:2]
    if crop_to_motion and motion_regions:
        cx1, cy1, cx2, cy2 = _compute_motion_crop_box(width, height, motion_regions)
    else:
        cx1, cy1, cx2, cy2 = 0, 0, width, height
    is_cropped = (cx1, cy1, cx2, cy2) != (0, 0, width, height)

    def crop_and_resize(image: np.ndarray) -> np.ndarray:
        ih, iw = image.shape[:2]
        if (ih, iw) != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cropped = image[cy1:cy2, cx1:cx2]
        crop_h, crop_w = cropped.shape[:2]
        target_w = max(160, (max_width if max_width > 0 else crop_w) // 2)
        target_h = max(90, round(crop_h * target_w / max(1, crop_w)))
        return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)

    before_small = crop_and_resize(before_frame)
    peak_small = crop_and_resize(peak_frame)
    after_small = crop_and_resize(after_frame)
    panel_height, panel_width = peak_small.shape[:2]
    crop_w = max(1, cx2 - cx1)
    crop_h = max(1, cy2 - cy1)

    # Compute pixel change across BEFORE->PEAK and PEAK->AFTER so static objects stay dark.
    before_gray = cv2.GaussianBlur(cv2.cvtColor(before_small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    peak_gray = cv2.GaussianBlur(cv2.cvtColor(peak_small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    after_gray = cv2.GaussianBlur(cv2.cvtColor(after_small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    diff = cv2.max(
        cv2.absdiff(peak_gray, before_gray),
        cv2.absdiff(peak_gray, after_gray),
    )
    # Suppress minor sensor/compression noise and boost real changes for readability.
    _, diff_thresh = cv2.threshold(diff, 15, 0, cv2.THRESH_TOZERO)
    diff_boosted = np.clip(diff_thresh.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_boosted, cv2.COLORMAP_INFERNO)

    # Draw subtle orange boxes around detected motion regions on the PEAK panel.
    peak_annotated = peak_small.copy()
    for region in motion_regions:
        if region.frame_width <= 0 or region.frame_height <= 0:
            continue
        rx1 = region.x1 * width / region.frame_width - cx1
        ry1 = region.y1 * height / region.frame_height - cy1
        rx2 = region.x2 * width / region.frame_width - cx1
        ry2 = region.y2 * height / region.frame_height - cy1
        x1 = max(0, min(panel_width - 1, round(rx1 * panel_width / crop_w)))
        y1 = max(0, min(panel_height - 1, round(ry1 * panel_height / crop_h)))
        x2 = max(x1 + 1, min(panel_width, round(rx2 * panel_width / crop_w)))
        y2 = max(y1 + 1, min(panel_height, round(ry2 * panel_height / crop_h)))
        cv2.rectangle(peak_annotated, (x1, y1), (x2 - 1, y2 - 1), (0, 165, 255), 2)

    peak_label = "PEAK (MOTION CROP)" if is_cropped else "PEAK (0.0s)"
    top_row = np.hstack(
        (
            _draw_panel_label(before_small, "BEFORE (-1.0s)"),
            _draw_panel_label(peak_annotated, peak_label),
        )
    )
    bottom_row = np.hstack(
        (
            _draw_panel_label(after_small, "AFTER (+1.0s)"),
            _draw_panel_label(diff_color, "MOTION DIFF"),
        )
    )
    return np.vstack((top_row, bottom_row))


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
    is_contact_sheet: bool = False,
    custom_prompt: str | None = None,
) -> VlmClassification:
    frame_height, frame_width = frame.shape[:2]
    encoded_image = _encode_frame_for_vlm(frame, config.max_image_width)
    cleaned_default = (config.default_prompt or "").strip()
    base = cleaned_default or (
        CONTACT_SHEET_PROMPT if is_contact_sheet else DEFAULT_CLASSIFICATION_PROMPT
    )
    cleaned_custom = (custom_prompt or "").strip()
    has_custom_prompt = bool(cleaned_custom)
    prompt = base
    if has_custom_prompt:
        prompt += (
            "\n\nCamera-specific question:\n"
            f"{cleaned_custom}\n"
            "Answer it briefly in custom_answer and set custom_match to true, false, or null "
            "from visual evidence only. Keep summary as a general 1-sentence visual description. "
            "Your custom answer MUST NOT affect confirmed or motion_type."
        )
    prompt += _JSON_RESPONSE_SPEC
    if has_custom_prompt:
        prompt += _JSON_CUSTOM_FIELDS_SPEC
    if stage1_hint:
        prompt += f"\nFast detector candidate hint (may be a false positive): {stage1_hint}"

    payload = {
        "model": config.model,
        "stream": False,
        "think": False,
        "format": _build_response_schema(has_custom_prompt),
        "options": {
            "temperature": 0.0,
            "num_predict": 300,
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
        with _VLM_REQUEST_LOCK:
            with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        content = body["message"]["content"].strip()
        parsed = json.loads(content)

        if not isinstance(parsed, dict):
            raise ValueError("Ollama response must be a JSON object")
        raw_motion_type = str(parsed.get("motion_type", "other")).strip().lower()
        motion_type = raw_motion_type if raw_motion_type in MOTION_TYPES else "other"
        confirmed = (
            parsed.get("confirmed") is True
            and motion_type in IMPORTANT_MOTION_TYPES
        )
        summary = str(parsed.get("summary", "")).strip()[:1024]
        summary = summary or f"Classified as {motion_type}"
        bbox = _parse_bbox(parsed.get("bbox"), frame_width, frame_height)
        custom_answer: str | None = None
        custom_match: bool | None = None
        if has_custom_prompt:
            raw_answer = parsed.get("custom_answer")
            if isinstance(raw_answer, str):
                cleaned_answer = raw_answer.strip()[:512]
                custom_answer = cleaned_answer or None
            raw_match = parsed.get("custom_match")
            custom_match = raw_match if isinstance(raw_match, bool) else None

        return VlmClassification(
            confirmed=confirmed,
            motion_type=motion_type,
            summary=summary,
            bbox=bbox,
            custom_answer=custom_answer,
            custom_match=custom_match,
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
            bbox=None,
            custom_answer=None,
            custom_match=None,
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
            bbox=None,
            custom_answer=None,
            custom_match=None,
        )
