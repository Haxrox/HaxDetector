#!/usr/bin/env bash
set -euo pipefail
umask 077

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
USER_NAME="$(id -un)"
ENV_FILE="$REPO_ROOT/.env"
EXAMPLE_ENV="$REPO_ROOT/.env.example"
UNIT_TEMPLATE="$REPO_ROOT/deploy/haxdetector.service.example"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_FILE="$UNIT_DIR/haxdetector.service"
VENV="$REPO_ROOT/.venv"
MODEL="$REPO_ROOT/models/object_detection_yolox_2022nov_int8.onnx"

if [[ ! -f "$ENV_FILE" ]]; then
    cp "$EXAMPLE_ENV" "$ENV_FILE"
    printf 'Created %s. Edit it with your input/output directories and Discord webhooks, then rerun this script.\n' "$ENV_FILE"
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    printf 'python3 is required to install HaxDetector.\n' >&2
    exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    printf 'ffmpeg and ffprobe must be installed and available on PATH.\n' >&2
    exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install -e "$REPO_ROOT"

if [[ ! -f "$MODEL" ]]; then
    "$VENV/bin/python" "$REPO_ROOT/scripts/download_model.py" --output-dir "$REPO_ROOT/models"
fi

mkdir -p "$UNIT_DIR"
python3 - "$UNIT_TEMPLATE" "$UNIT_FILE" "$REPO_ROOT" <<'PY'
from pathlib import Path
import sys

template_path, unit_path, repo_root = map(Path, sys.argv[1:])


def escape_unit_path(path: Path) -> str:
    value = str(path).replace("\\", "\\\\").replace("%", "%%")
    return value.replace(" ", "\\x20").replace("\t", "\\t")


def quote_exec_argument(path: Path) -> str:
    value = str(path).replace("\\", "\\\\").replace('"', '\\"')
    value = value.replace("%", "%%").replace("$", "$$")
    return f'"{value}"'


replacements = {
    "@HAXDETECTOR_REPO@": escape_unit_path(repo_root),
    "@HAXDETECTOR_ENV_FILE@": escape_unit_path(repo_root / ".env"),
    "@HAXDETECTOR_RUN_SCRIPT@": quote_exec_argument(repo_root / "run.sh"),
}
content = template_path.read_text(encoding="utf-8")
for token, value in replacements.items():
    content = content.replace(token, value)
if any(token in content for token in replacements):
    raise SystemExit("Unexpanded template token found in generated systemd unit")
unit_path.write_text(content, encoding="utf-8")
PY

systemctl --user daemon-reload
systemctl --user enable --now haxdetector.service

if command -v loginctl >/dev/null 2>&1; then
    if loginctl enable-linger "$USER_NAME"; then
        printf 'Enabled user lingering so the service starts at boot without an interactive login.\n'
    else
        printf 'WARNING: Could not enable user lingering. The service will start at boot only after this user logs in. Ask the system administrator to enable lingering for %s.\n' "$USER_NAME" >&2
    fi
else
    printf 'WARNING: loginctl is unavailable; boot-time startup requires user lingering to be enabled by the system administrator.\n' >&2
fi

systemctl --user --no-pager status haxdetector.service
