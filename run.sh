#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ENV_FILE="$REPO_ROOT/.env"
HAXDETECTOR_BIN="$REPO_ROOT/.venv/bin/haxdetector"

if [[ ! -f "$ENV_FILE" ]]; then
    printf 'Missing %s; copy .env.example to .env and configure it first.\n' "$ENV_FILE" >&2
    exit 1
fi

if [[ ! -x "$HAXDETECTOR_BIN" ]]; then
    printf 'HaxDetector executable not found: %s\n' "$HAXDETECTOR_BIN" >&2
    printf 'Run deploy/install-user-service.sh to prepare the environment.\n' >&2
    exit 1
fi

set -a
# The repo-root .env is user-controlled shell-compatible KEY=value configuration.
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

cd "$REPO_ROOT"
exec "$HAXDETECTOR_BIN" "$@"
