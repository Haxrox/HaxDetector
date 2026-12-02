#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
HAXDETECTOR_BIN="$REPO_ROOT/.venv/bin/haxdetector"

if [[ ! -x "$HAXDETECTOR_BIN" ]]; then
    printf 'HaxDetector executable not found: %s\n' "$HAXDETECTOR_BIN" >&2
    printf 'Run deploy/install-user-service.sh to prepare the environment.\n' >&2
    exit 1
fi

cd "$REPO_ROOT"
exec "$HAXDETECTOR_BIN" "$@"
