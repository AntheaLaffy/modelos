#!/usr/bin/env bash
# Local tree export only. Never pushes, changes a remote, or edits history.
set -euo pipefail
exec python3 "$(dirname "$0")/export_release.py" "$@"
