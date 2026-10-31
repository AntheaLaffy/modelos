#!/usr/bin/env bash
# This runs in a private mount namespace; the shared checkout is never rebound outside it.
set -euo pipefail
sandbox=$1
suite=$2
mount --bind /workspaces/venvs "$sandbox/venvs"
mount -o remount,bind,ro "$sandbox/venvs"
mount --rbind "$sandbox" /workspaces
cd /workspaces/repository
exec python3 tests/run.py --inside "$suite"
