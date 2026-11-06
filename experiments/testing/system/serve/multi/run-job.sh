#!/bin/bash
set -uo pipefail
MULTI_JOB=${1:-serve/multi/job.py}
cd /workspaces/worktrees/multi
export PATH=/workspaces/multi/toolchain/usr/bin:/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/serve/toolchain/usr/bin:/usr/local/cargo/bin:$PATH
export LD_LIBRARY_PATH=/workspaces/multi/toolchain/usr/lib/x86_64-linux-gnu:/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu
export C_INCLUDE_PATH=/workspaces/serve/toolchain/usr/include:/workspaces/serve/toolchain/usr/include/x86_64-linux-gnu
export LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu
export PKG_CONFIG_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu/pkgconfig
export BISON_PKGDATADIR=/workspaces/multi/toolchain/usr/share/bison
export PYTHONUNBUFFERED=1
export TMPDIR=/workspaces/multi/tmp MODELOS_SERVE_TMP=/workspaces/multi/tmp PYTHONDONTWRITEBYTECODE=1
finish() {
 rc=$?
 if [ "$MULTI_JOB" = serve/multi/disk-activate.py ]; then rm -f -- /var/tmp/modelos-disk-tier/multi-activate-qwen.raw; fi
 if [ "$MULTI_JOB" = serve/multi/linux-disk.py ] || [ "$MULTI_JOB" = serve/multi/vllm-activate.py ] || [ "$MULTI_JOB" = serve/multi/criu-activate.py ] || [ "$MULTI_JOB" = serve/multi/criu-restore.py ]; then rm -f -- /var/tmp/modelos-disk-tier/multi-linux-qwen.raw; fi
 trap - EXIT
 printf '%s\n' "$rc" > /workspaces/multi/RESUME.tmp
 mv /workspaces/multi/RESUME.tmp /workspaces/multi/RESUME
 exit "$rc"
}
trap finish EXIT
# This timer starts only after flock grants the GPU, not while this lane is queued.
timeout --kill-after=15s 1740s /workspaces/venvs/perf-sglang/bin/python "${1:-serve/multi/job.py}"
