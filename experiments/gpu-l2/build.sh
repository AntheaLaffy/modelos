#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p /workspaces/l2 /workspaces/traces/l2
if [ ! -d /workspaces/l2/nvidia ]; then git clone --depth 1 --branch modelos/l2-record-615.78.08 https://github.com/yunwei37/open-gpu-kernel-modules.git /workspaces/l2/nvidia; fi
if [ ! -d /workspaces/l2/reference ]; then cp -a /workspaces/build/gpu-serve/reference /workspaces/l2/reference; fi
test "$(git -C /workspaces/l2/nvidia rev-parse HEAD)" = 8776eb83c6f5e3d921503d00824d59d8b9a20852
if [ ! -f /workspaces/l2/reference-init.sh ]; then cp "$repo/serve/gpu/reference-init.sh" /workspaces/l2/reference-init.sh; fi
if [ ! -f /workspaces/l2/reference-run.py ]; then cp "$repo/serve/gpu/run-reference.py" /workspaces/l2/reference-run.py; fi
make -C /workspaces/l2/nvidia -j4 kernel-open/nvidia/nv-kernel.o_binary
make -C /workspaces/l2/nvidia/kernel-open -j4 modules \
 SYSSRC=/usr/src/linux-headers-6.12.113+deb13-common \
 SYSOUT=/usr/src/linux-headers-6.12.113+deb13-amd64 NV_KERNEL_MODULES='nvidia nvidia-uvm'

gcc -shared -fPIC -O2 -Wall -Wextra "$repo/experiments/gpu-l2/vfio-log.c" -ldl -o /workspaces/l2/vfio-log.so
