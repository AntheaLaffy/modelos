#!/usr/bin/env bash
# Build the recorded L1 workload with public fork sources; no GPU is accessed.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/serve/sources.env"
src=/workspaces/src/linux-serve
nv=/workspaces/src/nvidia-modelos
out=${L1_KERNEL_BUILD:-/workspaces/build/gpu-serve/modelos-l1-efi}
for item in linux nvidia; do
 if [ "$item" = linux ]; then url=$LINUX_URL; branch=$LINUX_BRANCH; commit=$LINUX_COMMIT; path=$src;
 else url=$NVIDIA_URL; branch=$NVIDIA_BRANCH; commit=$NVIDIA_COMMIT; path=$nv; fi
 if [ ! -d "$path/.git" ]; then
  git clone --no-checkout --depth 1 --branch "$branch" "$url" "$path"
  git -C "$path" fetch --depth 1 "$url" "$commit"
  git -C "$path" checkout --detach "$commit"
 fi
 test "$(git -C "$path" rev-parse HEAD)" = "$(git -C "$path" rev-parse "$commit")"
 git -C "$path" diff --quiet HEAD --
done
if [ -e "$src/drivers/modelos-nvidia" ] || [ -L "$src/drivers/modelos-nvidia" ]; then
 test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$(realpath "$nv/kernel-open")"
else
 ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"
fi
export PTXAS=${PTXAS:-/workspaces/venvs/gpu-serve/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas}
test -x "$PTXAS"
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
mkdir -p "$out/init/modelos_l1"
cp "$repo/serve/gpu-l1/modelos.config" "$out/.config"
if [ "${L1_TCP:-0}" = 1 ]; then
 L1_QWEN=1
 "$src/scripts/config" --file "$out/.config" --enable NET --enable INET \
  --enable NETDEVICES --enable NET_CORE --enable VIRTIO_MENU --enable VIRTIO \
  --enable VIRTIO_PCI --enable VIRTIO_NET --enable IP_PNP --enable MODELOS_SERVE \
  --enable MODELOS_L1_TCP --disable IPV6 --disable NETFILTER --disable UNIX \
  --disable PACKET --disable XFRM --disable IP_PNP_DHCP --disable IP_PNP_BOOTP \
  --disable IP_PNP_RARP --disable INTEL_MEI --disable VGA_ARB --disable INET_DIAG
fi
if [ -n "${L1_LAUNCH:-}" ]; then
 "$src/scripts/config" --file "$out/.config" --enable MODELOS_L1_LAUNCH
 case "$L1_LAUNCH" in
  smoke|1) graph=graph-smoke;L1_QWEN=0 ;;
  qwen) graph=graph-qwen;L1_QWEN=1 ;;
  optim) graph=graph-optim;L1_QWEN=0;python3 "$repo/serve/gpu-l1/launch/optim-oracle.py" "$out/init/modelos_l1/l1-optim-oracle.h" ;;
  parallel)
   L1_QWEN=1
   python3 "$repo/serve/gpu-l1/launch/parallel.py"
   python3 "$repo/serve/gpu-l1/launch/parallel-variants.py" "$repo/serve/gpu-l1/launch/graph-parallel.json" /workspaces/build/gpu-serve/launch/parallel.cubin /workspaces/build/gpu-serve/launch/parallel-compiler.json /workspaces/build/gpu-serve/launch/parallel-variants.json
   python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/gpu-serve/l1-parallel-128-reference.json" "$out/init/modelos_l1/l1-perf-golden.h"
   sed -i 's/l1_/l1_perf_/g' "$out/init/modelos_l1/l1-perf-golden.h"
   graph=/workspaces/build/gpu-serve/launch/parallel-variants ;;
  fast)
   test "${L1_TCP:-0}" = 1 || { echo 'fast profile requires L1_TCP=1' >&2;exit 2; }
   L1_QWEN=1
   python3 - "$repo" <<'PYFAST'
import json,subprocess,sys,hashlib
from pathlib import Path
repo=Path(sys.argv[1]);tools=repo/'serve/gpu-l1/throughput';s=json.loads((tools/'selected.json').read_text())
if s.get('backend')=='alpin-hybrid':
 out=Path('/workspaces/build/gpu-serve/throughput/alpin-hybrid')
 subprocess.run([sys.executable,str(tools/'alpin-native.py'),'--blocks',str(s['blocks']),'--barrier',s['barrier']],check=True)
else:
 out=Path('/workspaces/build/gpu-serve/throughput/fast')
 cmd=[sys.executable,str(tools/'fast.py'),'--stage',s['stage'],'--out',str(out)]
 for key in ('upload','batch','tensor_prefill','bf16_prefill','bf16_decode'):
  if s.get(key):cmd.append('--'+key.replace('_','-'))
 if s.get('decode_split'):cmd+=['--decode-split',str(s['decode_split'])]
 subprocess.run(cmd,check=True)
 subprocess.run([sys.executable,str(tools/'rebind.py'),str(out),'--grid-multiplier',str(s['grid_multiplier']),'--block',str(s['block'])],check=True)
report=json.loads((out/'parallel-compiler.json').read_text())
assert report['source_sha256']==s['source_sha256'], 'selected CUDA source changed; qualify before updating selected.json'
assert report['cubin_sha256']==s['cubin_sha256'], 'selected cubin/toolchain changed; qualify before updating selected.json'

PYFAST
   "${L1_CPU_PYTHON:-/workspaces/venvs/serve/bin/python}" "$repo/serve/gpu-l1/throughput/extend-rope.py"
   python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/gpu-serve/l1-parallel-128-reference.json" "$out/init/modelos_l1/l1-perf-golden.h"
   sed -i 's/l1_/l1_perf_/g' "$out/init/modelos_l1/l1-perf-golden.h"
   selected_backend=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("backend","fast"))' "$repo/serve/gpu-l1/throughput/selected.json")
   graph=/workspaces/build/gpu-serve/throughput/$selected_backend/graph ;;
  alpin)
   test "${L1_TCP:-0}" = 1 || { echo 'alpin profile requires L1_TCP=1' >&2;exit 2; }
   L1_QWEN=1
   python3 "$repo/serve/gpu-l1/throughput/alpin-native.py"
   "${L1_CPU_PYTHON:-/workspaces/venvs/serve/bin/python}" "$repo/serve/gpu-l1/throughput/extend-rope.py"
   python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/gpu-serve/l1-parallel-128-reference.json" "$out/init/modelos_l1/l1-perf-golden.h"
   sed -i 's/l1_/l1_perf_/g' "$out/init/modelos_l1/l1-perf-golden.h"
   graph=/workspaces/build/gpu-serve/throughput/alpin-hybrid/graph ;;
  bench)
   L1_QWEN=1
   python3 "$repo/serve/gpu-l1/launch/make-qwen.py" --repo "$repo" --ptxas "$PTXAS"
   python3 "$repo/serve/gpu-l1/launch/variants.py" "$repo/serve/gpu-l1/launch/graph-qwen.json" /workspaces/build/gpu-serve/launch/launch-qwen.cubin /workspaces/build/gpu-serve/launch/launch-qwen-compiler.json /workspaces/build/gpu-serve/launch/variants.json --smoke "$repo/serve/gpu-l1/launch/graph-smoke.json"
   graph=/workspaces/build/gpu-serve/launch/variants ;;
  *) echo 'L1_LAUNCH must be smoke, qwen, optim, parallel, fast, alpin or bench' >&2;exit 2 ;;
 esac
 if [[ "$graph" != /* ]];then graph="$repo/serve/gpu-l1/launch/$graph";fi
 python3 "$repo/serve/gpu-l1/launch/image.py" header "$graph.json" "$out/init/modelos_l1/l1-launch.h"
fi
image_args=()
if [ "${L1_QWEN:-0}" = 1 ]; then
 python3 "$repo/serve/gpu-l1/make-qwen.py" --repo "$repo" --ptxas "$PTXAS"
 image_args=(--qwen /workspaces/build/gpu-serve/qwen/image.json)
 python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/minimal-serve/reference.json" "$out/init/modelos_l1/l1-golden.h"
 "$src/scripts/config" --file "$out/.config" --enable MODELOS_L1_QWEN
else
 "$src/scripts/config" --file "$out/.config" --disable MODELOS_L1_QWEN
fi
python3 "$repo/serve/gpu-l1/image.py" header "$repo/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-image.h" "${image_args[@]}"
python3 "$repo/serve/gpu-l1/trace.py" header "$repo/serve/gpu-l1/resource-trace.json" "$repo/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-plan.h"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
# conftest.sh changes directory; probes need absolute generated-header paths.
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
# The consumer includes nv-linux.h, so generate driver conftests first.
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux"
sha256sum "$out/arch/x86/boot/bzImage" "$out/vmlinux" > "$out/SHA256SUMS"
echo L1_MODEL_OS_IMAGE_BUILT
