#!/bin/bash
# Build only in the L2 lane; GPU access is a separate, locked operation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
base=${L2_NATIVE_BASE:-/workspaces/l2/reproduce}
dps=${L2_DPS_BASE:-/workspaces/l2/dps}
src=$base/linux; nv=$base/nvidia; out=$base/build; inputs=$dps/inputs
kernel=d4b5060d62cdf472faa0c687c661828461904b31
driver=12ed68d72f890316f4a211d7235f670d3ede3640
mkdir -p "$base" "$out/init/modelos_l1"
for item in linux nvidia; do
 if [ "$item" = linux ]; then
  tree=$src; pin=$kernel; url=https://github.com/yunwei37/linux.git; branch=archive/modelos/l2-dma-v6.18.57
 else
  tree=$nv; pin=$driver; url=https://github.com/yunwei37/open-gpu-kernel-modules.git; branch=modelos/l2-dispatch-615.78.08
 fi
 if [ ! -d "$tree/.git" ] && [ ! -f "$tree/.git" ]; then git clone --depth 1 --branch "$branch" "$url" "$tree"; fi
 git -C "$tree" diff --exit-code
 git -C "$tree" diff --cached --exit-code
 if ! git -C "$tree" cat-file -e "$pin^{commit}" 2>/dev/null; then git -C "$tree" fetch --depth 1 origin "$pin"; fi
 git -C "$tree" checkout --detach "$pin"
done
if [ -e "$src/drivers/modelos-nvidia" ] || [ -L "$src/drivers/modelos-nvidia" ]; then
 test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$(realpath "$nv/kernel-open")"
else
 ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"
fi
python3 - "$inputs" "$dps" <<'PY'
import hashlib,json,sys
from pathlib import Path
inputs,dps=map(Path,sys.argv[1:]);m=json.loads((inputs/'manifest.json').read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name,value in m['input_files'].items():assert sha(inputs/name)==value,name
assert sha(dps/'qwen3-fp16.bin')==m['weights_sha256']
firmware=Path('/workspaces/l2/firmware/nvidia/615.78.08')
for name,value in {'gsp_ga10x.bin':'a20100cafd5a85e22b3e13188339730c6ced94bd5f654984dd2ed274ed58d584','ucodes_ga10x.bin':'eed53d76248582d71c629e8b6230aee48ce673c91d782301c94e98ac6a6db7aa'}.items():assert sha(firmware/name)==value,name
PY
python3 "$inputs/smoke/image.py" header "$inputs/smoke/workload.json" "$out/init/modelos_l1/l1-image.h"
python3 - "$inputs" "$out/init/modelos_l1" <<'PY'
# Constant-bank-2 binding is the unchanged ModelOS megakernel adapter.
import importlib.util,json,sys
from pathlib import Path
inputs,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(inputs))
spec=importlib.util.spec_from_file_location('l2_launch_image',inputs/'launch-image.py');image=importlib.util.module_from_spec(spec);spec.loader.exec_module(image)
image.from_manifest(inputs/'graph.json',out/'l1-launch.h');s=(out/'l1-launch.h').read_text();arrays=[]
for i,node in enumerate(json.loads((inputs/'graph.json').read_text())['nodes']):
 b=bytes.fromhex(node['constant2']);assert 0<len(b)<=1024
 arrays.append(f'static const unsigned char graph_c2_{i}[]={{'+','.join(map(str,b))+'};')
 marker='{.name="'+node['entry']+'",';assert s.count(marker)==1
 s=s.replace(marker,marker+f'.constant2=graph_c2_{i},.constant2_bytes=sizeof(graph_c2_{i}),')
(out/'l1-launch.h').write_text('#define L1_LAUNCH_IS_DPS 1\n'+'\n'.join(arrays)+'\n'+s)
PY
python3 "$inputs/image.py" golden "$inputs/reference.json" "$out/init/modelos_l1/l1-golden.h"
python3 "$inputs/image.py" golden "$inputs/reference-128.json" "$out/init/modelos_l1/l1-perf-golden.h"
sed -i 's/l1_/l1_perf_/g' "$out/init/modelos_l1/l1-perf-golden.h"
cp "$repo/experiments/gpu-l2/native.config" "$out/.config"
"$src/scripts/config" --file "$out/.config" --set-str EXTRA_FIRMWARE 'nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin' --set-str EXTRA_FIRMWARE_DIR /workspaces/l2/firmware --enable MODELOS_L1_DPS --disable MODELOS_L1_QWEN
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux" > "$out/l2-dps-entry-audit.json"
python3 - "$src" "$nv" "$out" "$inputs" <<'PY'
import hashlib,json,subprocess,sys
from pathlib import Path
src,nv,out,inputs=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=dict(kernel=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip(),driver=subprocess.check_output(['git','-C',str(nv),'rev-parse','HEAD'],text=True).strip(),workload=json.loads((inputs/'manifest.json').read_text()),config_sha256=sha(out/'.config'),headers={p.name:sha(p) for p in (out/'init/modelos_l1').glob('*.h')},entry_audit=json.loads((out/'l2-dps-entry-audit.json').read_text()))
(out/'l2-build-inputs.json').write_text(json.dumps(d,indent=2)+'\n')
print('L2_DPS_BUILD_READY',d['kernel'],d['driver'])
PY
