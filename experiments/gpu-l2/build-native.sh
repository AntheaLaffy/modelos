#!/bin/bash
# Rebuild public fixed-consumer ablations without editing another lane's tree.
set -euo pipefail
if [ "${1:-}" = dps-optimized ]; then exec bash "$(dirname "$0")/dps/build.sh"; fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${L2_NATIVE_BASE:-/workspaces/l2/reproduce}
mkdir -p "$base"
exec 9>"$base/native.lock"; flock 9
kernel_pin=6a108415b0178979ecf77b337cbe02581a78d65b
driver_branch=modelos/l2-native-615.78.08
extra_firmware=
firmware_directory=${L2_FIRMWARE_DIR:-}
case ${1:-nonames} in
 native0) pin=7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5;;
 nohistory) pin=a5a58010798456b7da015a923509c231398bf444;;
 nonames) pin=d8dca5d0dd0924b260074885e98d3fc1f242fc4b;;
 unprepared) pin=7cf6fae57a2b158f0095e1be87cb7b505ffbc728; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 warmcompute) pin=ccd0ad07687ffd2ead7f7976cf0bd240ad4bd470; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 splitcompute) pin=7666d1f5e769138c4d5ee4dcbf3192da55c27193; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 census-nonames) pin=9162e480bb93d7e969be125e25d4d439114fadbd; driver_branch=modelos/l2-census-615.78.08;;
 census-split) pin=2b2a687e0bc6500000c0e31f2ebe4535428fd053; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 promotion-native) pin=f5f713b04cac418d55187923263c166c7ec293bc; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 missing-fecs) pin=4f339c20ee1041e74bd6ebfc6d229dec344da48f; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 fecs-context) pin=9cb997a9875473ddd6fb791b400ce17529493569; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 no-cec0-class) pin=5077596087818e40e2a9d945a3dbfcdb0db7f22f; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 fecs-map-only) pin=de17a9ade13aa5dd5116352baff31f98713f0b4a; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 raw-promote) pin=0164f1dc6cf3f2f825743af0f67d0fef8ec737ab; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 golden-replay) pin=97f7c4506e9a67b97112225856fe5f841284a7f0; driver_branch=modelos/l2-direct-gsp-615.78.08;;
 catalog-lookup) pin=2dc58a9262d3319726b781c36266ef388c13377e; driver_branch=modelos/l2-catalog-615.78.08;;
 no-boot-3d) pin=0f98d0b34e8f05f4bf0b1a5e3472f35bf3b1c28f; driver_branch=modelos/l2-catalog-615.78.08;;
 catalog-min) pin=575088e88cb9cf1ecd53ead5fd12030ed7296096; driver_branch=modelos/l2-catalog-615.78.08;;
 no-compute-mmio) pin=410928096732f54fef013264fab48e5afd4e05b7; driver_branch=modelos/l2-catalog-615.78.08;;
 watch-observe) pin=eb62d96abb0f2bc94571b9ec3695eb730d47f51b; driver_branch=modelos/l2-watchdog-615.78.08; kernel_pin=b71072a5e735982b2cfc6d11a36205b045a6f1b1;;
 watch-direct) pin=20a519faae90ccbe6f69952b362c094ff56391db; driver_branch=modelos/l2-watchdog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 combined) pin=30e35bf568d8202dd3b0c0f7b6b87cc1afdf6940; driver_branch=modelos/l2-catalog-615.78.08;;
 watch-replay) pin=dbcf6092cc2ad8aa099b3419fc57d00b1f1b04c2; driver_branch=modelos/l2-watchdog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 all-contexts) pin=fcf58ff1c5e65ae3f5dfac9e91336535310651e2; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 no-gr-catalog) pin=762741a31315d3f4ccf12d9f91488b2346c88365; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 no-vgpu-gr) pin=3c4b0112d51a465549e4dcb566ce5ec20f311dc2; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 no-gr-rtti) pin=90b22e42650e33cce27ae16149bfd4b7870848ef; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 direct-bar0) pin=90b22e42650e33cce27ae16149bfd4b7870848ef; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=ef14f305a8edabbd1757eb576d9bda681db891e7;;
 no-log-map) pin=a7e008ad7360e094c8f1cfee70790882f1f678e4; driver_branch=modelos/l2-context-615.78.08; kernel_pin=f6c0a9435b0f20b953bb181cbccb4845d9a955d1;;
 no-usermode-class) pin=eed1f5600e001f6bd18349037d0ac63f277cc96d; driver_branch=modelos/l2-catalog-615.78.08; kernel_pin=ef14f305a8edabbd1757eb576d9bda681db891e7;;
 control-phase) pin=24531f494d361e42171dd5863f7453bc7e0b9f1e; driver_branch=modelos/l2-context-615.78.08; kernel_pin=87c6adf32eb18c5f9179b80552935285d85953b8;;
 direct-dma) pin=d936ba3ade3ff3097a26e94dabd56bdf695546c3; driver_branch=modelos/l2-dma-615.78.08; kernel_pin=b0874bbeee4714d751a13dd002782960ab81403f;;
 flush-owner) pin=17d22ff661a3a3615c4a26ef1ccc16bce233a688; driver_branch=modelos/l2-flush-615.78.08; kernel_pin=87c6adf32eb18c5f9179b80552935285d85953b8;;
 no-virtual-proxy) pin=d936ba3ade3ff3097a26e94dabd56bdf695546c3; driver_branch=modelos/l2-dma-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 sm-observe) pin=739d01385252d601cfc383a12aa6b20f5fa3a61a; driver_branch=modelos/l2-static-615.78.08; kernel_pin=87c6adf32eb18c5f9179b80552935285d85953b8;;
 sm-replay) pin=bf13e94d0e295dfdc81993420b5312d71dc2f772; driver_branch=modelos/l2-static-615.78.08; kernel_pin=87c6adf32eb18c5f9179b80552935285d85953b8;;
 replay-combined) pin=473e7908921869eb059eb7963d09bc5926ec966c; driver_branch=modelos/l2-replayer-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 single-frame) pin=98088f7e8dc70e0831546d60747c73e0c1a2916b; driver_branch=modelos/l2-single-rpc-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-shutdown) pin=18440f0bc85de7bcef435c571afd0c9e7397fe84; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-direct-map) pin=2c98d6caec1c8cc8c90a0c50791f4ef16e8cd542; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-gsp-range) pin=694757000ae43f98cc2360b1d5cb3be1e4f66d70; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-explicit-vas) pin=b7b25e74c4289caa31330a06963467f42a0b34a7; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-va-owner) pin=d379d3a4e7382ea9045e052db21cdd020127d29c; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 watch-no-range) pin=b27fcd0c59fb0e0d1a3e35be5ed67d2427e49a0e; driver_branch=modelos/l2-watch-va-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 subdevice-min) pin=8e9e0e6618d46c80c3242cc13dbda23007ec07db; driver_branch=modelos/l2-methods-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9;;
 ga10x-fw) pin=2d20cb7f8d79d0e1db750ccb6f830098330ed41c; driver_branch=modelos/l2-firmware-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 dispatch-census) pin=84be35b489a8904b0b2f2deef1ebee0a52ac22aa; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 metadata-handlers) pin=0881f11b87d73f8ff114a4ce7ba827db62e43efb; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 fifo-wire) pin=89de27480fece98a61ff4f44a382edfd330d254b; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 fifo-replay) pin=fd87b7028e86817b92e6bc3ea26801a25a609acc; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 no-rats) pin=c5b338ea183f2d6a9f1c70f0bbacad147895471c; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 device-min) pin=93d8fe5982670fdbe184edc7310c2fcd6046c67f; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 channel-min) pin=551aabb7411f6efff186f80fc4dfa126fabf4a62; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 display-min) pin=fc1a954bffc7a31d3e462a334c05af2ff98fb3a3; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 client-min) pin=4a591af7ed263f8ed65ac9c7bf86f4ad1e0031d7; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 group-min) pin=63a2392f8f0e53ebe52b60882b09762383070939; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 vaspace-min) pin=c4eb54f0885eb2437712e11aa1c6c86a0222f834; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 event-min) pin=c4a41b037e7517ca5683e44f36a0d60a3efaf92b; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 i2c-min) pin=bd0f8eaff44c475fd97c603828afc035cc6127ff; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 observed-controls) pin=0e7692e7117be815119d22a6793b58204a7b9010; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 unqueried-controls) pin=553943beb00af00d9f715810a9137ab70b7fb6d1; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 bif-observe) pin=310bf6a21ca797e9a79f3e4123c21015462b1779; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 bif-replay) pin=acaf783f19fce17588bbe02e0d2ea4bcbda7d2d0; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 bar2-observe) pin=c2e845a78b075c3d7844c23421120cb0d376c249; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 bar2-typed) pin=28a46b354c9d4dc84a93017029be57ea070d9be2; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 queue-dma) pin=6c9282b5084ef833cbf6180c40b2e3e88bcbc60e; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 queue-offset) pin=985e1d865779601cc3414ff2091159530bda653f; driver_branch=modelos/l2-dispatch-615.78.08; kernel_pin=2820acebabb89115c2552470a13231e9cfa5dba9; extra_firmware="nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin"; firmware_directory=${L2_FIRMWARE_DIR:-/workspaces/l2/firmware};;
 *) echo 'usage: build-native.sh native0|nohistory|nonames|unprepared|warmcompute|splitcompute|census-nonames|census-split|promotion-native|missing-fecs|fecs-context|no-cec0-class|fecs-map-only|raw-promote|golden-replay|catalog-lookup|no-boot-3d|catalog-min|no-compute-mmio|watch-observe|watch-direct|combined|watch-replay|all-contexts|no-gr-catalog|no-vgpu-gr|no-gr-rtti|direct-bar0|no-log-map|no-usermode-class|control-phase|direct-dma|flush-owner|no-virtual-proxy|sm-observe|sm-replay|replay-combined|single-frame|watch-shutdown|watch-direct-map|watch-gsp-range|watch-explicit-vas|watch-va-owner|watch-no-range|subdevice-min|ga10x-fw|dispatch-census|metadata-handlers|fifo-wire|fifo-replay|no-rats|device-min|channel-min|display-min|client-min|group-min|vaspace-min|event-min|i2c-min|observed-controls|unqueried-controls|bif-observe|bif-replay|bar2-observe|bar2-typed|queue-dma|queue-offset|dps-optimized' >&2; exit 2;;
esac
src=$base/linux; nv=$base/nvidia; out=$base/build
inputs_pin=5d306454ca2906e3ff6b3b1b084e657180d541ab
if [ ! -d "$src/.git" ]; then git clone --depth 1 --branch archive/modelos/l2-native-v6.18.57 https://github.com/yunwei37/linux.git "$src"; fi
if [ ! -d "$nv/.git" ]; then git clone --depth 16 --branch "$driver_branch" https://github.com/yunwei37/open-gpu-kernel-modules.git "$nv"; fi
# Refuse to overwrite an experiment's tracked changes.
for tree in "$src" "$nv"; do git -C "$tree" diff --exit-code; git -C "$tree" diff --cached --exit-code; done
if ! git -C "$src" cat-file -e "$kernel_pin^{commit}" 2>/dev/null; then git -C "$src" fetch --depth 1 origin "$kernel_pin"; fi
git -C "$src" checkout --detach "$kernel_pin"
if ! git -C "$nv" cat-file -e "$pin^{commit}" 2>/dev/null; then git -C "$nv" fetch --depth 1 origin "$pin"; fi
git -C "$nv" checkout --detach "$pin"
pin=$(git -C "$nv" rev-parse HEAD)
mkdir -p "$base/inputs" "$out/init/modelos_l1"
for name in image.py decode.py normalize.py workload-image.json; do
 git -C "$repo" show "$inputs_pin:serve/gpu-l1/$name" > "$base/inputs/$name"
done
python3 "$base/inputs/image.py" header "$base/inputs/workload-image.json" "$out/init/modelos_l1/l1-image.h"
if [ -e "$src/drivers/modelos-nvidia" ] && [ ! -L "$src/drivers/modelos-nvidia" ]; then echo 'driver link path is occupied' >&2; exit 1; fi
ln -sfn "$nv/kernel-open" "$src/drivers/modelos-nvidia"
cp "$repo/experiments/gpu-l2/native.config" "$out/.config"
if [ -n "$extra_firmware" ]; then "$src/scripts/config" --file "$out/.config" --set-str EXTRA_FIRMWARE "$extra_firmware"; fi
if [ -n "$firmware_directory" ]; then "$src/scripts/config" --file "$out/.config" --set-str EXTRA_FIRMWARE_DIR "$firmware_directory"; fi
# A cached .gen.o must not hide a missing source firmware prerequisite.
python3 - "$out" "$src" <<'FW_INPUTS'
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1]);cfg=dict(line.split('=',1) for line in (out/'.config').read_text().splitlines() if line.startswith('CONFIG_') and '=' in line)
directory=Path(json.loads(cfg['CONFIG_EXTRA_FIRMWARE_DIR']))
if not directory.is_absolute():directory=Path(sys.argv[2])/directory
rows=[]
for name in json.loads(cfg['CONFIG_EXTRA_FIRMWARE']).split():
 p=directory/name
 if not p.is_file():raise SystemExit(f'Missing firmware source {p}; supply L2_FIRMWARE_DIR with the published payload hashes.')
 rows.append(dict(name=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(out/'l2-firmware-inputs.json').write_text(json.dumps(dict(directory=str(directory),files=rows),indent=2)+'\n')
FW_INPUTS
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
python3 - "$out" "$kernel_pin" "$pin" "$inputs_pin" <<'END'
import json,sys,hashlib
from pathlib import Path
Path(sys.argv[1],'l2-build-inputs.json').write_text(json.dumps(dict(kernel=sys.argv[2],driver=sys.argv[3],workload=sys.argv[4],firmware_inputs=json.loads(Path(sys.argv[1],'l2-firmware-inputs.json').read_text()),config_sha256=hashlib.sha256(Path(sys.argv[1],'.config').read_bytes()).hexdigest(),header_sha256=hashlib.sha256(Path(sys.argv[1],'init/modelos_l1/l1-image.h').read_bytes()).hexdigest()),indent=2)+'\n')
END
echo L2_NATIVE_READY
