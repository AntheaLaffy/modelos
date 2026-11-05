#!/usr/bin/env python3
"""Install the core into a lane-private Linux worktree, never the shared tree."""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('kernel',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parent
selected=json.loads((root.parent/'gpu-l1/throughput/selected.json').read_text())
assert selected['backend']=='alpin-hybrid'
identity=hashlib.sha256(bytes.fromhex(selected['cubin_sha256'])+bytes.fromhex(selected['prefill_cubin_sha256'])).digest()
weights=bytes.fromhex('15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb')
image='// SPDX-License-Identifier: MIT\n// Builder-pinned AlpinDale image; the existing loader validates its binary bundle.\n'
image+=f'const IMAGE_ID:Identity=Identity{{weights:{list(weights)},code:{list(identity)},layout:1,platform:120,adapter:0}};\n'
image+='const IMAGE_BOUNDS:Envelope=Envelope{host:8<<30,device:8<<30,weights_host:1280<<20,weights_device:1280<<20,request_host:(512<<20)+8192,request_device:512<<20,max_prompt:1024,max_output:128,max_sequence:2048,vocab:151936,max_batch:1,prefill_quantum:64};\n'
dst=a.kernel/'init/modelos_serve';(dst/'core/src').mkdir(parents=True,exist_ok=True)
(dst/'core/freestanding').mkdir(exist_ok=True)
for src,out in [('freestanding/Cargo.toml','core/freestanding/Cargo.toml'),('kernel.rs','core/kernel.rs'),('src/objects.rs','core/src/objects.rs'),('core.h','core.h'),('transport.c','core_transport.c'),('Makefile.kernel','core/Makefile.kernel')]:
    shutil.copyfile(root/src,dst/out)
(dst/'core/image.rs').write_text(image)
make=dst/'Makefile';original=make.read_text()
if 'core/Makefile.kernel' not in original:
    make.write_text('ifeq ($(CONFIG_MODELOS_L1_TCP),y)\ninclude $(src)/core/Makefile.kernel\nelse\n'+original+'\nendif\n')
print('installed core; request arenas are conservative host/device reservations, not unique-byte measurements')
