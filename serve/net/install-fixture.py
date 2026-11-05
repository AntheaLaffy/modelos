#!/usr/bin/env python3
"""Install only the CPU M2 fixture in a private Linux worktree/output."""
import argparse,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('linux',type=Path);p.add_argument('output',type=Path);p.add_argument('--text-runtime',type=Path,default=Path('/workspaces/serve/text-build'));p.add_argument('--stack',type=Path,default=Path('/workspaces/net/stack/net-stack.o'));p.add_argument('--tokenizer',type=Path,default=Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json'));a=p.parse_args()
root=Path(__file__).resolve().parent
src=a.linux/'init/modelos_net_fixture';src.mkdir(exist_ok=True)
out=a.output/'init/modelos_net_fixture';out.mkdir(parents=True,exist_ok=True)
for name in ['fixture.c','net.h']:shutil.copyfile(root/name,src/name)
for name in ['bridge.h','http-service.h']:shutil.copyfile(root.parent/'cpu-text'/name,src/name)
shutil.copyfile(a.text_runtime/'text-aot.o',out/'text-aot.o')
shutil.copyfile(a.stack,out/'net-stack.o')
(src/'Makefile').write_text('''# SPDX-License-Identifier: MIT
obj-y += fixture.o text-aot.o
obj-$(CONFIG_MODELOS_POLL_NET) += net-stack.o
ccflags-y += -I$(obj)
''')
(out/'text-asset.h').write_text(f'#define MODELOS_TEXT_ASSET_PHYS 0x800000000ULL\n#define MODELOS_TEXT_ASSET_BYTES {a.tokenizer.stat().st_size}UL\n')
make=a.linux/'init/Makefile';s=make.read_text();line='obj-$(CONFIG_MODELOS_NET_FIXTURE) += modelos_net_fixture/\n'
if line not in s:make.write_text(s+'\n'+line)
kconfig=a.linux/'init/Kconfig';s=kconfig.read_text()
if 'config MODELOS_NET_FIXTURE\n' not in s:kconfig.write_text(s+'''\nconfig MODELOS_NET_FIXTURE
 bool "CPU-only ModelOS HTTP/SSE transport fixture"
 depends on MODELOS_KERNEL_ONLY && (MODELOS_POLL_NET || (INET && VIRTIO_NET))
 help
   Link the external production text component and fixed-token fixture.
   Used to compare owner-polled TCP with Linux TCP without GPU passthrough.
''')
entry=a.linux/'init/modelos.c';s=entry.read_text()
if 'modelos_net_fixture_enter();' not in s:
 marker='void __noreturn modelos_enter(void)\n{'
 s=s.replace(marker,'''#ifdef CONFIG_MODELOS_NET_FIXTURE
void __noreturn modelos_net_fixture_enter(void);
#endif
'''+marker+'''
#ifdef CONFIG_MODELOS_NET_FIXTURE
 modelos_net_fixture_enter();
#endif''');entry.write_text(s)
