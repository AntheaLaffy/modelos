#!/usr/bin/env python3
"""Install an isolated snapshot of the existing M1 HTTP/text/Step path."""
import fcntl,hashlib,re,shutil
from pathlib import Path
CACHE=Path('/workspaces/serve/generic-build-cache')
def install(src,out):
 with(CACHE/'build.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  shutil.copyfile(CACHE/'linux/init/modelos.c',src/'init/modelos.c')
  shutil.copytree(CACHE/'linux/init/modelos_serve',src/'init/modelos_serve',symlinks=True,dirs_exist_ok=True)
  shutil.copytree(CACHE/'linux/drivers/modelos-net',src/'drivers/modelos-net',dirs_exist_ok=True)
  shutil.copyfile(CACHE/'linux/include/linux/modelos_net.h',src/'include/linux/modelos_net.h')
  core=src/'init/modelos_serve'
  # Resolve immutable component objects now,not a mutable shared cache link.
  components={}
  for name in ['text-aot.bin','net-stack.bin']:
   p=core/name;target=p.resolve(strict=True);p.unlink();p.symlink_to(target)
   components[name]=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
  (out/'init/modelos_serve').mkdir(exist_ok=True)
  shutil.copyfile(core/'core.h',out/'init/modelos_serve/core.h')
 for file,line in [(src/'drivers/Kconfig','source "drivers/modelos-net/Kconfig"'),(src/'drivers/Makefile','obj-$(CONFIG_MODELOS_POLL_NET) += modelos-net/'),(src/'init/Makefile','obj-$(CONFIG_MODELOS_SERVE) += modelos_serve/')]:
  s=file.read_text()
  if line not in s:file.write_text(s+'\n'+line+'\n')
 kconfig=src/'init/Kconfig';s=kconfig.read_text()
 if 'config MODELOS_SERVE\n'not in s:
  kconfig.write_text(s+'\nconfig MODELOS_SERVE\n bool "ModelOS owner HTTP service"\n depends on MODELOS && MODELOS_POLL_NET\n')
 asset=core/'text-asset.h';text=asset.read_text()
 address=int(re.search(r'MODELOS_TEXT_ASSET_PHYS (0x[0-9a-fA-F]+)ULL',text)[1],16)
 size=int(re.search(r'MODELOS_TEXT_ASSET_BYTES (\d+)ULL',text)[1])
 tokenizer=Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json');assert tokenizer.stat().st_size==size
 return dict(text_asset=str(tokenizer),text_asset_bytes=size,text_asset_phys=address,components=components)
