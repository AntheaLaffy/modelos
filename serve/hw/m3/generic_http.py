#!/usr/bin/env python3
"""Install an isolated snapshot of the existing M1 HTTP/text/Step path."""
import fcntl,hashlib,json,re,shutil
from pathlib import Path
CACHE=Path('/workspaces/serve/generic-build-cache')
REPO=Path(__file__).resolve().parents[3]
def install(src,out,bindings=None,identity=None):
 with(CACHE/'build.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  shutil.copyfile(CACHE/'linux/init/modelos.c',src/'init/modelos.c')
  for name in ['text-aot.bin','net-stack.bin']:(src/'init/modelos_serve'/name).unlink(missing_ok=True)
  shutil.copytree(CACHE/'linux/init/modelos_serve',src/'init/modelos_serve',symlinks=True,dirs_exist_ok=True)
  shutil.copytree(CACHE/'linux/drivers/modelos-net',src/'drivers/modelos-net',dirs_exist_ok=True)
  shutil.copyfile(CACHE/'linux/include/linux/modelos_net.h',src/'include/linux/modelos_net.h')
  core=src/'init/modelos_serve'
  if bindings:shutil.copytree(bindings,core/'core',dirs_exist_ok=True)
  if identity:
   with Path(identity['payload']).open('rb')as payload:weights=list(hashlib.file_digest(payload,'sha256').digest())
   code=list(bytes.fromhex(identity['code_sha256']))
   image=core/'core/image.rs';text=image.read_text()
   text,n=re.subn(r'weights:\[[^]]*\],code:\[[^]]*\]','weights:'+str(weights)+',code:'+str(code),text)
   assert n==1,'Missing typed Image identity';image.write_text(text)

  # The cache may currently contain the threaded control. Select the
  # published owner sources explicitly;do not infer mode from stale links.
  for source,dest in [('serve/core/http-owner.c','core_transport.c'),('serve/cpu-text/owner-platform.c','kernel-platform.c'),('serve/cpu-text/bridge.h','bridge.h'),('serve/net/net.h','net.h')]:
   shutil.copyfile(REPO/source,core/dest)
  (core/'Makefile').write_text('include $(src)/core/Makefile.kernel\nobj-y += kernel-platform.o text_aot.o net_stack.o\n'+''.join('quiet_cmd_'+tag+' = COPY $@\n      cmd_'+tag+' = cp $(src)/'+name+' $@\n$(obj)/'+obj+': $(src)/'+name+' FORCE\n\t$(call if_changed,'+tag+')\ntargets += '+obj+'\n'for tag,name,obj in [('m3_text','text-aot.bin','text_aot.o'),('m3_net','net-stack.bin','net_stack.o')]))
  pinned=Path('/workspaces/hw/m3/http-components.json')
  frozen=json.loads(pinned.read_text())if pinned.exists()else None
  # Resolve immutable component objects now,not a mutable shared cache link.
  components={}
  for name in ['text-aot.bin','net-stack.bin']:
   p=core/name;target=Path(frozen['components'][name]['path'])if frozen else p.resolve(strict=True);p.unlink(missing_ok=True);p.symlink_to(target)
   components[name]=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
   if frozen:assert components[name]==frozen['components'][name],('Pinned component changed',name)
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
