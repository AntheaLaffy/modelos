#!/usr/bin/env python3
"""Freeze an exact native candidate, its generated plans, sources and provenance."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--build',type=Path,default=Path('/workspaces/build/gpu-serve/modelos-l1-efi'));p.add_argument('--name');p.add_argument('--destination',type=Path);a=p.parse_args();repo=Path('/workspaces/repository');src=Path('/workspaces/src/linux-serve');nv=Path('/workspaces/src/nvidia-modelos');variant=Path('/workspaces/build/gpu-serve/throughput')/(json.loads((Path('/workspaces/repository')/'serve/gpu-l1/throughput/selected.json').read_text()).get('backend','fast') if a.stage=='fast' else a.stage);out=a.destination or variant.parent/('native-tcp-'+(a.name or a.stage));out.mkdir(parents=True,exist_ok=False);(out/'arch/x86/boot').mkdir(parents=True)
assert (a.build/'vmlinux').stat().st_mtime>=(a.build/'init/modelos_l1/l1-launch.h').stat().st_mtime
for name in ['vmlinux','.config']:shutil.copyfile(a.build/name,out/name)
shutil.copyfile(a.build/'arch/x86/boot/bzImage',out/'arch/x86/boot/bzImage')
headers=out/'headers';headers.mkdir()
for name in ['l1-plan.h','l1-launch.h','l1-image.h']:shutil.copyfile(a.build/'init/modelos_l1'/name,headers/name)
for name in ['parallel.cu','qwen-gpu.h','parallel.cubin','parallel-compiler.json','graph.json']:shutil.copyfile(variant/name,out/name)
for name,expected in json.loads((variant/'parallel-compiler.json').read_text()).get('dependencies',{}).items():
 assert Path(name).name==name and hashlib.sha256((variant/name).read_bytes()).hexdigest()==expected
 shutil.copyfile(variant/name,out/name)
shutil.copyfile(repo/'serve/gpu-l1/resource-trace.json',out/'resource-trace.json')
model_file=Path('/workspaces/build/gpu-serve/throughput/long/model.json')
if model_file.exists():
 model=json.loads(model_file.read_text())
 for overlay in model['overlays']+[model['gpu_header']]:
  data=Path(overlay['file']);shutil.copyfile(data,out/data.name);overlay['file']=str(out/data.name)
 (out/'model.json').write_text(json.dumps(model,indent=2)+'\n')

patch=subprocess.check_output(['git','-C',str(src),'diff','--binary','HEAD','--']);(out/'source.patch').write_bytes(patch)
def git(path,*args):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
audit=json.loads(subprocess.check_output(['python3',str(repo/'kernel/audit-entry.py'),str(out/'vmlinux')],text=True));(out/'entry.json').write_text(json.dumps(audit,indent=2)+'\n')
symbols=subprocess.check_output(['nm',str(out/'vmlinux')],text=True);import re
assert not re.search(r' [tT] (do_mmap|handle_mm_fault|start_thread|user_mode_thread)$',symbols,re.M)
assert not audit['remaining_user_entry_symbols'] and not audit['cpu_syscall_return_instructions']
metadata={'stage':a.stage,'source_linux':git(src,'rev-parse','HEAD'),'linux_patch_sha256':sha(out/'source.patch'),'linux_dirty':bool(patch),'source_nvidia':git(nv,'rev-parse','HEAD'),'controller_git':git(repo,'rev-parse','HEAD'),'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},'static_user_audit_pass':True,'conditions':'kernel-only Qwen; guest RAM 8 GiB, 4 vCPUs; no initrd; exclusive GPU flock required'};(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n');print(out,flush=True)
