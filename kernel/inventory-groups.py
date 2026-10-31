#!/usr/bin/env python3
"""Input accounting for ThinLTO archives and separately built NVIDIA core."""
import argparse,collections,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('profile');a=p.parse_args()
out=Path('/workspaces/build')/a.profile
rows=collections.defaultdict(lambda:{'objects':0,'object_file_bytes':0,'main_source_full_lines':0})
seen=set()
for ar in list(out.glob('*/built-in.a'))+list(out.glob('arch/*/built-in.a'))+list(out.glob('lib/lib.a'))+list(out.glob('arch/*/lib/lib.a')):
 for name in subprocess.check_output(['ar','t',str(ar)],text=True).splitlines():
  obj=Path(name); obj=obj if obj.is_absolute() else ar.parent/obj;obj=obj.resolve()
  if obj in seen:continue
  seen.add(obj)
  try:rel=str(obj.relative_to(out))
  except ValueError:rel='drivers/modelos-nvidia/linked-native-core.o'
  group='/'.join(rel.split('/')[:3]) if rel.startswith('arch/') else rel.split('/')[0]
  if 'modelos-nvidia' in rel:group='drivers/modelos-nvidia'
  r=rows[group];r['objects']+=1;r['object_file_bytes']+=obj.stat().st_size
  cmd=obj.with_name('.'+obj.name+'.cmd')
  if cmd.exists():
   m=re.search(r'^source_.*?\s*:=\s*(.+)$',cmd.read_text(),re.M)
   if m:
    s=Path(m[1]);s=s if s.is_absolute() else Path('/workspaces/src/linux')/s
    if s.is_file():r['main_source_full_lines']+=len(s.read_bytes().splitlines())
nv=Path('/workspaces/src/open-gpu-kernel-modules/src/nvidia');core={}
if 'gpu' in a.profile:
 inputs=set();objects=[]
 for dep in (nv/'_out/Linux_x86_64').glob('*.d.to_be_processed'):
  t=dep.read_text().replace('\\\n',' ').split(':',1)[-1]
  m=re.search(r'(?:^|\s)([^\s:]+\.(?:c|cpp|S))(?:\s|$)',t)
  if m:
   f=(nv/m[1]).resolve()
   if f.is_file():inputs.add(f)
  o=dep.with_name(dep.name.removesuffix('.d.to_be_processed')+'.o')
  if o.is_file():objects.append(o)
 core={'main_source_files':len(inputs),'main_source_full_lines':sum(len(f.read_bytes().splitlines()) for f in inputs),'native_input_objects':len(objects),'native_input_object_file_bytes':sum(o.stat().st_size for o in objects)}
print(json.dumps({'profile':a.profile,'linux_archive_inputs':dict(sorted(rows.items())),'nvidia_core_inputs':core,'definition':'Pre-link input accounting, not resident machine-code size. ThinLTO object bytes include LLVM IR and metadata. NVIDIA core source lines include full selected C/generated inputs, not preprocessed/live LOC; final GC discards code. Archive parents are not double-counted.'},indent=2))

