#!/usr/bin/env python3
"""Rebuild generic bindings from compiled Image metadata,not evidence trees.

Reuse the existing installer. Its raw-capture resource-rebinding phase is
unnecessary here:the Image already contains the typed resource catalog and
GPU mapping table. No GPU instructions/arguments are synthesized.
"""
import importlib.util,inspect,json,re,shutil
from pathlib import Path
REPO=Path(__file__).resolve().parents[3]
def state(root):
 family=json.loads((root/'family.json').read_text())
 handles={b['allocation']:b['memory']for b in family['bindings']}
 text=(root/'state-data.h').read_text()
 m=re.search(r'static const struct state_mapping state_mappings\[\]\s*=\s*\{(.*?)\};',text,re.S);assert m,'Missing compiled mapping table'
 rows=[]
 for body in re.findall(r'\{([^{}]*)\}',m[1]):
  values=[int(re.sub(r'[uUlL]+$','',v.strip()),0)for v in body.split(',')if v.strip()]
  assert len(values)==4,values
  allocation,va,bytes_,offset=values
  rows.append(dict(memory=handles[allocation],va=va,bytes=bytes_,offset=offset))
 assert len(rows)==family['mappings'],('Compiled mapping count',len(rows),family['mappings'])
 return dict(gpu_mappings=rows)
def install(image,root,src,out):
 root.mkdir(exist_ok=True)
 for name in ['family.json','state-data.h','text-reference.json']:
  if(image/name).exists():shutil.copyfile(image/name,root/name)
 for name,target in [('memory.bin',image/'memory.bin'),('linux',src),('native',out)]:
  p=root/name;p.unlink(missing_ok=True);p.symlink_to(target.resolve())
 path=REPO/'serve/gpu-l1/generic/install.py';spec=importlib.util.spec_from_file_location('m3_existing_generic_installer',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 source=inspect.getsource(module.install)
 old="image=json.loads((root/'capture/image.json').read_text());state=image['checkpoints'][0]";assert source.count(old)==1
 source=source.replace(old,'state=_m3_compiled_state(root)')
 a=source.index('    # Rebind typed RM resources');b=source.index('    identities=',a)
 source=source[:a]+'    # Typed resource catalog is already in the compiled primary Image.\n'+source[b:]
 scope=dict(module.__dict__,_m3_compiled_state=state)
 exec(compile(source,str(path)+'[compiled-image adapter]','exec'),scope)
 scope['install'](root)
 return json.loads((root/'family.json').read_text())['batch_size']
