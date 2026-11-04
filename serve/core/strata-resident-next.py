#!/usr/bin/env python3
"""Activate one prepared low-bit image after the resident NVFP4 control ends.

The local exception permits only one timed model image. Never remove it while
it is open, and never hold gpu.lock during a network-PVC-to-local copy. The
subsequent suite acquires the lock separately for each guest.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import shutil
import time

state=Path('/workspaces/build/core-strata')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--model-config',type=Path,required=True)
p.add_argument('--restore-only',action='store_true',help='restore the local disk image without rerunning completed suites')
a=p.parse_args()
assert a.model_config.resolve().is_relative_to('/workspaces/models/strata-resident')
with (state/'resident-next.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  if (state/'NVFP4_RESIDENT_BLOCKED').exists():
   raise SystemExit('NVFP4 resident control blocked; retaining its local image')
  if (state/'NVFP4_RESIDENT_COMPLETE').exists() and a.model_config.exists():break
  time.sleep(30)
 model=json.loads(a.model_config.read_text());source=Path(model['disk'])
 assert source.resolve().is_relative_to('/workspaces/models/strata-resident') and source.exists()
 assert not os.path.ismount(source.parent/'prepare-mount')
 # Match setup.py's shipped CJK draft-vocabulary default. The public MTP
 # conversion writes a full head; the production subset saves VRAM without
 # changing the main model. Retain only its runtime copy of converted data.
 if model.get('draft_vocab')!='cjk':
  root=source.parent/'prepare-mount'
  assert not list(root.iterdir()), 'refuse to hide files at the preparation mount'
  subprocess.run(['mount','-t','ext4','-o','loop',str(source),str(root)],check=True)
  try:
   subprocess.run([str(state/'image/opt/strata/terminal/python/bin/python3'),'-c',
    'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import setup; setup.refresh_draft_vocab(Path(sys.argv[2]),"cjk")',
    str(state/'source'),str(root/'mtp/rt')],check=True,
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HOME=str(state/'home'),TMPDIR=str(state/'tmp')))
   assert (root/'mtp/rt/experts.bin').is_file() and (root/'mtp/rt/dense.bin').is_file()
   for path in (root/'mtp/tensors').glob('*.bin'):path.unlink()
   (root/'mtp/mtp-q2_0.gguf').unlink(missing_ok=True)
   model['draft_vocab']='cjk'
   if 'CJK draft subset' not in model['precision']:model['precision']+='; CJK draft subset'
   (root/'model-config.json').write_text(json.dumps(model,indent=2)+'\n')
   a.model_config.write_text(json.dumps(model,indent=2)+'\n')
   subprocess.run(['sync','-f',str(root)],check=True)
   subprocess.run(['fstrim','--quiet-unsupported',str(root)],check=True)
  finally:
   subprocess.run(['umount',str(root)],check=True)
 local=Path('/var/tmp/modelos-disk-tier');local.mkdir(parents=True,exist_ok=True);destination=local/source.name
 images=list(local.glob('*.raw'))
 assert len(images)<=1, 'only one local model image is authorized'
 if images and images!=[destination]:
  assert len(images)==1, 'expected the previous local model image'
  old=images[0]
  if old.name!='pack-9b70ad3f.raw':
   # Only retire a previously prepared, completed candidate. READY binds its
   # exact public revision and basename; unknown local files are never deleted.
   repo,revision,quant=(local/'READY').read_text().split()
   assert quant in ('UD-Q3_K_XL','IQ3_S','IQ3_XXS','IQ2_XS')
   previous=json.loads((Path('/workspaces/models/strata-resident')/quant.lower()/'model-config.json').read_text())
   assert previous['repo']==repo and previous['revision']==revision and Path(previous['disk']).name==old.name
   assert any((state/(quant.upper()+'_RESIDENT_'+status)).exists() for status in ('BLOCKED','COMPLETE'))
  assert subprocess.run(['fuser',str(old)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==1, 'model still open'
  (local/'READY').unlink(missing_ok=True)
  old.unlink()
 expected_ready=model['repo']+' '+model['revision']+' '+model['quant']+'\n'
 if (local/'READY').exists():
  assert (local/'READY').read_text()==expected_ready and destination.exists()
  assert source.stat().st_size==destination.stat().st_size
 else:
  assert shutil.disk_usage(local).free>=source.stat().st_blocks*512+(512<<20), 'local disk lacks room for the sparse model image'
  print('STRATA_RESTORE copying existing PVC image to local disk; no GPU lock held',flush=True)
  subprocess.run(['cp','--sparse=always','--reflink=never',str(source),str(destination)],check=True)
  subprocess.run(['sync','-f',str(destination)],check=True)
  assert source.stat().st_size==destination.stat().st_size
  (local/'READY').write_text(expected_ready)
 if a.restore_only:raise SystemExit(0)
 subprocess.run(['python3',str(Path(__file__).with_name('run-suite.py')),
  '--disk',str(destination),'--model-config',str(a.model_config),'--memory-mib','32768'],check=True)
