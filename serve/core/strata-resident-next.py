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
import time

state=Path('/workspaces/build/core-strata')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--model-config',type=Path,required=True)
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
 local=Path('/var/tmp/modelos-disk-tier');destination=local/source.name
 images=list(local.glob('*.raw'))
 assert len(images)<=1, 'only one local model image is authorized'
 if images!=[destination]:
  old=local/'pack-9b70ad3f.raw'
  assert images==[old], 'refuse to delete an unknown local image'
  assert subprocess.run(['fuser',str(old)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==1, 'model still open'
  (local/'READY').unlink(missing_ok=True)
  old.unlink()
 if not (local/'READY').exists():
  subprocess.run(['cp','--sparse=always',str(source),str(destination)],check=True)
  subprocess.run(['sync','-f',str(destination)],check=True)
  assert source.stat().st_size==destination.stat().st_size
  (local/'READY').write_text(model['repo']+' '+model['revision']+' '+model['quant']+'\n')
 subprocess.run(['python3',str(Path(__file__).with_name('run-suite.py')),
  '--disk',str(destination),'--model-config',str(a.model_config),'--memory-mib','32768'],check=True)
