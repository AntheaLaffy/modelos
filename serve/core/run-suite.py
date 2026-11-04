#!/usr/bin/env python3
"""Resident-expert target (Q73); historical disk-expert tuning is retired.

One NVFP4 performance guest with the required HTTP shapes, then one C1 quality
engine. GPU jobs queue through strata-guest.py and release the lock on exit.
"""
import argparse,atexit,json,pathlib,signal,subprocess,time
base=pathlib.Path('/workspaces/build/core-strata');code=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--disk',type=pathlib.Path,default=pathlib.Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'))
p.add_argument('--memory-mib',type=int)
p.add_argument('--model-config',type=pathlib.Path)
p.add_argument('--fresh-http',action='store_true')
p.add_argument('--http-only',action='store_true')
p.add_argument('--http-timeout',type=int,default=2400)
p.add_argument('--end-marker',type=pathlib.Path)
a=p.parse_args();active=None;job_ok=False;stage=None;last_stage=None;run=None
if a.end_marker:
 assert a.end_marker.resolve().is_relative_to(base/'jobs') and not a.end_marker.exists()
 a.end_marker.parent.mkdir(parents=True,exist_ok=True)
 def notify_end():
  tmp=a.end_marker.with_suffix('.new')
  tmp.write_text(json.dumps(dict(returncode=0 if job_ok else 1,stage=last_stage or stage,run=str(run) if run else None))+'\n')
  tmp.replace(a.end_marker)
 atexit.register(notify_end)
tag=json.loads(a.model_config.read_text())['quant'].lower() if a.model_config else 'nvfp4'
memory=a.memory_mib or (32768 if a.model_config else 53248)
blocked=base/(tag.upper()+'_RESIDENT_BLOCKED')
blocked.unlink(missing_ok=True)

def interrupted(signum,frame):
 if active is not None and active.poll() is None:active.terminate()
 raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
common=['--disk',str(a.disk),'--memory-mib',str(memory),'--resident-required',
 '--headroom-gib', '0.5' if a.model_config else '2',
 '--prefill', '512' if a.model_config else '2048',
 '--slots','4','--slot-context','8192','--context','8192']
if a.model_config:common+=['--model-config',str(a.model_config)]
status=base/'resident-suite-status.json'
rows=json.loads(status.read_text()) if status.exists() else []
for stage,args in (
 (tag+'-resident-http',['--mode','http','--shape','2048:16:4','--shape','128:128:1','--shape','128:128:4','--timeout',str(a.http_timeout)]),
 (tag+'-resident-quality',['--mode','quality','--quality-kind','both','--reference-dir',str(base/'reference'),'--timeout','1800'])):
 if a.http_only and stage.endswith('-quality'):continue
 last_stage=stage
 full=common+args
 if not (a.fresh_http and stage.endswith('-http')) and any(r['stage']==stage and r['args']==full and r['returncode']==0 and pathlib.Path(r['run'],'COMPLETE').exists() for r in rows):continue
 while True:
  before=set((base/'runs').glob('*'))
  with (base/(stage+'-launch.log')).open('a') as log:
   try:
    active=subprocess.Popen(['python3',str(code/'strata-guest.py'),*full],stdout=log,stderr=subprocess.STDOUT)
    result=active.wait()
   finally:
    if active is not None and active.poll() is None:active.terminate();active.wait(timeout=60)
    active=None
  if result==75:time.sleep(30);continue
  added=set((base/'runs').glob('*'))-before
  run=max(added,key=lambda x:x.name) if added else None
  rows.append(dict(stage=stage,args=full,returncode=result,run=str(run) if run else None))
  status.write_text(json.dumps(rows,indent=2)+'\n')
  print(json.dumps(rows[-1]),flush=True)
  if result:
   blocked.write_text(json.dumps(rows[-1])+'\n')
   raise SystemExit('Resident target execution blocked; diagnose without disk-expert fallback')
  break
if not a.http_only:
 (base/(tag.upper()+'_RESIDENT_COMPLETE')).write_text('HTTP shapes and fixed BF16 quality completed; inspect resident gate and boundaries.\n')
job_ok=True
