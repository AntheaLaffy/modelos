#!/usr/bin/env python3
"""Qualify the source engine and measure a separate resident-tier account.

Packaged baseline latency is never replaced by observer latency. Each guest
queues independently and releases gpu.lock; every exit notifies the lane.
"""
import argparse,json,os
from pathlib import Path
import signal,subprocess,time
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--end-marker',type=Path,required=True)
p.add_argument('--quality-run',type=Path,help='reuse a completed source-quality milestone for this same engine/model')
a=p.parse_args();state=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent
assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
a.end_marker.parent.mkdir(parents=True,exist_ok=True)
model=Path('/workspaces/models/strata-resident/iq3_s/model-config.json')
meta=json.loads(model.read_text());disk=Path('/var/tmp/modelos-disk-tier')/Path(meta['disk']).name
common=['--disk',str(disk),'--model-config',str(model),'--memory-mib','32768','--resident-required',
 '--headroom-gib','0.5','--prefill','512','--slots','4','--slot-context','8192','--context','8192',
 '--engine-path',str(state/'annotated-build/strata')]
active=None;result=1;stage='source-quality';runs={};error=None

def stopped(signum,frame):
 if active is not None and active.poll() is None:os.killpg(active.pid,signal.SIGTERM)
 raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stopped)

def run(command):
 global active,result
 active=subprocess.Popen(command,start_new_session=True)
 result=active.wait();active=None
 if result:raise RuntimeError(f'{stage} failed: {result}')

try:
 for stage,args in [('source-quality',['--mode','quality','--quality-kind','both','--reference-dir',str(state/'reference'),'--timeout','300']),
                    ('tier-account',['--mode','http','--activity','--shape','2048:16:4','--shape','128:128:1','--shape','128:128:4','--timeout','300'])]:
  if stage=='source-quality' and a.quality_run:
   assert a.quality_run.resolve().is_relative_to(state/'runs') and (a.quality_run/'COMPLETE').exists()
   prior=json.loads((a.quality_run/'config.json').read_text())
   assert prior['executable']==str(state/'annotated-build/strata') and prior['precision']==meta['precision']
   rows=json.loads((a.quality_run/'quality.json').read_text())['records']
   assert len(rows)==12 and sum(r['correct'] for r in rows)==12
   runs[stage]=str(a.quality_run);continue
  while True:
   before=set((state/'runs').iterdir())
   try:run(['python3',str(code/'strata-guest.py'),*common,*args])
   except RuntimeError:
    if result==75:time.sleep(30);continue
    raise
   break
  added=set((state/'runs').iterdir())-before
  assert len(added)==1,added
  target=added.pop();runs[stage]=str(target)
  if stage=='source-quality':
   rows=json.loads((target/'quality.json').read_text())['records']
   assert len(rows)==12 and sum(r['correct'] for r in rows)==12,'source engine integer QA differs from the packaged baseline'
 stage='join-account'
 run(['python3',str(code/'strata-account.py'),runs['tier-account']])
 result=0
except BaseException as exc:
 error=repr(exc);result=result or 1
 raise
finally:
 try:
  if active is not None and active.poll() is None:
   os.killpg(active.pid,signal.SIGTERM);active.wait(timeout=60)
 finally:
  record=dict(stage=stage,returncode=result,error=error,runs=runs,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
  tmp=a.end_marker.with_suffix('.new');tmp.write_text(json.dumps(record)+'\n');os.replace(tmp,a.end_marker)
