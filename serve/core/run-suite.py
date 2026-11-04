#!/usr/bin/env python3
"""Resume the Strata baseline, one guest/cohort at a time, releasing gpu.lock between runs.

The primary 2048/16 C4 cohort selects among one-variable budget/slot changes.
Valid individual cells survive a host deadline; a timeout is not an OOM result.
Raw measurements remain under /workspaces and are never staged by this tool.
"""
import argparse,json,pathlib,subprocess,time,re,signal
base=pathlib.Path('/workspaces/build/core-strata');code=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--disk',type=pathlib.Path,default=pathlib.Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'))
a=p.parse_args()
active=None
def interrupted(signum,frame):
 if active is not None and active.poll() is None:
  active.terminate()
 raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
disk=a.disk.resolve()
assert disk==pathlib.Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'), 'This suite qualifies only the local disk tier'
status=base/'suite-status.json';summary=json.loads(status.read_text()) if status.exists() else []
profiles=[('auto',[]),('ram20',['--ram-budget','20']),
 ('slots4-8k',['--slot-context','8192']),
 ('slots4-8k-ctx8k',['--slot-context','8192','--context','8192']),
 ('slots2-8k-ctx8k',['--slots','2','--slot-context','8192','--context','8192'])]
def persist():
 t=status.with_suffix('.tmp');t.write_text(json.dumps(summary,indent=2)+'\n');t.replace(status)
def config_signature(config):
 args=config['args']
 def value(flag,default):return args[args.index(flag)+1] if flag in args else default
 b=value('--ram-budget','auto')
 return (str(float(b)) if b!='auto' else b,value('--batch','4'),value('--batch-max-context','65536'),value('--max-context','262144'),config.get('planner_ssd_gbps'),config.get('unbuffered_load'),value('--prefill','auto'))
def expected_signature(extra):
 def value(flag,default):return extra[extra.index(flag)+1] if flag in extra else default
 b=value('--ram-budget','auto')
 return (str(float(b)) if b!='auto' else b,value('--slots','4'),value('--slot-context','65536'),value('--context','262144'),float(value('--ssd-gbps',0)) or None,int(value('--unbuffered',-1)) if '--unbuffered' in extra else None,value('--prefill','auto'))
def local_run(path):
 try:return json.loads((path/'guest.json').read_text())['disk_backing']==str(disk)
 except (FileNotFoundError,KeyError,json.JSONDecodeError):return False
def existing(extra,length,clients,mode="http"):
 for p in sorted((base/'runs').glob('*-'+mode),reverse=True):
  if not local_run(p):continue
  try:
   config=json.loads((p/'config.json').read_text());data=json.loads((p/('http-matrix.json' if mode=='http' else 'matrix.json')).read_text())
  except (FileNotFoundError,json.JSONDecodeError):continue
  if config.get('activity') or config.get('capture') or config.get('engine_modified'):continue
  if config_signature(config)!=expected_signature(extra):continue
  for index,c in enumerate(data):
   if c['prompt_tokens']!=length or c['clients']!=clients:continue
   if len(data)!=1 and not(index==0 and length==64 and clients==1):continue
   if len(c['requests'])==clients and all(len(r['output_ids'])==16 for r in c['requests']):return p,c
 return None,None
def run(name,args):
 global active
 for previous in reversed(summary):
  if previous['stage']==name and previous['args']==args and previous['returncode']==0:
   path=pathlib.Path(previous['run'])
   if local_run(path) and (path/'COMPLETE').exists():return previous,path
 while True:
  before=set((base/'runs').glob('*'))
  with (base/(name+'-launch.log')).open('a') as log:
   try:
    active=subprocess.Popen(['python3',str(code/'strata-guest.py'),'--disk',str(disk),*args],stdout=log,stderr=subprocess.STDOUT)
    result=active.wait()
   finally:
    if active is not None and active.poll() is None:
     active.terminate();active.wait(timeout=45)
    active=None
  if result==75:time.sleep(30);continue
  added=set((base/'runs').glob('*'))-before;p=max(added,key=lambda p:p.name) if added else None
  row=dict(stage=name,args=args,returncode=result,run=str(p) if p else None)
  summary.append(row);persist();print(json.dumps(row),flush=True)
  if pathlib.Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').exists():raise SystemExit('GPU stop marker')
  if result:
   log=(base/(name+'-launch.log')).read_text(errors='replace')
   console=(p/'console.log').read_text(errors='replace') if p else ''
   if not re.search(r'TimeoutExpired|out of memory|bad_alloc|allocation failed|cannot allocate|not enough.*(?:memory|RAM)|Killed process.*strata',log+console,re.I):raise SystemExit('Non-capacity/non-time-budget failure; diagnose before another guest')
  return row,p
def cell(name,extra,length,clients,mode="http"):
 p,c=existing(extra,length,clients,mode)
 if c:return p,c
 row,p=run(f'{name}-{mode}-{length}-c{clients}',['--mode',mode,'--length',str(length),'--clients',str(clients),'--timeout','2400' if clients==4 and length==2048 else '1200',*extra])
 return existing(extra,length,clients,mode)
while not disk.with_name('READY').exists():time.sleep(30)
assert disk.stat().st_size==(pathlib.Path('/workspaces/models/strata-nvfp4/pack-9b70ad3f.raw')).stat().st_size
qualified=[]
for name,extra in profiles:
 p,c=cell(name,extra,2048,4)
 if c:qualified.append((c['output_tok_s'],name,extra))
if not qualified:raise SystemExit('No complete 2048/16 C4 cohort within bounded guest budgets; retain partial measurements')
# virtio advertises a rotational disk, so the production planner assumes
# 0.15 GB/s. The local measured busy-time rate is about 2.76 GB/s. Test only
# existing engine knobs, one at a time, against the current best profile.
for suffix,change in (('ssd2.76',['--ssd-gbps','2.76']),('direct',['--unbuffered','1']),
                      ('prefill2048',['--prefill','2048'])):
 _,parent,prior=max(qualified)
 trial=prior+change
 p,c=cell(parent+'-'+suffix,trial,2048,4)
 if c:qualified.append((c['output_tok_s'],parent+'-'+suffix,trial))
score,name,extra=max(qualified)
(base/'selected-profile.json').write_text(json.dumps(dict(profile=name,args=extra,disk_backing=str(disk),criterion='production HTTP/SSE text, 2048/16 C4 after one 64/16 warmup, fresh guest per cell',score=score),indent=2)+'\n')
for length,clients in ((64,1),(64,4),(2048,1)):
 p,c=cell(name,extra,length,clients)
 if not c:raise SystemExit('Selected profile did not complete its required cell')
for length,clients in ((64,1),(64,4),(2048,1),(2048,4)):
 p,c=cell(name+'-pipe',extra,length,clients,mode='matrix')
 if not c:raise SystemExit('Selected profile engine-internal control did not complete')
for kind in ('qa','generation'):
 row,p=run('quality-'+kind,['--mode','quality','--quality-kind',kind,'--reference-dir',str(base/'reference'),'--timeout','1200',*extra])
 if row['returncode']:raise SystemExit('Quality execution gate failed')
row,p=run('upstream',['--mode','upstream','--timeout','2400',*extra])
if row['returncode']:raise SystemExit('Upstream benchmark did not complete')
(base/'BASELINE_COMPLETE').write_text('Required HTTP/pipe cells, selected-profile BF16 quality and upstream suite completed.\n')
# Keep observation and source-compiled control out of baseline latency. The
# source engine is also the kernel-identical control for subsequent capture.
for length,clients in ((64,1),(64,4),(2048,1),(2048,4)):
 row,p=run(f'account-{length}-c{clients}',['--mode','http','--length',str(length),
  '--clients',str(clients),'--activity','--engine-path',str(base/'annotated-build/strata'),
  '--timeout','2400',*extra])
 if row['returncode']:raise SystemExit('Source-observed account execution failed')
 subprocess.run(['python3',str(code/'strata-account.py'),str(p)],check=True)
 control_path,control=existing(extra,length,clients)
 observed=json.loads((p/'http-matrix.json').read_text())[0]
 expected={tuple(r['input_ids']):r['output_ids'] for r in control['requests']}
 exact=all(expected.get(tuple(r['input_ids']))==r['output_ids'] for r in observed['requests'])
 (p/'source-control-gate.json').write_text(json.dumps(dict(exact_output_ids=exact,
  boundary='same HTTP chat inputs and 16 committed outputs; packaged vs source-built observer; not BF16 parity'))+'\n')
 if not exact:raise SystemExit('Source-built output IDs differ; account is not interchangeable with packaged baseline')
row,p=run('segmented-capture',['--mode','matrix','--length','64','--clients','1',
 '--engine-path',str(base/'annotated-build/strata'),'--capture','--timeout','2400',*extra])
if row['returncode']:raise SystemExit('Real-engine segmented capture needs diagnosis')
(base/'SUITE_COMPLETE').write_text('Baseline, separate source account and segmented capture completed; native replay remains separate.\n')
print('SUITE_COMPLETE',flush=True)
