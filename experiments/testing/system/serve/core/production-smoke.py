#!/usr/bin/env python3
"""One short native feature gate. Caller holds gpu.lock; raw output outside Git."""
import argparse,concurrent.futures,json,socket,struct,subprocess,sys,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['continuous','prefix'],required=True);a=p.parse_args()
repo=Path(__file__).resolve().parents[2]
# Serve owns the VM launch/device contract. Reuse its command construction only.
runner=repo/'serve/gpu-l1/production/run.py'
saved=sys.argv;sys.argv=[str(runner),'--root',str(a.root),'--repeats','1','--launch','cached','--command-memory','vram','--metadata','copy'];ns={'__file__':str(runner),'__name__':'core_command'}
exec(compile(runner.read_text().split("result={'boundary'")[0],str(runner),'exec'),ns);sys.argv=saved
cmd,run,port,qmp=ns['cmd'],ns['run'],ns['port'],ns['qmp']
batch=ns['b']['batch_size'];cases=json.loads((Path(ns['b']['snapshot'])/'result.json').read_text())['cases']
if batch>1:
 c=cases[0];cases=[dict(input_ids=c['input_ids'][i*128:(i+1)*128],output_ids=c['output_ids'][i*128:(i+1)*128])for i in range(batch)]
long=next(c for c in cases if len(c['input_ids'])==128)
MAGIC=0x31534f4d
def exact(s,n):
 b=b''
 while len(b)<n:
  part=s.recv(n-len(b))
  if not part:raise RuntimeError('EOF')
  b+=part
 return b
def control(op):
 with socket.create_connection(('127.0.0.1',port),timeout=20)as s:
  s.sendall(struct.pack('<4I',MAGIC,op,99999,0));h=struct.unpack('<4I',exact(s,16))
  if op==3:return dict(zip(['live','arena_bytes','admitted','released','peak','user_tasks','steps','prefix_hits','prefix_publishes','prefix_skipped'],struct.unpack('<10Q',exact(s,80))))
  assert h==(MAGIC,17,99999,0),h
def request(case,rid,budget=None,first=None,after=None,cancel_at=None,done=None):
 ids=case['input_ids'];expected=case['output_ids'];budget=budget or len(expected);got=[];times=[]
 if after:assert after.wait(30),'arrival dependency timed out'
 start=time.monotonic()
 try:
  with socket.create_connection(('127.0.0.1',port),timeout=30)as s:
   s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
   s.sendall(struct.pack('<5I',MAGIC,1,rid,len(ids),budget)+struct.pack('<%dI'%len(ids),*ids))
   while True:
    magic,op,id,arg=struct.unpack('<4I',exact(s,16));assert (magic,id)==(MAGIC,rid)
    if op==16:
     got.append(arg);times.append(time.monotonic())
     if first and len(got)==(6 if rid==1 else 1):first.set()
     if cancel_at and len(got)==cancel_at:s.sendall(struct.pack('<4I',MAGIC,2,rid,0))
    elif op==17:assert arg==(1 if cancel_at else 0),(rid,arg);break
    else:raise RuntimeError((rid,op,arg))
  assert got==expected[:len(got)],('tokens',rid,got)
  assert len(got)>=cancel_at if cancel_at else len(got)==budget
  return dict(request=rid,tokens=len(got),cancelled=bool(cancel_at),start=start,first=times[0],done=time.monotonic(),ttft=times[0]-start)
 finally:
  if done:done.set()
record={'mode':a.mode,'batch':batch,'pass':False,'boundary':'TCP through Rust Image/Instance/Request, copied production kernels','rows':[]}
with (run/'boot.log').open('w')as log:
 vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
 try:
  deadline=time.monotonic()+180
  while 'SERVE_READY port=7373'not in (run/'boot.log').read_text(errors='replace'):
   if vm.poll()is not None or time.monotonic()>deadline:raise RuntimeError('service did not start')
   time.sleep(.1)
  if a.mode=='prefix':
   assert batch==1
   record['rows'].append(request(long,1))
   shorts=[c for c in cases if len(c['input_ids'])<128];assert len(shorts)==5
   for rid,c in enumerate(shorts,2):record['rows'].append(request(c,rid))
   record['cached']=control(3);assert record['cached']['prefix_hits']==4,record['cached']
   record['rows'].append(request(long,7)) # overwrites the in-place cached prefix
   record['rows'].append(request(shorts[0],8)) # must miss and rebuild it
  else:
   assert batch in (4,16)
   arrivals=[threading.Event()for _ in range(4)];finished=[threading.Event()for _ in range(2)]
   with concurrent.futures.ThreadPoolExecutor(max_workers=6)as pool:
    jobs=[pool.submit(request,long,1,first=arrivals[0])]
    for i in range(5):
     after=arrivals[i]if i<3 else finished[i-3]
     jobs.append(pool.submit(request,cases[(i+1)%batch],i+2,16,
       first=arrivals[i+1]if i<3 else None,after=after,
       cancel_at=3 if i==2 else None,done=finished[i]if i<2 else None))
    record['rows']=[j.result()for j in jobs]
   old=record['rows'][0]
   record['continuous']=all(old['first']<r['start']<old['done']for r in record['rows'][1:])
  record['stats']=control(3)
  assert record['stats']['live']==record['stats']['arena_bytes']==record['stats']['user_tasks']==0,record['stats']
  assert record['stats']['admitted']==record['stats']['released']==len(record['rows'])
  if a.mode=='continuous':
   assert record['continuous'],'not continuous admission'
   assert record['stats']['peak']>=3
  else:assert record['stats']['prefix_hits']==4 and record['stats']['prefix_skipped']==12
  control(4);record['pass']=True
 except BaseException as e:record['error']=repr(e)
 finally:
  try:ns['helper'].quit_guest(qmp)
  except Exception:vm.terminate()
  try:vm.wait(timeout=10)
  except subprocess.TimeoutExpired:vm.kill();vm.wait()
  record['qemu_exit']=vm.returncode
  (run/'core-result.json').write_text(json.dumps(record,indent=2)+'\n');print(run);print(json.dumps(record,indent=2))
sys.exit(0 if record['pass']else 1)
