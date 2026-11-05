#!/usr/bin/env python3
"""One detached trim job: role/current Image exact HTTP pair and cold starts.

No raw results in Git. A guest holds gpu.lock only through boot and its bounded
request suite. Errors reset through QEMU exit and get a stock CUDA health check.
"""
import argparse,fcntl,hashlib,http.client,importlib.util,json,os,shutil,statistics,subprocess,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];BASE=Path('/workspaces/trim');BUILD=BASE/'gpu-build';CURRENT=Path('/workspaces/hw/eval-image')
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP,client_affinity
sys.path.insert(0,str(REPO/'serve/hw/m3'));from cold import evict
ORACLE=CURRENT/'text-reference.json'
def save(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def digest(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def request(host,case,outputs=None):
 batch=case['batch'];budget=outputs or case['outputs'];texts=case['text']if isinstance(case['text'],list)else[case['text']]
 ids=case['output_ids']if isinstance(case['output_ids'][0],list)else[case['output_ids']];ids=[x[:budget]for x in ids]
 expected_text=case['output_text']if isinstance(case['output_text'],list)else[case['output_text']]
 conn=http.client.HTTPConnection(host,8000,timeout=30);start=time.monotonic_ns();first=None;done=False;tokens=[[]for _ in ids];text=[''for _ in ids];events=[0 for _ in ids]
 try:
  conn.request('POST','/generate',json.dumps(dict(text=texts,stream=True,sampling_params=dict(temperature=0,max_new_tokens=budget,ignore_eos=True,stream_interval=1))),{'Content-Type':'application/json'})
  response=conn.getresponse();assert response.status==200,response.status
  while line:=response.readline():
   if not line.startswith(b'data: '):continue
   if line[6:].strip()==b'[DONE]':done=True;break
   row=json.loads(line[6:]);assert 'error'not in row,row;i=row.get('index',0);assert 0<=i<batch,row
   if first is None:first=time.monotonic_ns()
   tokens[i]=row['output_ids'];text[i]=row.get('text','');events[i]+=1
  end=time.monotonic_ns();assert done and tokens==ids,('tokens',tokens,ids)
  if outputs is None:assert text==expected_text,('text',text,expected_text)
  assert min(events)>=budget,events
  return dict(batch=batch,input=case['input_length'],output=budget,exact_tokens=True,exact_text=outputs is None,tokens=sum(map(len,tokens)),events=events,first_token_monotonic_ns=first,ttft_ms=(first-start)/1e6,complete_ms=(end-start)/1e6,tpot_ms=(end-first)/1e6/(budget-1)if budget>1 else None)
 finally:conn.close()
def ticks(vm):
 out={}
 for row in vm.record['vcpus']:
  f=Path(f'/proc/{vm.pid}/task/{row["tid"]}/stat').read_text().rsplit(')',1)[1].split();out[str(row['index'])]=int(f[11])+int(f[12])
 return out

def guest(root,side,cold=False):
 root.mkdir();r=dict(pass_=False,start=time.time(),side=side,cold=cold,diagnostic=True,boundary='complete text HTTP/SSE on shared small GPU/tap/vhost launcher; original SGLang Qwen BF16 programs')
 try:
  role=side=='role';kernel=root.parent/'bzImage'if role else CURRENT/'bzImage'
  if role:
   command=['qemu-system-x86_64','-kernel',str(kernel)];disk=BUILD/'image.raw';files=[kernel,disk]
  else:
   payload=CURRENT/'memory.bin';asset=Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json');binding=json.loads((CURRENT/'binding.json').read_text());text_pa=binding.get('text_asset_phys',0x300000000)
   command=['qemu-system-x86_64','-kernel',str(kernel),'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon efi=noruntime nokaslr memmap={(payload.stat().st_size+4095)//4096*4}K$0x100000000 memmap={(asset.stat().st_size+4095)//4096*4}K$0x{text_pa:x}','-device',f'loader,file={payload},addr=0x100000000,force-raw=on','-device',f'loader,file={asset},addr=0x{text_pa:x},force-raw=on'];disk=None;files=[kernel,payload,asset]
  r['kernel_sha256']=digest(kernel)
  if cold:r['cold_files']=[evict(p)for p in files]
  with launch(command,root,profile='small',timing_disk=disk,lock_held=True)as vm:
   deadline=time.monotonic()+90
   while True:
    log=(root/'eval-boot.log').read_text(errors='replace')
    if 'SERVE_READY port=8000'in log:break
    if vm.poll()is not None or time.monotonic()>deadline:raise RuntimeError('HTTP readiness failed: '+log[-3000:])
    if any(s in log for s in ['ROLE_RUNTIME_ERROR','ROLE_EXCEPTION','M3_BOOT_END status=-','Kernel panic']):raise RuntimeError('Guest boot fault: '+log[-3000:])
    time.sleep(.01)
   vm.verify();assert vm.record['vhost_verified'];r['qemu_start_monotonic_ns']=vm.record['qemu_start_monotonic_ns'];r['resume_monotonic_ns']=vm.record['guest_resume_monotonic_ns']
   cases=[x for x in json.loads(ORACLE.read_text())if (x.get('batch'),x.get('input_length'),x.get('outputs'))in[(1,128,128),(64,128,128),(1,64,1),(1,512,1)]]
   assert len(cases)==8
   if cold:
    row=next(c for c in cases if c['batch']==1 and c['input_length']==128)
    with client_affinity():r['cases']=[request(vm.host,row,1)]
   else:
    with client_affinity():r['cases']=[request(vm.host,c)for c in cases]
   first=r['cases'][0]['first_token_monotonic_ns'];r['qemu_to_first_token_s']=(first-r['qemu_start_monotonic_ns'])/1e9;r['resume_to_first_token_s']=(first-r['resume_monotonic_ns'])/1e9
   if role:
    log=(root/'eval-boot.log').read_text(errors='replace');assert'M3_BOOT_PROTOCOL_PASS'in log and'M3_GENERIC_SERVICE_READY'in log
    if not cold:
     assert'M3_GENERIC_BUCKET phase=0 batch=64 requests=64'in log and'M3_GENERIC_BUCKET phase=1 batch=64 requests=64'in log
     assert'ROLE_OBJECT_MOVE_PASS'in log
    before=ticks(vm);time.sleep(1);after=ticks(vm);r['idle_vcpu_ticks']={c:after[c]-before[c]for c in before}
   r['matched_tokens']=sum(c['tokens']for c in r['cases']);r['pass_']=True
 except BaseException as e:r['error']=repr(e)
 finally:
  r['vendor_after']=hex(vendor());r['end']=time.time()
  if r['vendor_after']=='0xffff':STOP.write_text('trim role GPU real vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r

def run(job):
 r=dict(pass_=False,start=time.time(),diagnostic=True,guests=[])
 try:
  for side,cold,n in [('role',False,0),('current',False,0)]+[(s,True,i)for i in range(5)for s in ['current','role']]:
   root=job/(f'{side}-cold-{n}'if cold else side)
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(Path(__file__).resolve()),'guest',str(root),'--side',side,*(['--cold']if cold else[])],check=True)
   row=json.loads((root/'done.json').read_text());r['guests'].append(row)
   if row['vendor_after']=='0xffff':raise RuntimeError('Real GPU vendor ffff')
   if not row['pass_']:
    sys.path.insert(0,str(REPO/'serve/hw'));import remap
    try:r['health']=remap.health(job)
    except BaseException:STOP.write_text('trim role GPU stock health failed; last guest '+str(root)+'\n');raise
    raise RuntimeError(row.get('error','token gate failed'))
   if side=='role'and not cold:save(job/'first-pass.json',row)
  r['cold']={s:dict(qemu_median_s=statistics.median(x['qemu_to_first_token_s']for x in r['guests']if x['side']==s and x['cold']),resume_median_s=statistics.median(x['resume_to_first_token_s']for x in r['guests']if x['side']==s and x['cold']))for s in ['role','current']};r['pass_']=True
 except BaseException as e:r['error']=repr(e)
 finally:
  r['end']=time.time();save(job/'done.json',r)
  if not(job/'first-pass.json').exists():save(job/'first-pass.json',r)
def submit(job):
 job=job.resolve();assert job.is_relative_to(BASE);job.mkdir(exist_ok=False)
 with(BASE/'queue.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  shutil.copyfile(BUILD/'arch/x86/boot/bzImage',job/'bzImage');save(job/'inputs.json',dict(build=json.loads((BUILD/'build-done.json').read_text()),oracle_sha256=digest(ORACLE),current_kernel_sha256=digest(CURRENT/'bzImage')))
  # Freeze the runner and its imported repository modules without raw data.
  source=job/'source';source.mkdir();runpath=source/'kernel/gpu';runpath.mkdir(parents=True)
  shutil.copyfile(__file__,runpath/'run.py')
  for name in ['serve/eval/guest.py','serve/hw/m3/cold.py','serve/hw/m3/boot_run.py','serve/hw/remap.py','serve/hw/disk.py']:
   dest=source/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/name,dest)
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen([sys.executable,str(runpath/'run.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lock.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);p.add_argument('--side',choices=['role','current']);p.add_argument('--cold',action='store_true');a=p.parse_args()
 if a.action=='submit':submit(a.job)
 elif a.action=='run':run(a.job)
 else:guest(a.job,a.side,a.cold)
