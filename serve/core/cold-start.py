#!/usr/bin/env python3
"""Caller holds gpu.lock. VM start to an exact first token, plus process restart."""
import argparse,hashlib,json,os,shutil,socket,struct,subprocess,shlex,threading,time,urllib.error,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--system',choices=['sglang','linux-core'],default='sglang');p.add_argument('--profile',choices=['eager','graph-b1'],default='eager');a=p.parse_args()
repo=Path(__file__).resolve().parents[2];base=Path('/workspaces/build/core-cold');base.mkdir(exist_ok=True)
run=Path('/workspaces/logs/core-cold')/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+a.system+'-'+a.profile);run.mkdir(parents=True)
# Warm host model files before VM start. Guest prefetch is separately timed and
# included in VM-to-token; the service-process interval begins afterwards.
files=list(Path('/workspaces/models/qwen3-0.6b/hf').glob('*.safetensors')) if a.system=='sglang' else [Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')]
assert files,'no checkpoint files found'
host_files=[]
for f in files:
 digest=hashlib.sha256()
 with f.open('rb')as stream:
  while True:
   block=stream.read(16<<20)
   if not block:break
   digest.update(block)
 host_files.append(dict(file=str(f),sha256=digest.hexdigest()))
bootroot=run/'init-root';shutil.copytree('/workspaces/build/core-linux-control/root',bootroot,symlinks=True)
init=(bootroot/'init').read_text().replace('cache=loose,ro workspace', 'cache=loose workspace');start=init.index('chroot /sysroot /usr/bin/taskset')
init=init[:start]+f'''export LD_LIBRARY_PATH=/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib
chroot /sysroot /workspaces/venvs/perf-sglang/bin/python {repo}/serve/core/cold-service.py {run} --profile {a.profile} --system {a.system}
status=$?
echo COLD_JOB_EXIT=$status
poweroff -f
'''
launcher=base/'cold-launch'
subprocess.run(['gcc','-O2','-Wall','-Wextra','-I/workspaces/build/perf/cuda/nvidia/cu13/include',str(repo/'serve/core/cold-launch.c'),'-ldl','-o',str(launcher)],check=True)
original=f'/workspaces/venvs/perf-sglang/bin/python {repo}/serve/core/cold-service.py {run} --profile {a.profile} --system {a.system}'
command=[str(launcher),str(run)]
if a.system=='sglang':
 assert len(files)==1,'C launch parent requires this single-shard checkpoint'
 cache=base/'cache'
 for name in ['home','hf','triton','inductor']:(cache/name).mkdir(parents=True,exist_ok=True)
 environment=dict(PATH='/workspaces/venvs/perf-sglang/bin:/workspaces/build/perf/cuda/nvidia/cu13/bin:/usr/bin:/bin',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',MAX_JOBS='4',HOME=str(cache/'home'),HF_HOME=str(cache/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'))
 command=['/usr/bin/env','-u','PYTHONPATH','-u','ENGINE_MM','-u','LD_PRELOAD',*[key+'='+value for key,value in environment.items()],*command,str(files[0]),'/workspaces/venvs/perf-sglang/bin/python','-m','sglang.launch_server','--model-path','/workspaces/models/qwen3-0.6b/hf','--host','0.0.0.0','--port','7373','--dtype','bfloat16','--context-length','2048','--mem-fraction-static','0.35','--max-running-requests','8','--max-total-tokens','16384','--chunked-prefill-size','2048','--attention-backend','triton','--skip-tokenizer-init','--skip-server-warmup']
 command+=['--disable-cuda-graph'] if a.profile=='eager' else ['--cuda-graph-bs-decode','1','--disable-prefill-cuda-graph']
init=init.replace(original,shlex.join(command))
init=init.replace('/bin/busybox ip link set eth0 up','/bin/busybox ip link set lo up\n/bin/busybox ip link set eth0 up')
assert 'ip link set lo up' in init
(bootroot/'init').write_text(init)
subprocess.run(['bash','-c','cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(bootroot),str(run/'init.cpio.gz')],check=True)
ns={};os.environ.update(L1_GATE='tcp',L1_KERNEL_BUILD='/workspaces/build/core-kernel',L1_UEFI='1',L1_GUEST_MIB='24576')
runner=repo/'serve/gpu-l1/throughput/run-native.py';exec(compile(runner.read_text().split('archive=Path(')[0],str(runner),'exec'),ns)
args=ns['args'];filtered=[];i=0
while i<len(args):
 if args[i]=='-device' and args[i+1].startswith('loader,'):i+=2;continue
 filtered.append(args[i]);i+=1
args=filtered;args[args.index('-kernel')+1]='/boot/vmlinuz-6.12.113+deb13-amd64'
args[args.index('-append')+1]='console=ttyS0 panic=-1 efi=noruntime'
args+=['-initrd',str(run/'init.cpio.gz'),'-virtfs','local,path=/workspaces/build/perf/root,mount_tag=reference,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none']
port=ns['port'];events=[];firsts=[];record={'host_files':host_files,'system':a.system,'profile':a.profile,'measurement_parent':'C, mlocked page-cached checkpoint; no Python collector','command':args,'boundary':'Popen start to host-observed first correct token; host weights cached; guest prefetch included. Warm process restart starts at host acknowledgement, includes termination/recreation; retained page/compiler cache, fresh CUDA context.'}
case=next(c for c in json.loads((repo/'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases']if len(c['input_ids'])==128 and len(c['output_ids'])==128)
body=json.dumps(dict(input_ids=case['input_ids'],sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True),stream=True,return_logprob=True,logprob_start_len=-1)).encode()
vm_start=time.monotonic();vm=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,text=True,bufsize=1)
def monitor():
 with (run/'boot.log').open('w')as f:
  for line in vm.stdout:
   stamp=time.monotonic();f.write(line);f.flush()
   if line.startswith('COLD_'):
    events.append(dict(time=stamp,line=line.strip()))
thread=threading.Thread(target=monitor,daemon=True);thread.start()
try:
 for stage in range(2):
  deadline=time.monotonic()+180
  while not any(e['line'].startswith('COLD_SPAWN')and json.loads(e['line'].split(' ',1)[1])['stage']==stage for e in events):
   if vm.poll()is not None:raise RuntimeError('guest exited before process spawn')
   if time.monotonic()>deadline:raise RuntimeError('guest start did not reach SGLang spawn')
   time.sleep(.01)
  spawned=next(e['time']for e in events if e['line'].startswith('COLD_SPAWN')and json.loads(e['line'].split(' ',1)[1])['stage']==stage)
  while True:
   if vm.poll()is not None:raise RuntimeError('guest exited before health')
   try:
    if a.system=='linux-core':
     with socket.create_connection(('127.0.0.1',port),timeout=1)as probe:
      probe.sendall(struct.pack('<IIII',0x31534f4d,3,8888,0))
      reply=b''
      while len(reply)<96:
       chunk=probe.recv(96-len(reply))
       if not chunk:raise ConnectionError('service not ready')
       reply+=chunk
      if struct.unpack('<IIII',reply[:16])[:3]!=(0x31534f4d,18,8888):raise ConnectionError('invalid health frame')
      break
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1)as response:
     if response.status==200:break
   except (OSError,urllib.error.URLError):pass
   if time.monotonic()>deadline:raise RuntimeError('SGLang health not ready; inspect server log')
   time.sleep(.02)
  ready=time.monotonic();sent=ready;first=None;token=None
  if a.system=='linux-core':
   def exact(s,n):
    out=b''
    while len(out)<n:
     b=s.recv(n-len(out))
     if not b:raise RuntimeError('C control EOF')
     out+=b
    return out
   with socket.create_connection(('127.0.0.1',port),timeout=30)as sock:
    sock.sendall(struct.pack('<IIIII',0x31534f4d,1,1,128,1)+struct.pack('<128I',*case['input_ids']))
    while True:
     magic,op,rid,value=struct.unpack('<IIII',exact(sock,16));stamp=time.monotonic()
     assert magic==0x31534f4d and rid==1
     if op==16:first=stamp;token=value
     elif op==17:assert value==0;break
     else:raise RuntimeError(('C control error',op,value))
  else:
   request=urllib.request.Request(f'http://127.0.0.1:{port}/generate',data=body,headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(request,timeout=30)as response:
    for line in response:
     stamp=time.monotonic()
     if not line.startswith(b'data: '):continue
     raw=line[6:].strip()
     if raw==b'[DONE]':break
     data=json.loads(raw);ids=data.get('output_ids')
     if not ids:ids=[v[1]for v in data.get('meta_info',{}).get('output_token_logprobs',[])]
     if ids and first is None:first=stamp;token=int(ids[0])
  assert token==case['output_ids'][0],('first-token mismatch',token,case['output_ids'][0])
  firsts.append(dict(stage=stage,spawn_observed=spawned,health=ready,request_sent=sent,first_correct=first,token=token,process_to_token=first-spawned,request_ttft=first-sent))
  if stage==1:record['warm_restart_to_token']=first-firsts[0]['ack']
  firsts[-1]['ack']=time.monotonic();(run/f'done-{stage}').touch()
 record['vm_to_first_correct_token']=firsts[0]['first_correct']-vm_start
 vm.wait(timeout=30);thread.join(timeout=5)
 assert vm.returncode==0 and any('COLD_SERVICE_PASS'in e['line']for e in events)
 record['pass']=True
except BaseException as exc:record.update(error=repr(exc),pass_=False)
finally:
 if vm.poll()is None:
  try:ns['quit_guest'](ns['qmp'])
  except Exception:vm.kill()
 vm.wait(timeout=20);thread.join(timeout=5);time.sleep(3)
record.update(events=events,stages=firsts,vm_start=vm_start,qemu_exit=vm.returncode,after=ns['devices']())
(run/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'out':str(run),**record},indent=2));raise SystemExit(0 if record.get('pass')else 1)
