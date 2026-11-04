#!/usr/bin/env python3
"""Retain the production graphs, then audit the same Rust/Linux B64 control.

No GPU-memory snapshot is produced. Host/network changes are temporary. Caller
must own gpu.lock for run; submit queues exactly one lane job and emits a marker.
"""
import argparse,asyncio,fcntl,importlib.util,json,os,shlex,shutil,socket,subprocess,sys,time
from pathlib import Path
from disk import initrd,qemu
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];GEN=REPO/'serve/gpu-l1/generic';PROD=GEN.parent/'production'
PYTHON='/workspaces/venvs/perf-sglang/bin/python';GPU=Path('/sys/bus/pci/devices/0000:02:00.0');STOP=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def control(job,commands,phase='idle'):
 ident=time.time_ns();ack=job/'control-ack.json';ack.unlink(missing_ok=True)
 temporary=job/'control.next';temporary.write_text(json.dumps(dict(id=ident,commands=commands,phase=phase)));temporary.replace(job/'control.json')
 deadline=time.monotonic()+20
 while not ack.exists():
  if time.monotonic()>deadline:raise TimeoutError('Guest clock control')
  time.sleep(.05)
 result=json.loads(ack.read_text());assert result['id']==ident;return result

def vcpus(pid):
 return sorted(int(p.name)for p in Path(f'/proc/{pid}/task').iterdir()if(p/'comm').read_text().startswith('CPU '))

def qmp_cpus(job):
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(5);s.connect(str(job/'qmp.sock'));f=s.makefile('rwb',buffering=0)
  json.loads(f.readline())
  for command in ['qmp_capabilities','query-cpus-fast']:
   f.write((json.dumps({'execute':command})+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply or 'error'in reply:break
   assert 'return'in reply,reply
  return sorted(row['thread-id']for row in reply['return'])

def run(job):
 result={'pass':False,'start':time.time(),'phases':[]};vm=None;created=False;tap='hwload0';capture_started=False
 try:
  assert not STOP.exists()and(GPU/'vendor').read_text().strip()=='0x10de'
  cmd=qemu(job,24576);cmd[cmd.index('-cpu')+1]='host,host-phys-bits=on';cmd+=['-global','q35-pcihost.pci-hole64-size=128G','-qmp',f'unix:{job}/qmp.sock,server=on,wait=off']
  for pci in ['02:00.0','02:00.1','00:0d.0','00:0d.2']:cmd+=['-device','vfio-pci,host=0000:'+pci]
  shutil.copyfile('/workspaces/serve/toolchain/usr/share/OVMF/OVMF_VARS_4M.fd',job/'vars.fd')
  cmd+=['-drive','if=pflash,format=raw,unit=0,file=/workspaces/serve/toolchain/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={job}/vars.fd']
  with socket.socket()as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
  cmd+=['-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:7373','-device','virtio-net-pci,netdev=n']
  try:
   subprocess.run(['ip','tuntap','add','dev',tap,'mode','tap'],check=True);created=True
   subprocess.run(['ip','addr','add','192.0.2.5/30','dev',tap],check=True);subprocess.run(['ip','link','set',tap,'up'],check=True)
   cmd+=['-netdev',f'tap,id=t,ifname={tap},script=no,downscript=no,vhost=on','-device','virtio-net-pci,netdev=t']
  except Exception as e:result['tap_error']=repr(e)
  (job/'qemu.json').write_text(json.dumps(cmd))
  with(job/'boot.log').open('wb')as log:
   vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);capture_started=True
   import threading
   host_stop=threading.Event();cpu_ids=[]
   def host_sample():
    with(job/'host.jsonl').open('w')as f:
     while not host_stop.wait(.1):
      try:
       rows=[]
       for tid in cpu_ids:
        stat=Path(f'/proc/{vm.pid}/task/{tid}/stat').read_text().rsplit(')',1)[1].split()
        rows.append(dict(tid=tid,cpu=int(stat[36]),affinity=sorted(os.sched_getaffinity(tid))))
       f.write(json.dumps(dict(wall_ns=time.time_ns(),link=(GPU/'current_link_speed').read_text().strip(),vcpus=rows))+'\n');f.flush()
      except FileNotFoundError:break
   threading.Thread(target=host_sample,daemon=True).start()
   deadline=time.monotonic()+300
   while not(job/'linux-ready.json').exists():
    assert vm.poll()is None,'Guest exited before control ready'
    if(job/'linux-stopped.json').exists():raise RuntimeError((job/'linux-stopped.json').read_text())
    if time.monotonic()>deadline:raise TimeoutError('300 s build-time guest limit')
    time.sleep(.2)
   image=job/'control-image';(image/'capture').mkdir(parents=True)
   # These empty maps deliberately select the standard pinned CUDA path. This
   # metadata-only adapter cannot restore native state or claim BAR throughput.
   (image/'capture/image.json').write_text(json.dumps(dict(cpu_mappings={},checkpoints=[dict(gpu_mappings=[])])))
   (image/'capture/streams.json').write_text(json.dumps(dict(resources=[])))
   (image/'linux/init').mkdir(parents=True);(image/'linux/init/modelos_serve').symlink_to('/workspaces/serve/current-image/linux/init/modelos_serve',target_is_directory=True)
   prepare=module('hw_linux_prepare',GEN/'linux-prepare.py');library=prepare.prepare(image,job,job/'control-library')
   (job/'linux-start.json').write_text(json.dumps(dict(library=str(library))))
   while 'SERVE_READY port=7373'not in(job/'server.log').read_text():
    assert vm.poll()is None
    if(job/'linux-stopped.json').exists():raise RuntimeError((job/'linux-stopped.json').read_text())
    if time.monotonic()>deadline:raise TimeoutError('Rust control readiness')
    time.sleep(.1)
   sys.path.insert(0,str(PROD));from boundary import measure
   from aiohttp import web
   from transformers import AutoTokenizer
   tokenizer=AutoTokenizer.from_pretrained('/workspaces/models/qwen3-0.6b/hf',local_files_only=True)
   gateway=module('hw_gateway',PROD/'gateway.py')
   references=[r for r in json.loads((job/'reference.json').read_text())if r['phase']!='warmup']
   group=[dict(case=i,input_ids=x,text=t,output_ids=y)for i,(x,t,y)in enumerate(zip(references[0]['input_ids'],references[0]['text'],references[0]['output_ids']))]
   cpus=qmp_cpus(job);assert len(cpus)==4,cpus;cpu_ids.extend(cpus);original={tid:os.sched_getaffinity(tid)for tid in cpus}
   async def bench():
    phases=json.loads((job/'phases.json').read_text())if(job/'phases.json').exists()else['baseline','pcores','power600','locked','persistence','tap','baseline-after']
    for phase in phases:
     if phase=='tap'and not created:continue
     for tid,mask in original.items():os.sched_setaffinity(tid,mask)
     commands=[['-rgc'],['-rmc'],['-pl','575'],['-pm','0']]
     if phase=='pcores':
      for tid,cpu in zip(cpus,range(4)):os.sched_setaffinity(tid,{cpu})
     if phase=='power600':commands+=[['-pl','600']]
     if phase=='locked':commands+=[['-lgc','3090,3090'],['-lmc','14001,14001']]
     if phase=='persistence':commands+=[['-pm','1']]
     controls=await asyncio.to_thread(control,job,commands)
     (job/'phase-name').write_text(phase);time.sleep(.2)
     host,endpoint=('192.0.2.6',7373)if phase=='tap'else('127.0.0.1',port)
     app=gateway.application(host,endpoint,64,tokenizer=tokenizer,atomic_batch=True)
     runner=web.AppRunner(app);await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
     url='http://127.0.0.1:'+str(site._server.sockets[0].getsockname()[1])
     phase_result=dict(phase=phase,controls=controls,samples=[])
     try:
      await asyncio.to_thread(measure,url,group,128,128,job/'warm.jsonl','hw-warm')
      await asyncio.to_thread(control,job,[],phase)
      for repeat in range(3):
       begin=time.time_ns();row,_=await asyncio.to_thread(measure,url,group,128,128,job/'requests.jsonl','hw-'+phase)
       phase_result['samples'].append(dict(begin_ns=begin,end_ns=time.time_ns(),rate=row['full_tokens_per_second'],boundary=row['boundary'],checked_tokens=8192))
     finally:
      await asyncio.to_thread(control,job,[],'idle')
      await runner.cleanup()
     result['phases'].append(phase_result);(job/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
   asyncio.run(bench())
   # Retire the Linux server normally, allowing the guest to reset all clocks.
   with socket.create_connection(('127.0.0.1',port),timeout=10)as s:
    import struct
    s.sendall(struct.pack('<4I',0x31534f4d,4,99999,0));s.recv(16)
   vm.wait(timeout=30);host_stop.set();assert vm.returncode==0
   result['pass']=True
 except BaseException as e:result['error']=repr(e)
 finally:
  if vm and vm.poll()is None:
   # Ask the retained worker to exit so its guest supervisor restores settings.
   (job/'linux-stopped.json').write_text(json.dumps(dict(status=1,error='hw host exit')))
   try:vm.wait(timeout=20)
   except subprocess.TimeoutExpired:vm.terminate();vm.wait(timeout=20)
  if created:subprocess.run(['ip','link','del',tap],check=False)
  result['vendor']=(GPU/'vendor').read_text().strip()
  if result['vendor']=='0xffff':result['pass']=False;STOP.write_text('GPU vendor 0xffff after hw B64 audit\n')
  result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')
 return 0 if result['pass']else 1

def submit(job,phases=None):
 job=job.resolve();assert job.is_relative_to('/workspaces/hw');job.mkdir(parents=True,exist_ok=False)
 with Path('/workspaces/hw/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if phases:(job/'phases.json').write_text(json.dumps(phases))
  subprocess.run(['cc','-shared','-fPIC','-O2','-pthread',str(HERE/'observer.c'),*['-I/workspaces/src/nvidia-stock/'+p for p in ['src/common/sdk/nvidia/inc','kernel-open/common/inc','kernel-open/nvidia-uvm','src/nvidia/arch/nvalloc/unix/include']],'-o',str(job/'observer.so')],check=True)
  corpus=json.loads(Path('/workspaces/serve/text-sharegpt.json').read_text());cases=[c for c in corpus if(c['batch'],c['input_length'],c['outputs'])==(64,128,128)];assert len(cases)==2
  template=json.loads(Path('/workspaces/serve/launch-resident-r1/config/requests.json').read_text())
  fixture=dict(warmup=cases[0],capture=cases,family_cases=[],linux_service=True,reference_policy='current-worker',family_max_total_tokens=template.get('family_max_total_tokens',65536),environment=template.get('environment',{}))
  config=job/'config';config.mkdir();(config/'requests.json').write_text(json.dumps(fixture))
  command=json.loads(Path('/workspaces/serve/launch-resident-r1/config/command.json').read_text());i=command.index('--cuda-graph-bs-decode')+1;j=i
  while j<len(command)and not command[j].startswith('--'):j+=1
  command[i:j]=['1','64'];(config/'command.json').write_text(json.dumps(command))
  source=(GEN/'capture.py').read_text().replace("'/workspaces/kernels/image-build/recorder.so'",repr(str(job/'observer.so')))
  (job/'capture.py').write_text(source)
  hook=(GEN/'family-hook.py').read_text()
  hook=hook.replace("names.update(tensors(runner,'runner',3))","names.update(tensors(runner,'runner',3))\n    (root/'tensor-roles.json').write_text(json.dumps(dict(weights={k:dict(va=v.data_ptr(),bytes=v.numel()*v.element_size())for k,v in runner.model.named_parameters()},kv=tensors(getattr(runner,'token_to_kv_pool',None),'kv',5))))")
  (job/'family-hook.py').write_text(hook);shutil.copyfile(HERE/'load-guest.py',job/'load-guest.py')
  env=dict(HW_RUN=str(job),MODELOS_FAMILY_CONFIG=str(config),HOME=str(job/'home'),TMPDIR=str(job/'tmp'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MAX_JOBS='4',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin',LD_LIBRARY_PATH='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib')
  for name in ['home','tmp']:(job/name).mkdir()
  script='set -eu\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())+f'/usr/sbin/ip addr add 192.0.2.6/30 dev eth1 || true\n/usr/sbin/ip link set eth1 up || true\nexec {PYTHON} {job}/load-guest.py\n'
  initrd(job,script,['failover','net_failover','virtio_net'],driver=True,network='10.0.2.15/24')
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',PYTHON,str(HERE/'load.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),),env=dict(os.environ,TOKENIZERS_PARALLELISM='false',TMPDIR=str(job/'tmp')))
  (job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run']);p.add_argument('job',type=Path);p.add_argument('--phases',nargs='+',choices=['baseline','pcores','power600','locked','persistence','tap','baseline-after']);a=p.parse_args()
 if a.action=='run':raise SystemExit(run(a.job))
 submit(a.job,a.phases)
