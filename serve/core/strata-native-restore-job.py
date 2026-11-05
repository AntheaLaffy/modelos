#!/usr/bin/env python3
"""Build and run one reference-backed native restore; always emit an end marker."""
import argparse,fcntl,importlib.util,json,os,resource,shutil,signal,subprocess,time,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--build-root',type=Path,default=Path('/workspaces/build/core-strata/native-restore'));p.add_argument('--end-marker',type=Path,required=True);p.add_argument('--channels',action='store_true');p.add_argument('--cpu-banks',action='store_true');p.add_argument('--dispatch-cpu',action='store_true');p.add_argument('--dispatch-plan',action='store_true');p.add_argument('--graph-window',action='store_true');p.add_argument('--prepared',action='store_true',help='use the matching build just completed by this lane');p.add_argument('--health-first',action='store_true');p.add_argument('--ple-disk',action='store_true');p.add_argument('--decode-loop',action='store_true');p.add_argument('--full-prompt',action='store_true');p.add_argument('--tcp',action='store_true');p.add_argument('--chunked-prefill',action='store_true');p.add_argument('--high-res-timers',action='store_true');p.add_argument('--eval-launcher',type=Path);p.add_argument('--after-build-marker',type=Path);p.add_argument('--shape',choices=('128/128/1','128/128/4','2048/16/4'))
a=p.parse_args();assert not a.shape or a.tcp;a.full_prompt=a.full_prompt or a.tcp or a.chunked_prefill;a.decode_loop=a.decode_loop or a.full_prompt;a.ple_disk=a.ple_disk or a.decode_loop;a.graph_window=a.graph_window or a.ple_disk;a.channels=a.channels or a.graph_window;a.dispatch_cpu=a.dispatch_cpu or a.dispatch_plan or a.graph_window;state=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent
assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
active=None;stage='build';ok=False;run=None;error=None;faults=[];health_after=None
def interrupted(signum,frame):
 if active is not None and active.poll() is None:active.terminate()
 raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
try:
 sys.path.insert(0,str(code.parent/'kernels'))
 spec=importlib.util.spec_from_file_location('strata_guest',code/'strata-guest.py');guest=importlib.util.module_from_spec(spec);spec.loader.exec_module(guest)
 spec=importlib.util.spec_from_file_location('native_guest',code.parent/'kernels/native-guest.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
 spec=importlib.util.spec_from_file_location('stock_health',code/'strata-health.py');health=importlib.util.module_from_spec(spec);spec.loader.exec_module(health)
 if a.after_build_marker:
  assert a.prepared and a.after_build_marker.resolve().is_relative_to(state/'jobs')
  stage='prerequisite-build';deadline=time.monotonic()+1200
  while not a.after_build_marker.exists():
   if time.monotonic()>deadline:raise TimeoutError('native prerequisite build marker did not arrive')
   time.sleep(1)
  assert json.loads(a.after_build_marker.read_text())['returncode']==0,'native prerequisite build failed'
 if not a.prepared:
  active=subprocess.Popen(['python3',str(code/'strata-native-build.py'),'--run',str(a.run),'--build-root',str(a.build_root)]+(['--channels'] if a.channels else [])+(['--cpu-banks'] if a.cpu_banks else [])+(['--dispatch-cpu'] if a.dispatch_cpu else [])+(['--dispatch-plan'] if a.dispatch_plan else [])+(['--graph-window'] if a.graph_window else [])+(['--ple-disk'] if a.ple_disk else [])+(['--decode-loop'] if a.decode_loop else [])+(['--full-prompt'] if a.full_prompt else [])+(['--tcp'] if a.tcp else [])+(['--high-res-timers'] if a.high_res_timers else [])+(['--chunked-prefill'] if a.chunked_prefill else []))
  result=active.wait();active=None
  if result:raise RuntimeError(f'native restore build failed: {result}')
 root=a.build_root.resolve();assert root.is_relative_to(state);manifest=json.loads((root/'restore.json').read_text())
 assert manifest['raw']==json.loads((a.run/'capture/native-plan.json').read_text())['raw']
 assert all(manifest.get(key,False)==getattr(a,key) for key in ('channels','dispatch_cpu','dispatch_plan','graph_window','ple_disk','decode_loop','full_prompt','tcp','high_res_timers','chunked_prefill'))
 shared=None
 if a.eval_launcher:
  assert a.tcp and a.eval_launcher.is_file()
  spec=importlib.util.spec_from_file_location('eval_guest',a.eval_launcher);shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
 stage='native-restore'
 with open('/workspaces/gpu.lock','a') as lock:
  print('STRATA_NATIVE_WAIT gpu.lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  before=guest.vendor()
  if before=='0xffff' and not guest.STOP.exists():guest.STOP.write_text('Strata native restore: PCI vendor 0xffff before start; no guest started\n')
  assert before=='0x10de' and not guest.STOP.exists(),'GPU stop condition'
  assert all((Path('/sys/bus/pci/devices')/d/'driver').resolve().name=='vfio-pci' for d in guest.DEVICES)
  if a.health_first:
   stage='stock-health-before'
   if not health.run(guest,state):raise RuntimeError('stock CUDA health guest failed; see health-runs')
   fcntl.flock(lock,fcntl.LOCK_UN)
   print('STRATA_NATIVE_WAIT gpu.lock after healthy stock guest',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
   before=guest.vendor()
   if before=='0xffff':guest.STOP.write_text('Strata: PCI vendor 0xffff after health guest lock release\n')
   assert before=='0x10de' and not guest.STOP.exists(),'GPU stop after reacquiring lock'
   stage='native-restore'
  resource.setrlimit(resource.RLIMIT_CORE,(0,0))
  run=state/'native-runs'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());run.mkdir(parents=True)
  firmware=Path('/workspaces/build/perf/root/usr/share/OVMF');shutil.copyfile(firmware/'OVMF_VARS_4M.fd',run/'vars.fd')
  raw=Path(manifest['raw']);indices=Path(manifest['indices']);qmp=run/'qmp.sock'
  reserve=lambda path:((path.stat().st_size+4095)//4096)*4
  command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
   '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','32768','-nodefaults','-display','none',
   '-serial','stdio','-no-reboot','-monitor','none','-net','none','-qmp',f'unix:{qmp},server=on,wait=off',
   '-kernel',str(root/'native/arch/x86/boot/bzImage'),'-append',
   f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon panic=-1 efi=noruntime memmap={reserve(raw)}K$0x100000000 memmap={reserve(indices)}K$0x300000000',
   '-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on',
   '-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd',
   '-device',f'loader,file={raw},addr=4294967296,force-raw=on',
   '-device',f'loader,file={indices},addr=12884901888,force-raw=on',
   '-drive','if=none,id=model,format=raw,cache=none,aio=threads,readonly=on,file=/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw',
   '-device','virtio-blk-pci,drive=model']
  if a.tcp:
   i=command.index('-net');command[i:i+2]=['-netdev','user,id=net0,hostfwd=tcp:127.0.0.1:17373-:7373','-device','virtio-net-pci,netdev=net0']
   i=command.index('-append')+1;command[i]+=' ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off'
  for device in guest.DEVICES:command+=['-device','vfio-pci,host='+device]
  if shared:
   # Loading this immutable capture payload precedes guest execution and can
   # delay QMP capabilities beyond the launcher's small-image socket timeout.
   # Keep its command, affinity and network policy untouched.
   original_qmp=shared.Guest.qmp
   def image_qmp(self,execute,arguments=None):
    if execute!='qmp_capabilities':return original_qmp(self,execute,arguments)
    previous=self.qmp_socket.gettimeout();self.qmp_socket.settimeout(180)
    try:return original_qmp(self,execute,arguments)
    finally:self.qmp_socket.settimeout(previous)
   shared.Guest.qmp=image_qmp
  serial=run/('eval-boot.log' if shared else 'boot.log');native_host='10.0.2.15' if shared else '127.0.0.1';native_port=7373 if shared else 17373
  (run/'guest.json').write_text(json.dumps(dict(command=command,source=str(a.run),boundary=manifest['boundary']),indent=2)+'\n')
  text=''
  try:
   with (run/('legacy-unused.log' if shared else 'boot.log')).open('w') as log:
    active=shared.launch(command,run,profile='offload',lock_held=True) if shared else subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    deadline=time.monotonic()+300
    while active.poll() is None and time.monotonic()<deadline:
     text=serial.read_text(errors='replace')
     if 'MODELOS_READY' in text or 'Kernel panic' in text:break
     time.sleep(.2)
    if a.tcp and 'STRATA_TCP_READY ' in text and 'Kernel panic' not in text:
     import contextlib
     affinity=active.client_affinity() if shared else contextlib.nullcontext()
     with affinity,(run/'http.log').open('w') as clientlog:
      test=subprocess.run(['/workspaces/venvs/perf-sglang/bin/python',str(code/'strata-http-native.py'),'--native-host',native_host,'--native-port',str(native_port),'--out',str(run),'--run',str(a.run)]+(['--shape',a.shape] if a.shape else [])+(['--chunked-prefill'] if a.chunked_prefill else []),stdout=clientlog,stderr=subprocess.STDOUT,timeout=2400 if a.shape=='2048/16/4' else 600)
     import socket,struct
     with socket.create_connection((native_host,native_port),timeout=10) as drain:
      drain.sendall(struct.pack('<4I',0x31534f4d,4,1,0));assert drain.recv(16)==struct.pack('<4I',0x31534f4d,17,1,0)
     expected_requests=2+(int(a.shape.split('/')[2]) if a.shape else 0)
     expected_drain=f'STRATA_TCP_DRAIN admitted={expected_requests} released={expected_requests} live=0'
     deadline=time.monotonic()+5
     while expected_drain not in serial.read_text(errors='replace') and time.monotonic()<deadline:time.sleep(.1)
    if active.poll() is None:
     try:
      if shared:active.close()
      else:native.quit_guest(qmp)
     except (OSError,TimeoutError):guest.end_guest(active)
    result=active.wait(timeout=15);active=None
   text=serial.read_text(errors='replace')
   faults=[line for line in text.splitlines() if 'Xid (' in line or 'Graphics Exception:' in line or 'STRATA_WINDOW_UNDRAINED' in line]
   (run/'faults.json').write_text(json.dumps(dict(serial=str(serial),faults=faults),indent=2)+'\n')
   if 'Kernel panic' in text:error=next(line for line in reversed(text.splitlines()) if 'Kernel panic' in line)
   ok=result==0 and 'STRATA_REFERENCE_RESTORE result=0 ' in text and 'IMAGE_STATE_RESTORED' in text and 'MODELOS_READY' in text and (not a.channels or 'IMAGE_CHANNELS_RESTORED' in text) and (not a.cpu_banks or a.dispatch_cpu or 'STRATA_NATIVE_CPU result=0 checked_jobs=14 ' in text) and (not a.dispatch_cpu or a.graph_window or 'STRATA_NATIVE_DISPATCH result=0 ' in text) and (not a.dispatch_plan or 'gpu_plan=1 no_gpu_submission=1' in text) and (not a.graph_window or ('STRATA_NATIVE_WINDOW result=0 layers=48 verify_ids=0/0 graph_drained=1 ' if a.full_prompt else 'STRATA_NATIVE_WINDOW result=0 layers=48 verify_ids=1/1 graph_drained=1 ' if a.decode_loop else 'STRATA_NATIVE_WINDOW result=0 layers=48 verify_ids=8/8 graph_drained=1 ') in text) and (not a.ple_disk or ('STRATA_NATIVE_PLE result=0 ' in text and 'fixed_PLE=0 ple_disk=1' in text)) and (not a.decode_loop or ('STRATA_NATIVE_DECODE result=0 ' in text and 'output_ids=16/16 ' in text)) and (not a.full_prompt or ('STRATA_INITIAL_RESTORE result=0 ' in text and 'imported_prefix=0 prompt_suffix=64 ' in text and 'no_full_prefill=0' in text))
   if a.tcp:
    gatefile=run/'http-gate.json'
    ok=result==0 and gatefile.exists() and json.loads(gatefile.read_text()).get('returncode')==0 and expected_drain in text and 'STRATA_RM_FREE status=0x00000000 tcp_drain=1' in text and 'MODELOS_READY' in text
    if ok and a.chunked_prefill:ok='chunked_prefill=1 ' in text
    if ok and a.shape:
     import re
     report=json.loads(gatefile.read_text());costs={};cost=None;transport=None
     for line in text.splitlines():
      if line.startswith('STRATA_REQUEST_COST '):cost={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
      elif line.startswith('STRATA_TCP_COST '):transport={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
      elif line.startswith('STRATA_TCP_REQUEST '):
       ident=int(re.search(r' id=(\d+)',line)[1]);costs[ident]=dict(cost or {},**(transport or {}));cost=None;transport=None
     row=report['matrix'];rows=[costs[r['id']] for r in row['records']];assert all(x['disk_bytes']>0 for x in rows)
     row['diagnostic']=True;row['final_table_eligible']=False;row['guest_vcpus']=shared.PROFILES['offload'] if shared else int(command[command.index('-smp')+1]);row['shared_launcher']=str(a.eval_launcher) if shared else None;
     binding=re.findall(r'STRATA_CPU_BIND coordinator=(\d+) actor=(\d+) expert_workers=(\d+) online_vcpus=(\d+)',text)
     row['cpu_binding']=list(map(int,binding[-1])) if binding else None
     row['chunked_prefill']=manifest.get('chunked_prefill',False);row['high_res_timers']=manifest.get('high_res_timers',False);row['native_costs']=rows;row['mean_disk_read_bytes_per_request']=sum(x['disk_bytes'] for x in rows)/len(rows)
     row['disk_gather_read_MB_s']=sum(x['disk_bytes'] for x in rows)*1e3/sum(x['ple_wall_ns'] for x in rows)
     row['disk_rate_boundary']='guest virtio bytes / production hash, row I/O and IQ4_NL gather wall time; not physical NVMe bandwidth'
     row['GPU_active_time']='unmeasured; graph_wall_ns includes GPU waits for host experts and PLE; overlaps CPU timers'
     gatefile.write_text(json.dumps(report,indent=2)+'\n')

  finally:
   if active is not None:guest.end_guest(active);active=None
   after=guest.vendor();(run/'vendor-after.txt').write_text(after+'\n')
   if after=='0xffff':guest.STOP.write_text(f'Strata native restore: PCI vendor 0xffff after {run}; RM allocation/VA, channels, production CPU coordinator (dispatch={a.dispatch_cpu}); copied verify GPU graph={a.graph_window}; stop GPU work\n')
   if after=='0x10de' and ('Xid (' in text or 'STRATA_WINDOW_UNDRAINED' in text):
    fcntl.flock(lock,fcntl.LOCK_UN)
    print('STRATA_STOCK_HEALTH_WAIT gpu.lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
    stage='stock-health-after';health_after=health.run(guest,state)
    if not health_after:error=(error or '')+'; post-fault stock CUDA health failed'
   ok=ok and after=='0x10de'
except BaseException as exc:
 error=repr(exc);raise
finally:
 if active is not None:guest.end_guest(active)
 out=dict(returncode=0 if ok else 1,stage=stage,run=str(run) if run else None,error=error,faults=faults,health_after=health_after)
 tmp=a.end_marker.with_suffix('.new');tmp.write_text(json.dumps(out)+'\n');tmp.replace(a.end_marker)
raise SystemExit(0 if ok else 1)
