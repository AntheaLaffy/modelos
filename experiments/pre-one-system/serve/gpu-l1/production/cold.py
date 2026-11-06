#!/usr/bin/env python3
"""Paired cold guest and warm-restart first-token HTTP measurements.

Large artifacts stay on the PVC or the explicitly authorized local disk tier.
The Linux control retains production CUDA graphs and binds their current VAs to
an already compiled Rust/C frontend. CPU service compilation is untimed; the
production CUDA factory remains part of Linux startup. Kernel compiler caches
are reused, and any remaining JIT belongs to the measured factory interval.

Cold means fresh guest/driver/context with only this lane's local artifact
pages advised DONTNEED. Warm guest uses hot files but a fresh guest/driver;
warm process additionally retains the guest driver and kills/recreates the
service and CUDA context. Native has no service process restart. Firmware,
kernel and executable caches are not flushed, so this is not a power-cycle
or a whole-host-cold comparison. Popen-to-token includes VFIO reset and QEMU
image staging. Linux factory-versus-native restore is an artifact comparison,
not by itself evidence of an OS throughput or scheduling advantage.
"""
import argparse,fcntl,importlib.util,json,lzma,os,re,shlex,shutil,socket,subprocess,sys,threading,time
from pathlib import Path
import requests
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];PYTHON='/workspaces/venvs/perf-sglang/bin/python'
sys.path.insert(0,str(REPO/'serve/kernels'))
from guest import DEVICES,STOP,devices,mark_guest,stop_gpu
from image_platform import OVMF_CODE,OVMF_VARS,REFERENCE_KERNEL,snapshot_ram_arguments
from qemu_net import qemu_environment

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def save(path,data):
 temporary=path.with_suffix('.next');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def free_port():
 with socket.socket()as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

def qmp(path,command):
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(path));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  for name in ['qmp_capabilities',command]:
   f.write((json.dumps(dict(execute=name))+'\n').encode())
   while True:
    answer=json.loads(f.readline())
    if 'return'in answer or'error'in answer:break
   assert 'return'in answer,answer

def first_token(port,case):
 begin=time.monotonic();first=None;ids=[];last=''
 with requests.post(f'http://127.0.0.1:{port}/generate',json=dict(text=case['text'],sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True,stream_interval=1),stream=True),stream=True,timeout=30)as response:
  response.raise_for_status()
  for line in response.iter_lines(chunk_size=1):
   if not line.startswith(b'data: ')or line[6:].strip()==b'[DONE]':continue
   data=json.loads(line[6:]);assert 'error'not in data,data
   tokens=data.get('output_ids',[])
   if tokens:
    if first is None:first=time.monotonic()
    ids=tokens
   last=data.get('text',last)
 assert ids==[case['output_ids'][0]],('first token gate',ids,case['output_ids'][:1])
 assert case['output_text'].startswith(last),('first-token detokenization',last)
 return dict(sent=begin,first=first,done=time.monotonic(),ttft_s=first-begin,token_gate='1/1')

def phases(system,run,lines,events,total,request):
 if system=='modelos':
  def stamp(pattern):
   return next((float(re.search(r'\[\s*([0-9.]+)\]',line)[1])for _,line in lines if re.search(pattern,line)and re.search(r'\[\s*([0-9.]+)\]',line)),None)
  nv=stamp(r'NVRM:');alloc=stamp(r'IMAGE_ALLOC allocation=0 ');restored=stamp(r'IMAGE_STATE_RESTORED')
  driver=None if nv is None or alloc is None else alloc-nv;weights=None if restored is None or alloc is None else restored-alloc
  graph=None
 else:
  begin=next((t for t,line in lines if 'COLD_DRIVER_BEGIN'in line),None);end=next((t for t,line in lines if 'PERF_DRIVER_READY'in line),None)
  driver=None if begin is None or end is None else end-begin
  text=(run/'stage-0/server.log').read_text(errors='replace')
  recorded=[json.loads(s)for s in re.findall(r'COLD_PHASE (\{[^\r\n]*\})',text)]
  def elapsed(name):return sum(r.get('elapsed_ns',0)for r in recorded if r['phase']==name and r['event']=='end')/1e9
  if driver is not None:driver+=elapsed('init_torch_distributed')
  weights=elapsed('load_model');graph=elapsed('init_cuda_graphs')
 return dict(driver_or_rm_s=driver,weight_or_image_restore_s=weights,decode_graph_factory_s=graph,first_request_s=request['ttft_s'],boot_and_service_residual_s=None if driver is None or weights is None else total-driver-weights-request['ttft_s']-(graph or 0),phase_boundary='existing NVRM/IMAGE printk intervals on native; stock module interval plus ModelRunner method timers on Linux; residual includes VM/image staging, tokenizer and other factory work')

def guest(job,config,system,repeat,warm,variant='loader'):
 assert not STOP.exists() and devices()[DEVICES[0]]['vendor']=='0x10de','GPU unavailable before cold guest'
 run=job/f'{system}-{repeat}-{"warm" if warm else "cold"}-{variant}'
 (job/'current-run').write_text(str(run)+'\n');(job/'current-system').write_text(system+'\n')
 run.mkdir();binding=json.loads(Path(config['image'],'binding.json').read_text());tier=Path(config['tier']);port=free_port();control=free_port()
 shutil.copyfile(OVMF_VARS,run/'vars.fd');monitor=run/'qmp.sock'
 kernel=Path(config['image'])/'bzImage'if system=='modelos'else REFERENCE_KERNEL
 command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{monitor},server=on,wait=off','-kernel',str(kernel),'-drive',f'if=pflash,format=raw,unit=0,file={OVMF_CODE},readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
 if system=='modelos':
  command+=['-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off memmap={binding["reserved_bytes"]//1024}K$0x100000000 memmap={(binding["text_asset_bytes"]+4095)//4096*4}K$0x{binding["text_asset_phys"]:x}','-device',f'loader,file={tier}/memory.bin,addr={binding["data_phys"]},force-raw=on','-device',f'loader,file={tier}/hf/tokenizer.json,addr={binding["text_asset_phys"]},force-raw=on','-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:8000,hostfwd=tcp:127.0.0.1:{control}-:7373','-device','virtio-net-pci,netdev=n']
 else:
  command+=['-append','console=ttyS0 panic=-1 efi=noruntime','-initrd',str(job/'init.cpio.gz'),'-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:{8001 if system=="linux"else 8000}','-device','virtio-net-pci,netdev=n','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={tier},mount_tag=disk-tier,security_model=none,readonly={"off"if config.get("checkpoint")else"on"}']
 if system=='modelos' and variant=='mapped':
  loader=next(i for i,v in enumerate(command)if v.startswith('loader,file=')and'/memory.bin,'in v)
  del command[loader-1:loader+1]
  command+=snapshot_ram_arguments(tier/'memory.bin',binding['payload_bytes'])
 if config.get('boot_accounting'):command+=['-S']
 for pci in DEVICES:command+=['-device','vfio-pci,host='+pci]
 if not warm:
  for file in ([tier/'memory.bin',tier/'hf/tokenizer.json']if system=='modelos'else list((tier/'hf').glob('*.safetensors'))):
   with file.open('rb')as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
 env=qemu_environment(run);lines=[];events=[];machine=None;started=time.monotonic();rows=[]
 try:
  mark_guest(run,config.get('checkpoint_activity')or f'cold HTTP B1 128/1 BF16; {system}; '+('warm guest restart'if warm else'cold guest, artifact pages advised away'))
  machine=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env,stdin=subprocess.DEVNULL)
  def read():
   for line in machine.stdout:
    t=time.monotonic();lines.append((t,line))
    if line.startswith('COLD_'):events.append((t,line.strip()))
  thread=threading.Thread(target=read,daemon=True);thread.start()
  boot={}
  if config.get('boot_accounting'):
   deadline=time.monotonic()+45
   while True:
    assert machine.poll()is None,'QEMU exited before paused monitor readiness'
    try:qmp(monitor,'query-status');break
    except (FileNotFoundError,ConnectionRefusedError):
     assert time.monotonic()<deadline,'Paused QMP readiness timeout';time.sleep(.005)
   boot['qemu_initialized_s']=time.monotonic()-started
   boot['resume_begin_s']=time.monotonic()-started;qmp(monitor,'cont');boot['resume_end_s']=time.monotonic()-started
  for stage in range(1 if system=='modelos'or config.get('checkpoint')else 2):
   deadline=time.monotonic()+(45 if system=='modelos'else 600)
   while True:
    assert machine.poll()is None,'Cold guest exited before public HTTP readiness'
    if system=='modelos':ready=any('SERVE_READY port=7373'in line for _,line in lines)and any('TEXT_GATEWAY_READY port=8000'in line for _,line in lines)
    else:ready=(run/f'ready-{stage}').exists()
    if ready:break
    if time.monotonic()-started>30 and devices()[DEVICES[0]]['vendor']=='0xffff':stop_gpu(run,'cold HTTP readiness');raise RuntimeError('GPU vendor 0xffff')
    assert time.monotonic()<deadline,'Cold public HTTP readiness timeout';time.sleep(.01)
   observed_ready=time.monotonic();request=first_token(port,config['case']);origin=started if stage==0 else restart
   row=dict(system=system,variant=variant,repeat=repeat,kind=('warm-process'if stage else'warm-guest'if warm else'cold-guest'),seconds=request['first']-origin,request=request,ready_to_first_s=request['first']-observed_ready,token_gate='1/1',boundary='guest Popen to first exact HTTP/SSE token; text tokenizer/detokenizer included'if stage==0 else'parent ACK through SIGKILL/new process/fresh CUDA context to first exact HTTP/SSE token; driver and file/compiler caches retained')
   if stage==0 and not config.get('checkpoint'):row['phases']=phases(system,run,lines,events,row['seconds'],request)
   if config.get('boot_accounting')and stage==0:
    entry=next(t for t,line in lines if 'Linux version 'in line)
    boot.update(kernel_entry_s=entry-started,qemu_initialization_s=boot['resume_begin_s'],firmware_and_kernel_decompression_s=entry-started-boot['resume_begin_s'],kernel_entry_to_ready_s=observed_ready-entry,ready_to_first_s=request['first']-observed_ready,boundary='QMP -S startup before cont; first Linux-version serial line; firmware includes kernel decompression and early entry printing, not an isolated firmware clock')
    row['boot_accounting']=boot
   rows.append(row);save(run/'progress.json',dict(rows=rows));print('COLD_HTTP_ROW',json.dumps(row),flush=True)
   if system!='modelos':restart=time.monotonic();(run/f'done-{stage}').touch()
  if system!='modelos':machine.wait(timeout=600 if config.get('checkpoint')else 30)
 finally:
  if machine is not None:
   if machine.poll()is None:
    try:qmp(monitor,'quit')
    except Exception:machine.kill()
   machine.wait(timeout=30)
   if 'thread'in locals():thread.join(timeout=5)
  (run/'boot.log').write_text(''.join(line for _,line in lines));after=devices()
  if after[DEVICES[0]]['vendor']=='0xffff':stop_gpu(run,'after cold HTTP guest');raise RuntimeError('GPU vendor 0xffff')
 if system=='modelos':
  text=''.join(line for _,line in lines);assert 'L1_RM_CONTEXT cpl=0 mm=none'in text,'native CPL/mm gate absent'
 # The capture worker forwards Python output asynchronously. Finalize method
 # timers after shutdown has drained its pipe, rather than at HTTP readiness.
 if config.get('checkpoint'):
  outcome=json.loads((run/'checkpoint-result.json').read_text());rows[0]['checkpoint']=outcome
  assert outcome['pass_'],outcome
 else:rows[0]['phases']=phases(system,run,lines,events,rows[0]['seconds'],rows[0]['request'])
 save(run/'progress.json',dict(rows=rows))
 return rows

def execute(job):
 config=json.loads((job/'job.json').read_text());result=dict(pass_=False,rows=[],source_commit=config['source_commit'],boundary='Qwen3-0.6B BF16, B1 128/1, text HTTP/SSE TCP; exact independent first-token gate; local disk-tier artifacts')
 try:
  assert not STOP.exists()and devices()[DEVICES[0]]['vendor']=='0x10de'
  for repeat in range(3):
   for system in (['modelos','linux']if config.get('mapped_snapshot_trial')else['modelos','linux','sglang']):
    for warm in [False,True]:
     for variant in (['loader','mapped']if system=='modelos'and config.get('mapped_snapshot_trial')else['loader']):
      result['rows']+=guest(job,config,system,repeat,warm,variant);save(job/'progress.json',result)
  result['pass_']=True
 except BaseException as error:
  import traceback
  result.update(error=repr(error),traceback=traceback.format_exc())
 finally:save(job/'done.json',result)
 return 0 if result['pass_']else 1

def prepare_init(job,source,entry='cold-guest.py'):
 root=job/'init-root';shutil.copytree('/workspaces/serve/generic-stock/init-root',root,symlinks=True,copy_function=os.link)
 for name in ['failover','net_failover','virtio_net']:(root/(name+'.ko')).write_bytes(lzma.decompress(next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob(name+'.ko.xz')).read_bytes()))
 script=(root/'init').read_text();script=script.replace('mount -t tmpfs tmpfs /sysroot/run','mount -t tmpfs tmpfs /sysroot/run\nmkdir -p /sysroot/run/modelos-tier\nmount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose disk-tier /sysroot/run/modelos-tier\nmount --bind /sysroot/run/modelos-tier/hf /sysroot/workspaces/models/qwen3-0.6b/hf')
 script=script.replace('mkdir -p /sysroot/workspaces/serve/guest-local','true # no per-run filesystem mount').replace('mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose perflocal /sysroot/workspaces/serve/guest-local || poweroff -f','true')
 script=script.replace('ip link set lo up','ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2\necho COLD_DRIVER_BEGIN')
 script=script.replace('chroot /sysroot /bin/bash /workspaces/serve/generic-stock/job.sh','chroot /sysroot '+PYTHON+' '+str(source/'serve/gpu-l1/production'/entry)+' '+str(job)+' __COLD_RUN__ __COLD_SYSTEM__')
 # Guest command is supplied through the common initrd cmdline placeholder script.
 script=script.replace('__COLD_RUN__','$(cat /sysroot'+str(job)+'/current-run)').replace('__COLD_SYSTEM__','$(cat /sysroot'+str(job)+'/current-system)')
 if entry=='checkpoint-guest.py':
  # CRIU requires the task root to be the mount namespace root. A chroot
  # leaves the task rooted at /sysroot inside the old namespace.
  script=script.replace('chroot /sysroot '+PYTHON,'cp /bin/busybox /sysroot/run/busybox\nexec /bin/busybox switch_root /sysroot '+PYTHON)
 (root/'init').unlink();(root/'init').write_text(script);(root/'init').chmod(0o755)
 subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(job/'init.cpio.gz')],check=True)

def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve');job.mkdir(exist_ok=False,parents=True)
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
  source=job/'source';source.mkdir();archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  tier=Path('/var/tmp/modelos-disk-tier/serve-qwen3');tier.mkdir(exist_ok=True,parents=True);(tier/'hf').mkdir(exist_ok=True)
  for original,target in [(args.image/'memory.bin',tier/'memory.bin'),*[(p,tier/'hf'/p.name)for p in Path('/workspaces/models/qwen3-0.6b/hf').iterdir()if p.is_file()]]:
   if not target.exists()or target.stat().st_size!=original.stat().st_size:
    shutil.copyfile(original,target)
    with target.open('rb')as f:os.fsync(f.fileno())
  case=json.loads(args.text_reference.read_text())[0]
  config=dict(mapped_snapshot_trial=args.mapped_snapshot_trial,source_commit=revision,image=str(args.image.resolve()),tier=str(tier),reference_cache=str(args.reference_cache.resolve()),case=dict(text=case['text'],output_ids=case['output_ids'],output_text=case['output_text']))
  for name in ['cache/triton','cache/inductor','config','tmp']:(job/name).mkdir(parents=True)
  shutil.copyfile(args.config/'command.json',job/'config/command.json');fixture=json.loads((args.config/'requests.json').read_text());fixture.update(cold_control=True,linux_service=True,reference_policy='current-worker',family_output_dma=True,family_joined_graph=False);save(job/'config/requests.json',fixture);save(job/'job.json',config)
  os.environ['MODELOS_TEXT_RUNTIME']=str(args.runtime.resolve())
  builder=module('cold_control_prepare',REPO/'serve/gpu-l1/generic/linux-prepare.py');builder.prepare(args.image.resolve(),args.template_worker.resolve(),job/'library',runtime_bindings=True)
  subprocess.run(['cc','-shared','-fPIC',str(HERE/'cold-observer.c'),'-o',str(job/'cold-observer.so')],check=True)
  prepare_init(job,source)
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',PYTHON,str(source/'serve/gpu-l1/production/cold.py'),'run',str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
 q=s.add_parser('submit');q.add_argument('--mapped-snapshot-trial',action='store_true');q.add_argument('--image',type=Path,required=True);q.add_argument('--runtime',type=Path,required=True);q.add_argument('--template-worker',type=Path,required=True);q.add_argument('--config',type=Path,required=True);q.add_argument('--reference-cache',type=Path,required=True);q.add_argument('--text-reference',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
 q=s.add_parser('run');q.add_argument('job',type=Path)
 a=p.parse_args()
 if a.action=='run':raise SystemExit(execute(a.job))
 try:submit(a)
 except BaseException as error:
  if a.output.is_dir():save(a.output/'done.json',dict(pass_=False,stage='CPU preparation or queue',error=repr(error)))
  raise
