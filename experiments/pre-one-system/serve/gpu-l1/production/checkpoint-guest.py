"""Use unmodified public CRIU/CUDA tools on the running cold Linux control."""
import json,os,shlex,subprocess,sys,time,traceback
from pathlib import Path
job=Path(sys.argv[1]);run=Path(sys.argv[2]);config=json.loads((job/'job.json').read_text())
mode=(job/'checkpoint-mode').read_text().strip();source=job/'source/serve';python='/workspaces/venvs/perf-sglang/bin/python'
tools=Path('/workspaces/serve/checkpoint-tools');criu=tools/'source/criu/criu';plugins=tools/'root/usr/libexec/criu';checkpoint=tools/'root/usr/bin/cuda-checkpoint'
images=Path('/run/modelos-tier')/config.get('checkpoint_name','checkpoint');result=dict(pass_=False,mode=mode,stage='tool setup')
os.sched_setaffinity(0,{3})
env=dict(os.environ,TMPDIR=str(job/'tmp'),PATH=f'{tools}/root/usr/bin:/usr/sbin:/usr/bin:/sbin:/bin',LD_LIBRARY_PATH=f'{tools}/root/usr/lib/x86_64-linux-gnu:/usr/lib:/usr/lib/x86_64-linux-gnu')

def save(path,value):
 temporary=path.with_suffix('.next');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def command(argv,log,timeout=300):
 with(run/log).open('w')as output:
  start=time.monotonic();p=subprocess.run(list(map(str,argv)),env=env,stdout=output,stderr=subprocess.STDOUT,timeout=timeout)
 elapsed=time.monotonic()-start
 result.update(command=list(map(str,argv)),returncode=p.returncode,operation_s=elapsed)
 if p.returncode:
  detail=(run/log).read_text(errors='replace')[-1800:]
  internal=run/('dump.log'if mode=='capture'else'restore.log')
  if internal.exists():detail+='\n'+internal.read_text(errors='replace')[-3500:]
  raise RuntimeError(f'{log}: exit {p.returncode}; '+detail)
 return elapsed

try:
 # Guest-only documented compatibility setting: libuv's existing epoll
 # fallback avoids mappings CRIU 4.2.1 cannot serialize. No CUDA/CRIU code is
 # replaced. See docs.kernel.org/admin-guide/sysctl/kernel.html#io-uring-disabled.
 assert os.getpid()==1 and Path('/run/busybox').is_file(),'checkpoint controller must be guest PID 1'
 setting=Path('/proc/sys/kernel/io_uring_disabled');setting.write_text('2\n')
 result['guest_io_uring_disabled']=int(setting.read_text());assert result['guest_io_uring_disabled']==2
 command([criu,'--version'],'criu-version.log',30);command([checkpoint,'--help'],'cuda-version.log',30)
 # Debian ships these kernel features as modules; configure the stock guest,
 # rather than mistaking a missing diagnostic module for unsupported CUDA.
 with(run/'modules.log').open('w')as log:
  for name in ['unix_diag','tcp_diag','udp_diag','netlink_diag','af_packet_diag','ip_tables','iptable_filter','iptable_raw','xt_tcpudp','nf_tables','nft_compat']:
   subprocess.run([str(tools/'root/usr/bin/modprobe'),name],env=env,stdout=log,stderr=log,timeout=20)
 common=['-L',plugins,'-D',images,'-W',run,'-v4','--shell-job','--tcp-established','--link-remap','--file-locks','--manage-cgroups=ignore','--external','mnt[]:sm','--ghost-limit',str(64<<20)]
 if mode=='capture':
  result['stage']='production graph factory';root=run/'stage-0';root.mkdir();(root/'home').mkdir();(root/'tmp').mkdir()
  factory=dict(env,TMPDIR=str(root/'tmp'),HOME=str(root/'home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MAX_JOBS='4',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',PATH=f'{tools}/root/usr/bin:/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/sbin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{tools}/root/usr/lib/x86_64-linux-gnu:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib',MODELOS_FAMILY_CONFIG=str(job/'config'),MODELOS_FAMILY_REFERENCE=config['reference_cache'],MODELOS_IMAGE_RECORDER=str(job/'cold-observer.so'),MODELOS_COLD_HOOK=str(source/'gpu-l1/production/cold-hook.py'))
  factory.pop('PYTHONPATH',None);factory.pop('LD_PRELOAD',None)
  def unpin():os.sched_setaffinity(0,{0,1,2,3})
  # Open stdio after entering the mount namespace. An inherited regular
  # file carries the parent's mount ID, which CRIU cannot resolve here.
  target_command=['setsid','--',str(checkpoint),'--launch-job',python,str(source/'gpu-l1/generic/capture.py'),str(root)]
  # Private IPC tmpfs mounts must belong to the captured namespace;
  # otherwise CRIU treats them as external and fresh guests lack their data.
  setup=[]
  for point,options in [('/dev/shm','size=4G,mode=1777'),('/tmp','mode=1777')]:
   setup+=[['/run/busybox','umount',point],['/run/busybox','mount','-t','tmpfs','-o',options,'tmpfs',point]]
  inner=' && '.join(shlex.join(command)for command in setup)+' && exec '+shlex.join(target_command)+' </dev/null >'+shlex.quote(str(root/'launcher.log'))+' 2>&1'
  with(root/'namespace.log').open('w')as log:
   process=subprocess.Popen(['unshare','--mount','--pid','--fork','--mount-proc','/bin/bash','-c',inner],env=factory,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,preexec_fn=unpin)
   deadline=time.monotonic()+360
   while True:
    if process.poll()is not None:raise RuntimeError('Factory exited: '+''.join(p.read_text(errors='replace')[-1500:]for p in [root/'namespace.log',root/'launcher.log']if p.exists()))
    if(root/'linux-ready.json').exists()and not(root/'linux-start.json').exists():save(root/'linux-start.json',dict(library=str(job/'library/libmodelos-linux.so'),bind_live=True))
    text=(root/'server.log').read_text(errors='replace')if(root/'server.log').exists()else''
    if'SERVE_READY port=7373'in text and'TEXT_GATEWAY_READY port=8001'in text:break
    if(root/'linux-stopped.json').exists():raise RuntimeError((root/'linux-stopped.json').read_text())
    assert time.monotonic()<deadline,'Factory readiness timeout';time.sleep(.02)
   (run/'ready-0').touch()
   while not(run/'done-0').exists():time.sleep(.01)
   children=Path(f'/proc/{process.pid}/task/{process.pid}/children').read_text().split();assert len(children)==1,children;target=int(children[0])
   nspid=next(line for line in Path(f'/proc/{target}/status').read_text().splitlines()if line.startswith('NSpid:'));assert nspid.split()[-1]=='1',nspid
   images.mkdir(exist_ok=False);result['stage']='CRIU dump with official CUDA plugin'
   mounts=['--external','mnt[/]:perfroot','--external','mnt[/workspaces]:workspace','--external','mnt[/run/modelos-tier]:disktier','--external','mnt[/workspaces/models/qwen3-0.6b/hf]:model']
   (run/'phase').write_text(result['stage'])
   command([criu,'dump',*common,*mounts,'-t',target,'-o','dump.log'],'dump-console.log')
   assert(images/'inventory.img').exists(),'CRIU did not produce an inventory'
   result.update(pass_=True,image_bytes=sum(p.stat().st_size for p in images.iterdir()if p.is_file()))
 else:
  assert mode=='restore';result['stage']='CRIU restore with official CUDA plugin';assert(images/'inventory.img').exists()
  # A non-recursive root bind is the ordinary CRIU container root. Keeping
  # --root explicit also preserves the mount engine's temporary yard while
  # it constructs the restored namespace. No filesystem data is copied.
  rootfs=run/'rootfs';rootfs.mkdir()
  command(['/run/busybox','mount','--bind','/',rootfs],'rootfs.log',30)
  mounts=['--external',f'mnt[perfroot]:{rootfs}','--external','mnt[workspace]:/workspaces','--external','mnt[disktier]:/run/modelos-tier','--external','mnt[model]:/workspaces/models/qwen3-0.6b/hf']
  (run/'phase').write_text(result['stage'])
  command([criu,'restore',*common,*mounts,'--mntns-compat-mode','--root',rootfs,'--restore-detached','--pidfile',run/'restored.pid','-o','restore.log'],'restore-console.log')
  (run/'ready-0').touch();deadline=time.monotonic()+60
  while not(run/'done-0').exists():
   assert time.monotonic()<deadline,'Restored HTTP first-token request timed out';time.sleep(.01)
  result['pass_']=True
except BaseException as error:
 result.update(error=repr(error),traceback=traceback.format_exc())
finally:
 save(run/'checkpoint-result.json',result);print('CHECKPOINT_RESULT',json.dumps(result),flush=True)
 # This controller is PID 1 after the standard initramfs switch_root.
 subprocess.run(['/run/busybox','poweroff','-f'],check=False)
if not result['pass_']:raise SystemExit(1)
