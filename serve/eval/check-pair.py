#!/usr/bin/env python3
"""One post-udev frozen-launcher B64 setup pair; no final/causal loop claim."""
import argparse,fcntl,json,os,shutil,statistics,subprocess,sys,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];BASE=Path('/workspaces/hw');PYTHON='/workspaces/venvs/perf-sglang/bin/python'
IMAGE=BASE/'eval-image';SOURCE=Path('/workspaces/serve/tails-qualified-r1')

def rates(path):
 data=json.loads(path.read_text());assert data['pass'],(path,data.get('error'),data.get('traceback'))
 samples=[r['full_tokens_per_second']for r in data['samples']if(r['batch_size'],r['input_len'],r['output_len'])==(64,128,128)]
 assert len(samples)==5,(path,len(samples))
 return dict(median=statistics.median(samples),minimum=min(samples),maximum=max(samples),repeats=len(samples),gate_tokens=data['gate_tokens'],result=str(path),boundary=data['boundary'])

def run(job,resume=None):
 result=dict(pass_=False,start=time.time(),stage='CPU-only NR_CPUS=20 rebuild',quiet_host_final=False,causal_udev_cost='not isolated: CPU count, pinning, memory and network also changed')
 try:
  deadline=time.monotonic()+900
  while not(IMAGE/'build-done.json').exists():
   if time.monotonic()>deadline:raise TimeoutError('Private ModelOS CPU-limit build')
   time.sleep(.5)
  built=json.loads((IMAGE/'build-done.json').read_text());assert built['pass_'],built
  env=dict(os.environ,TMPDIR=str(job/'tmp'),HOME=str(job/'home'),CARGO_HOME='/workspaces/serve/cargo-home',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',MODELOS_TEXT_RUNTIME=str(SOURCE/'text-runtime'),MODELOS_TEXT_SOURCE=str(REPO/'serve/cpu-text'))
  tc='/workspaces/serve/toolchain';lib=f'{tc}/usr/lib/x86_64-linux-gnu'
  env.update(PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=lib,C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,PKG_CONFIG_PATH=f'{lib}/pkgconfig')
  # Both paths call serve/eval/guest.py. Each exits its own flock completely
  # before the next guest is queued. CPU compilation finishes before either.
  result['stage']='same-kernel Rust/Linux B64';(job/'running.json').write_text(json.dumps(result))
  command=['flock','/workspaces/gpu.lock',PYTHON,str(REPO/'serve/gpu-l1/generic/stock-http.py'),'--corpus','/workspaces/serve/text-sharegpt.json','--config',str(SOURCE/'config'),'--reference-cache','/workspaces/serve/linux-pair-r1/reference-cache.json','--text-reference','/workspaces/serve/image-mega-pair-owner-r1/text-reference.json','--linux-image',str(IMAGE),'--reuse-native-image','--preserve-observer-dma','--linux-only','--benchmark-batches','64','--benchmark-shape','128/128','--benchmark-repeats','5','--output',str(job/'linux')]
  if resume:
   previous=json.loads((resume/'done.json').read_text());result['linux']=rates(Path(previous['linux']['result']));linux_launch=resume/'linux/launcher.json'
   result['linux_reused_from']=str(resume)
  else:
   subprocess.run(command,cwd=REPO,env=env,check=True)
   result['linux']=rates(max(IMAGE.glob('linux-run-*/result.json'),key=lambda p:p.parent.name));linux_launch=job/'linux/launcher.json'
  result['stage']='ModelOS same-image B64';(job/'running.json').write_text(json.dumps(result))
  subprocess.run(['flock','/workspaces/gpu.lock',PYTHON,str(REPO/'serve/gpu-l1/production/run.py'),'--root',str(IMAGE),'--batch','64','--shape','128/128','--gate-shape','--repeats','5','--native-text-gateway'],cwd=REPO,env=env,check=True)
  native_path=max(IMAGE.glob('run-*/result.json'),key=lambda p:p.parent.name);result['modelos']=rates(native_path)
  text=native_path.with_name('eval-boot.log').read_text(errors='replace')
  assert'MODELOS_READY workers=8'in text,'ModelOS did not online all eight vCPUs'
  for launchfile in [linux_launch,native_path.parent/'launcher.json']:
   launch=json.loads(launchfile.read_text());assert launch['pinned_before_boot']and launch['vhost_verified']and launch['tap_removed']and len(launch['vcpus'])==8,launchfile
  result.update(pass_=True,stage='complete',online_vcpus=8,precision='BF16',shape='128/128 B64',guest_ram_mib=32768,launcher='serve/eval/guest.py',interleaved=False)
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')
 return 0 if result['pass_']else 1

def submit(job,resume=None):
 job=job.resolve();assert job.is_relative_to(BASE);job.mkdir(parents=True,exist_ok=False)
 with(BASE/'queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);source=job/'source';source.mkdir()
  # Include the current lane code before publication, without others' changes.
  archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  shutil.copyfile(Path(__file__),source/'serve/eval/check-pair.py')
  for name in ['tmp','home']:(job/name).mkdir()
  child_command=[sys.executable,str(source/'serve/eval/check-pair.py'),'run',str(job)]
  if resume:child_command+=['--resume-linux-job',str(resume.resolve())]
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen(child_command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),))
  (job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run']);p.add_argument('job',type=Path);p.add_argument('--resume-linux-job',type=Path,help='Retain a completed matching Linux half after a native startup failure');a=p.parse_args()
 if a.action=='submit':submit(a.job,a.resume_linux_job)
 else:raise SystemExit(run(a.job,a.resume_linux_job))
