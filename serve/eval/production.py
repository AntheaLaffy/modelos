#!/usr/bin/env python3
"""Short plan-v2 production endpoint/client diagnostic through the one launcher.

This bootstrap is labelled diagnostic: final five-run interleaving/quiet-host
orchestration is separate. No Rust/Linux attribution column is run here.
"""
import argparse,fcntl,importlib.util,json,lzma,os,shlex,shutil,subprocess,sys,time,traceback
from pathlib import Path
import requests
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];PYTHON='/workspaces/venvs/perf-sglang/bin/python'
spec=importlib.util.spec_from_file_location('eval_shared_guest',HERE/'guest.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
from baselines import command

def save(path,row):
 next_=path.with_suffix('.next');next_.write_text(json.dumps(row,indent=2)+'\n');next_.replace(path)

def prepare(job):
 root=job/'init-root';shutil.copytree('/workspaces/serve/generic-stock/init-root',root,symlinks=True,copy_function=os.link)
 for name in ['failover','net_failover','virtio_net']:(root/(name+'.ko')).write_bytes(lzma.decompress(next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob(name+'.ko.xz')).read_bytes()))
 script=(root/'init').read_text().replace('mkdir -p /sysroot/workspaces/serve/guest-local','true').replace('mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose perflocal /sysroot/workspaces/serve/guest-local || poweroff -f','true')
 script=script.replace('ip link set lo up','ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2')
 script=script.replace(' NVreg_DynamicPowerManagement=0x00 NVreg_RestrictProfilingToAdminUsers=0','')
 script=script.replace('/workspaces/serve/generic-stock/job.sh',str(job/'guest.sh'));(root/'init').unlink();(root/'init').write_text(script);(root/'init').chmod(0o755)
 subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(job/'init.cpio.gz')],check=True)

def execute(job):
 cfg=json.loads((job/'job.json').read_text());client=None;client_log=None;result=dict(pass_=False,diagnostic=True,stage='production guest startup',engine=cfg['engine'],precision='BF16',boundary='plan-v2 small guest, shared tap/vhost launcher; warm text HTTP/SSE TCP including server tokenizer/detokenizer; complete requests; cold restore excluded')
 try:
  env=dict(os.environ);libs=Path(PYTHON).parents[1]/'lib/python3.12/site-packages'
  env['LD_LIBRARY_PATH']=str(libs/'torch/lib')+':'+str(libs/'nvidia/cu13/lib')+(':'+env['LD_LIBRARY_PATH']if env.get('LD_LIBRARY_PATH')else'')
  result['stage']='host client initialization';save(job/'progress.json',result)
  client_log=(job/'client.log').open('w')
  client=subprocess.Popen([PYTHON,str(HERE/'production-client.py'),str(job)],cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=client_log,stderr=subprocess.STDOUT)
  deadline=time.monotonic()+120
  while not(job/'client-ready.json').exists():
   assert client.poll()is None,'Host client dependency preflight failed; see client.log'
   assert time.monotonic()<deadline,'Host client dependency preflight timeout';time.sleep(.1)
  result['stage']='production guest startup';save(job/'progress.json',result)
  payload=['qemu-system-x86_64','-kernel','/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64','-initrd',str(job/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none']
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(job/'guest'),activity='plan-v2 production '+cfg['engine']+'; complete 128/128 text TCP; stock CUDA worker',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  with launcher.launch(payload,job/'guest',profile='small',lock_held=True)as vm:
   base=f'http://{vm.host}:8000';deadline=time.monotonic()+600
   while True:
    assert vm.poll()is None,'Production guest exited; see guest/eval-boot.log'
    try:
     if requests.get(base+'/health',timeout=2).status_code==200:break
    except requests.RequestException:pass
    assert time.monotonic()<deadline,'Production readiness timeout';time.sleep(.25)
   vm.verify()
   import re
   versions=re.findall(r'EVAL_SOFTWARE (\{[^\r\n]*\})',(job/'guest/eval-boot.log').read_text(errors='replace'))
   if versions:
    result['software']=json.loads(versions[-1]);expected='2.14.1+cu130'if cfg['engine'].startswith('sglang')else'2.13.0'if cfg['engine']=='vllm'else'2.9.1+cu130'
    result['plan_torch_match']=result['software']['torch']==expected or(cfg['engine']=='vllm'and result['software']['torch'].split('+')[0]==expected)
   result['launcher']=str(job/'guest/launcher.json');result['stage']='original-worker vectors and closed-loop request';save(job/'progress.json',result)
   models=requests.get(base+'/v1/models',timeout=30);models.raise_for_status();served_model=models.json()['data'][0]['id']
   save(job/'client-start.json',dict(base=base,served_model=served_model,qemu_pids=[vm.pid,*map(int,vm.record['vhost_threads'])],launcher=str(job/'guest/launcher.json')))
   while client.poll()is None:
    assert vm.poll()is None,'Production guest exited during client requests'
    time.sleep(.1)
   assert client.returncode==0,f'Host client exited {client.returncode}; see client.log'
   measured=json.loads((job/'client-done.json').read_text());assert measured['pass_'],measured
   result.update(closed_exact_qualified=measured['closed_exact_qualified'],qualified=measured['qualified'],closed_loop=measured['closed_loop'],closed_loops=measured['closed_loops'],open_loop=measured['open_loop'],open_loops=measured['open_loops'])
   result['pass_']=True
 except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
 finally:
  if client is not None and client.poll()is None:
   client.terminate()
   try:client.wait(timeout=10)
   except subprocess.TimeoutExpired:client.kill();client.wait()
  if client_log is not None:client_log.close()
  save(job/'done.json',result)
 return 0 if result['pass_']else 1

def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(parents=True,exist_ok=False);source=job/'source';source.mkdir()
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  for name in ['tmp','home','triton','inductor']:(job/name).mkdir()
  argv,environment=command(args.engine,args.model,job,source/'serve/engine',batch=64 if args.best_profile=='large'else 1)
  if args.engine=='trtllm':(job/'trt-options.yaml').write_text('kv_cache_config:\n  enable_block_reuse: false\n  free_gpu_memory_fraction: 0.85\n')
  if args.engine=='sglang-best':shutil.copyfile('/workspaces/engine/runs/sg-qkvwarp-b16-suite/qknorm_rope_stock_fma.cuh',source/'serve/engine/qknorm_rope_stock_fma.cuh')
  package='sglang'if args.engine.startswith('sglang')else'vllm'if args.engine=='vllm'else'tensorrt_llm'
  probe='import importlib.metadata as m,json,torch; print("EVAL_SOFTWARE "+json.dumps(dict(engine=m.version('+repr(package)+'),torch=torch.__version__,torch_distribution=m.version("torch"))))'
  version_command=shlex.join([str(Path(argv[0]).parent/'python'),'-c',probe])
  script='set -e\nulimit -c 0\nunset PYTHONPATH\n'+''.join('unset '+k+'\n'for k in os.environ if k.startswith(('ENGINE_','MODELOS_')))+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in environment.items())+version_command+'\nexec '+shlex.join(argv)+'\n'
  (job/'guest.sh').write_text(script);save(job/'job.json',dict(source_commit=revision,engine=args.engine,best_profile=args.best_profile,model=str(args.model),corpus=str(args.corpus.resolve()),long_corpus=str(args.long_corpus.resolve()),batches=args.batches,open_shape=args.open_shape,open_shapes=args.open_shapes,open_rate=args.open_rate,open_rates=args.open_rates,open_duration=args.open_duration,open_repeats=args.open_repeats,warmup_duration=args.warmup_duration,server_command=argv,diagnostic=True))
  shutil.copyfile('/workspaces/serve/loadgen/loadgen',job/'loadgen');(job/'loadgen').chmod(0o755);prepare(job)
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',PYTHON,str(source/'serve/eval/production.py'),'run',str(job)],cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 q=sub.add_parser('submit');q.add_argument('--output',type=Path,required=True);q.add_argument('--engine',choices=['sglang-stock','sglang-best','vllm','trtllm'],required=True);q.add_argument('--model',type=Path,default=Path('/workspaces/models/qwen3-0.6b/hf'));q.add_argument('--corpus',type=Path,default=Path('/workspaces/serve/eval-corpus-r1/cases.jsonl'))
 q.add_argument('--long-corpus',type=Path,default=Path('/workspaces/serve/eval-corpus-r1/long-cases.jsonl'));q.add_argument('--batches',nargs='+',type=int,choices=[1,4,16,32,64],default=[1,4,16,32,64])
 q.add_argument('--open-shape',choices=['128/128','mixed'],default='128/128');q.add_argument('--open-rate',type=int,default=32);q.add_argument('--open-duration',type=float,default=2);q.add_argument('--open-repeats',type=int,default=3);q.add_argument('--warmup-duration',type=float,default=5)
 q.add_argument('--open-rates',nargs='+',type=int,help='Offer each rate in one warm guest, flushing caches before every trace')
 q.add_argument('--open-shapes',nargs='+',choices=['128/128','mixed'],help='Measure each shape with independent warmup and cache flush')
 q.add_argument('--best-profile',choices=['small','large'],default='large',help='Previously accepted mega flags; one fixed profile per guest')
 q=sub.add_parser('run');q.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='run':raise SystemExit(execute(a.job))
 try:submit(a)
 except BaseException as e:
  if a.output.is_dir():save(a.output/'done.json',dict(pass_=False,stage='prepare',error=repr(e)))
  raise
