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
 cfg=json.loads((job/'job.json').read_text());result=dict(pass_=False,diagnostic=True,stage='production guest startup',engine=cfg['engine'],precision='BF16',boundary='plan-v2 small guest, shared tap/vhost launcher; warm text HTTP/SSE TCP including server tokenizer/detokenizer; complete requests; cold restore excluded')
 try:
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
   vm.verify();result['launcher']=str(job/'guest/launcher.json');result['stage']='original-worker vectors and closed-loop request';save(job/'progress.json',result)
   assert cfg['engine'].startswith('sglang'),'OpenAI closed-loop adapter is not yet connected to this diagnostic'
   sys.path.insert(0,str(REPO/'serve/gpu-l1/production'));from boundary import measure
   cases=[]
   with Path(cfg['corpus']).open()as source:
    for line in source:
     c=json.loads(line)
     if c['shape']=='128/128':cases.append(c)
     if len(cases)==256:break
   assert len(cases)==256
   with vm.client_affinity():
    # Independent untimed calls to the original production endpoint. No image,
    # capture hook, custom sampler, or output-based corpus selection is used.
    original,ids=measure(base,cases[:1],128,128,job/'reference-harness.jsonl','original-worker-B1')
    closed_cases=[dict(cases[0],output_ids=ids[0],output_text=original['output_texts'][0])]
    measured,output=measure(base,closed_cases,128,128,job/'closed-harness.jsonl','production-B1')
    result['closed_loop']=dict(batch=1,input_tokens=128,output_tokens=128,latency_s=measured['latency'],output_tokens_per_second=128/measured['latency'],token_gate='128/128')
    save(job/'progress.json',result)
    with(job/'reference-corpus.jsonl').open('w')as dest:
     for start in range(0,len(cases),64):
      group=cases[start:start+64];row,outputs=measure(base,group,128,128,job/'reference-harness.jsonl','original-worker-B64')
      for c,tokens,text in zip(group,outputs,row['output_texts']):
       c['references']={cfg['engine']:dict(output_ids=tokens,output_text=text)};dest.write(json.dumps(c,separators=(',',':'))+'\n')
    # Flush once before the trace. Warmed executable/weights remain resident.
    requests.get(base+'/flush_cache',timeout=30).raise_for_status()
    load=dict(engine=cfg['engine'],protocol='sglang',model='perf',url=base+'/generate',corpus=str(job/'reference-corpus.jsonl'),shape='128/128',rate=32,duration_s=2,seed=20261105,diagnostic=True,launcher_manifest=str(job/'guest/launcher.json'),qemu_pids=[vm.pid,*map(int,vm.record['vhost_threads'])],output=str(job/'loadgen.json'),raw_output=str(job/'requests.jsonl'))
    save(job/'loadgen-config.json',load);result['stage']='compiled open-loop endpoint diagnostic';save(job/'progress.json',result)
    subprocess.run([str(job/'loadgen'),str(job/'loadgen-config.json')],check=True)
    result['open_loop']=json.loads((job/'loadgen.json').read_text())
   result['pass_']=True
 except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
 finally:save(job/'done.json',result)
 return 0 if result['pass_']else 1

def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(parents=True,exist_ok=False);source=job/'source';source.mkdir()
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  for name in ['tmp','home','triton','inductor']:(job/name).mkdir()
  argv,environment=command(args.engine,args.model,job,source/'serve/engine')
  if args.engine=='sglang-best':shutil.copyfile('/workspaces/engine/runs/sg-qkvwarp-b16-suite/qknorm_rope_stock_fma.cuh',source/'serve/engine/qknorm_rope_stock_fma.cuh')
  script='set -e\nulimit -c 0\nunset PYTHONPATH\n'+''.join('unset '+k+'\n'for k in os.environ if k.startswith(('ENGINE_','MODELOS_')))+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in environment.items())+'exec '+shlex.join(argv)+'\n'
  (job/'guest.sh').write_text(script);save(job/'job.json',dict(source_commit=revision,engine=args.engine,model=str(args.model),corpus=str(args.corpus.resolve()),server_command=argv,diagnostic=True))
  shutil.copyfile('/workspaces/serve/loadgen/loadgen',job/'loadgen');(job/'loadgen').chmod(0o755);prepare(job)
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',PYTHON,str(source/'serve/eval/production.py'),'run',str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 q=sub.add_parser('submit');q.add_argument('--output',type=Path,required=True);q.add_argument('--engine',choices=['sglang-stock','sglang-best','vllm','trtllm'],required=True);q.add_argument('--model',type=Path,default=Path('/workspaces/models/qwen3-0.6b/hf'));q.add_argument('--corpus',type=Path,default=Path('/workspaces/serve/eval-corpus-r1/cases.jsonl'))
 q=sub.add_parser('run');q.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='run':raise SystemExit(execute(a.job))
 try:submit(a)
 except BaseException as e:
  if a.output.is_dir():save(a.output/'done.json',dict(pass_=False,stage='prepare',error=repr(e)))
  raise
