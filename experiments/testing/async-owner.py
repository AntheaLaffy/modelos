#!/usr/bin/env python3
"""Queue the submit/poll milestone against the threaded synchronous adapter.

Both variants use one captured image, one rebuilt CPU kernel and the shared
frozen shared launcher. Every pre-M5 result is diagnostic.
"""
import argparse,fcntl,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
PYTHON='/workspaces/venvs/perf-sglang/bin/python'
def save(path,value):
 temporary=path.with_suffix('.next');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
def execute(job):
 cfg=json.loads((job/'job.json').read_text());image=Path(cfg['image']);result=dict(pass_=False,diagnostic=True,stage='submit/poll threaded adapter pair',variants=[])
 try:
  for mode in ['synchronous','submit-poll']:
   result['stage']=mode;save(job/'progress.json',result)
   command=['flock','/workspaces/gpu.lock',PYTHON,str(HERE.parent/'gpu-l1/production/run.py'),'--root',str(image),'--async-control',mode,'--native-text-gateway','--text-reference',str(image/'text-reference.json'),'--batches','1','16','64','--shape','ledger','--gate-shape','--repeats','3','--compiled-tail-config',str(job/'open-config.json'),'--idle-samples',str(cfg.get('idle_samples',0))]
   with(job/(mode+'.log')).open('w')as log:
    status=subprocess.run(command,cwd=REPO,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
   latest=max(image.glob('run-*/result.json'),key=lambda p:p.stat().st_mtime_ns)
   data=json.loads(latest.read_text());result['variants'].append(dict(mode=mode,result=str(latest),pass_=data['pass'],gate_tokens=data.get('gate_tokens'),samples=data.get('samples',data.get('rows',[])),compiled_tail=data.get('compiled_tail'),idle=[sample for b in data.get('benchmarks',[])for sample in b.get('idle',[])],error=data.get('error')))
   assert status==0 and data['pass'],result['variants'][-1]
  assert len({r['gate_tokens']for r in result['variants']})==1,'Variant gate scopes differ'
  result.update(pass_=True,precision='BF16',boundary='Qwen3-0.6B captured production kernels; shared 8P/32GiB tap/vhost guest; warm complete text HTTP/SSE TCP with in-guest tokenizer/detokenizer; cold restore excluded')
 except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
 finally:save(job/'done.json',result)
 return 0 if result['pass_']else 1
def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
 image=args.image.resolve();assert(image/'bzImage').is_file()
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(exist_ok=False);source=job/'source';source.mkdir()
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
  archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  shutil.copyfile('/workspaces/serve/loadgen/loadgen',job/'loadgen');(job/'loadgen').chmod(0o755)
  # The untouched production worker supplies vectors; preserve every prompt.
  with args.reference.open()as src,(job/'reference-corpus.jsonl').open('w')as dst:
   for line in src:
    case=json.loads(line);reference=case['references']['sglang-best']
    case['references']={'modelos':dict(reference,original_engine='sglang-best')};dst.write(json.dumps(case,separators=(',',':'))+'\n')
  save(job/'open-config.json',dict(engine='modelos',protocol='sglang',model='perf',corpus=str(job/'reference-corpus.jsonl'),shape='128/128',rate=32,duration_s=5,seed=20261105,diagnostic=True,binary=str(job/'loadgen')))
  save(job/'job.json',dict(image=str(image),revision=revision,idle_samples=args.idle_samples,diagnostic=True))
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen([PYTHON,str(source/'serve/eval/async-owner.py'),'run',str(job)],cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
 q=sub.add_parser('submit');q.add_argument('--image',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.add_argument('--reference',type=Path,default=Path('/workspaces/serve/eval-sglang-best-r1/reference-corpus.jsonl'))
 q.add_argument('--idle-samples',type=int,default=5)
 q=sub.add_parser('run');q.add_argument('job',type=Path);args=parser.parse_args()
 if args.action=='run':raise SystemExit(execute(args.job))
 try:submit(args)
 except BaseException as error:
  if args.output.is_dir():save(args.output/'done.json',dict(pass_=False,stage='prepare',error=repr(error)))
  raise
