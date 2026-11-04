#!/usr/bin/env python3
"""Fair Linux restore control: public cuda-checkpoint and CRIU, no replacement.

Official tools: https://github.com/NVIDIA/cuda-checkpoint and
https://github.com/checkpoint-restore/criu (CUDA plugin included).
The prior COLD.md Linux control library/factory is checkpointed unchanged.
One local-disk-tier checkpoint is created after an exact HTTP token and reused
by three fresh guests; image creation is outside restore-to-token timing.
"""
import argparse,fcntl,importlib.util,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
spec=importlib.util.spec_from_file_location('cold_control',HERE/'cold.py');cold=importlib.util.module_from_spec(spec);spec.loader.exec_module(cold)

def execute(job):
 config=json.loads((job/'job.json').read_text());config['checkpoint_activity']='official CUDA/CRIU capture of the running Rust/Linux control';result=dict(pass_=False,stage='checkpoint creation',rows=[],boundary='Qwen3-0.6B BF16, same Rust/Linux control and tuned production kernels; B1 128/1 text HTTP/SSE TCP including tokenizer/detokenizer; fresh guest to first exact token; public CRIU/CUDA restore; local disk tier')
 try:
  if config.get('checkpoint_source'):
   origin=Path(config['checkpoint_source'])/'linux--1-cold-loader/checkpoint-result.json'
   capture=json.loads(origin.read_text());assert capture['pass_'],'Only a completed public dump can be reused'
   result['checkpoint_bytes']=capture['image_bytes']
  else:
   (job/'checkpoint-mode').write_text('capture\n');cold.guest(job,config,'linux',-1,False)
  result['stage']='three fresh restore guests';cold.save(job/'progress.json',result)
  for repeat in range(3):
   (job/'checkpoint-mode').write_text('restore\n');config['checkpoint_activity']='official CUDA/CRIU restore in fresh guest '+str(repeat)
   for path in (Path(config['tier'])/config['checkpoint_name']).iterdir():
    if path.is_file():
     with path.open('rb')as stream:os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
   result['rows']+=cold.guest(job,config,'linux',repeat,False);cold.save(job/'progress.json',result)
  result['pass_']=True
 except BaseException as error:
  result.update(error=repr(error),traceback=traceback.format_exc())
  outcomes=list(job.glob('linux-*/checkpoint-result.json'))
  if outcomes:result['tool_outcome']=json.loads(max(outcomes,key=lambda p:p.stat().st_mtime).read_text())
 finally:cold.save(job/'done.json',result)
 return 0 if result['pass_']else 1

def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve');base=args.control.resolve()
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(parents=True,exist_ok=False)
  tools=Path('/workspaces/serve/checkpoint-tools')
  assert all(p.is_file()for p in [tools/'source/criu/criu',tools/'root/usr/libexec/criu/cuda_plugin.so',tools/'root/usr/bin/cuda-checkpoint']),'Install the public tools before queueing'
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();source=job/'source';source.mkdir()
  archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  config=json.loads((base/'job.json').read_text());config.update(source_commit=revision,checkpoint=True,mapped_snapshot_trial=False)
  config['checkpoint_name']=job.name
  if args.reuse_checkpoint:
   origin=args.reuse_checkpoint.resolve();capture=json.loads((origin/'linux--1-cold-loader/checkpoint-result.json').read_text())
   config['checkpoint_name']=json.loads((origin/'job.json').read_text()).get('checkpoint_name','checkpoint')
   assert capture['pass_']and(Path(config['tier'])/config['checkpoint_name']/'inventory.img').is_file()
   config['checkpoint_source']=str(origin)
  else:assert not(Path(config['tier'])/config['checkpoint_name']).exists(),'Keep only one checkpoint; remove an owned rejected one before retry'
  for name in ['tmp','home']:(job/name).mkdir()
  shutil.copytree(base/'config',job/'config');shutil.copyfile(base/'cold-observer.so',job/'cold-observer.so');(job/'library').symlink_to(base/'library',target_is_directory=True);cold.save(job/'job.json',config)
  cold.prepare_init(job,source,'checkpoint-guest.py')
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',cold.PYTHON,str(source/'serve/gpu-l1/production/checkpoint.py'),'run',str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  cold.save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
 q=s.add_parser('submit');q.add_argument('--reuse-checkpoint',type=Path,help='Reuse a completed public dump, without another image copy');q.add_argument('--control',type=Path,default=Path('/workspaces/serve/cold-http-r2'));q.add_argument('--output',type=Path,required=True)
 q=s.add_parser('run');q.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='run':raise SystemExit(execute(a.job))
 try:submit(a)
 except BaseException as error:
  if a.output.is_dir():cold.save(a.output/'done.json',dict(pass_=False,stage='prepare',error=repr(error)))
  raise
