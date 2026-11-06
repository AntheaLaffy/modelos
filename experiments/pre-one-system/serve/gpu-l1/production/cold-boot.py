#!/usr/bin/env python3
"""Split the existing native cold-start boundary with QMP and serial markers.

This reuses the qualified image, first-token client and local disk tier. -S
keeps vCPUs stopped until QEMU has initialized its devices and image loaders;
cont and the first Linux-version line bound firmware plus kernel decompression.
No GPU commands or kernel code change in this measurement.
"""
import argparse,fcntl,importlib.util,json,subprocess,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
spec=importlib.util.spec_from_file_location('cold_control',HERE/'cold.py');cold=importlib.util.module_from_spec(spec);spec.loader.exec_module(cold)

def execute(job):
 config=json.loads((job/'job.json').read_text());result=dict(pass_=False,rows=[],boundary='Qwen3-0.6B BF16; native image with tuned production SGLang kernels; B1 128/1 text HTTP/SSE TCP including tokenizer/detokenizer; guest Popen through first exact token; local disk-tier cold artifact pages')
 try:
  images=[('baseline',config['image']),('calibrated',config['compare_image'])]if config.get('compare_image')else[('loader',config['image'])]
  for repeat in range(3):
   for variant,image in images:
    current=dict(config,image=image)
    result['rows']+=cold.guest(job,current,'modelos',repeat,False,variant);cold.save(job/'progress.json',result)
  result['pass_']=True
 except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
 finally:cold.save(job/'done.json',result)
 return 0 if result['pass_']else 1

def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(parents=True,exist_ok=False)
  config=json.loads((args.control/'job.json').read_text());assert not config.get('checkpoint')
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();source=job/'source';source.mkdir()
  archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  config.update(source_commit=revision,boot_accounting=True)
  if args.image:config['image']=str(args.image.resolve())
  if args.compare_image:config['compare_image']=str(args.compare_image.resolve())
  cold.save(job/'job.json',config)
  with(job/'job.log').open('w')as log:
   child=subprocess.Popen(['flock','/workspaces/gpu.lock',cold.PYTHON,str(source/'serve/gpu-l1/production/cold-boot.py'),'run',str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  cold.save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
 q=s.add_parser('submit');q.add_argument('--control',type=Path,default=Path('/workspaces/serve/cold-http-r2'));q.add_argument('--output',type=Path,required=True);q.add_argument('--compare-image',type=Path,help='Alternate CPU/RM-only image; three interleaved cold guests per variant');q.add_argument('--image',type=Path,help='CPU/RM-only image sharing the qualified capture payload')
 q=s.add_parser('run');q.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='run':raise SystemExit(execute(a.job))
 try:submit(a)
 except BaseException as error:
  if a.output.is_dir():cold.save(a.output/'done.json',dict(pass_=False,stage='prepare',error=repr(error)))
  raise
