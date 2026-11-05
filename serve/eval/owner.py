#!/usr/bin/env python3
"""Queue the M1 direct owner and threaded control at the frozen text boundary."""
import argparse,fcntl,importlib.util,json,os,shutil,subprocess,time,traceback
from pathlib import Path
import requests
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];PYTHON='/workspaces/venvs/perf-sglang/bin/python'
spec=importlib.util.spec_from_file_location('shared_guest',HERE/'guest.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
def save(path,row):
 tmp=path.with_suffix('.next');tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(path)
def oracle_module():
 spec=importlib.util.spec_from_file_location('m1_worker_oracle',HERE/'owner-oracle.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def prepare_corpus(job):
 # The M1 capability diagnostic deliberately repeats independently qualified
 # worker inputs. The shared generator still consumes rows without replacement;
 # final unique-prompt traces keep its default checks and are never expanded.
 cfg=json.loads((job/'open-config.json').read_text())
 if not cfg['reference_scope'].startswith('input-selected original-worker'):return
 assert cfg['diagnostic'] and cfg['shape']=='128/128' and cfg['rate']==32 and cfg['duration_s']==5
 path=job/'reference-corpus.jsonl';rows=[json.loads(line)for line in path.read_text().splitlines()if line.strip()]
 assert rows and all(row['shape']=='128/128' and len(row['references']['modelos']['output_ids'])==128 for row in rows)
 shutil.copyfile(path,job/'reference-source.jsonl')
 with path.open('w')as stream:
  for i in range(4096):
   row=rows[i%len(rows)];stream.write(json.dumps(dict(row,source_case_id=row['case_id'],case_id=f'm1-repeat-{i}'))+'\n')
 cfg.update(allow_repeated_prompts=True,diagnostic_repeat_rows=4096,corpus_unique_prompts=len({row['text']for row in rows}))
 save(job/'open-config.json',cfg)
def execute(job):
 cfg=json.loads((job/'config.json').read_text());result=dict(pass_=False,diagnostic=True,variants=[],output_readback='device BAR diagnostic'if cfg.get('bar_output')else'captured pinned-host DMA',binding_probe=cfg.get('binding_probe',False),prefill_gap_us=cfg.get('prefill_gap_us',0));client=None
 try:
  if cfg.get('source_oracle'):
   oracle_module().execute(job,[cfg['owner'],cfg['threaded']])
   if not cfg.get('closed_only'):prepare_corpus(job)
  for mode in ['owner','threaded']:
   image=Path(cfg[mode]);run=job/mode;run.mkdir();owner=mode=='owner';b=json.loads((image/'binding.json').read_text())
   save(run/'config.json',dict(image=str(image),text_reference=cfg.get('text_reference')or str(job/'oracle/text-reference.json'if cfg.get('source_oracle')else image/'text-reference.json'),owner=owner,idle_samples=5,open_config=str(job/'open-config.json'),loadgen=str(job/'loadgen'),closed_shapes=cfg.get('closed_shapes'),closed_only=cfg.get('closed_only',False),prefix_tokens=cfg.get('prefix_tokens',0)))
   (run/'tmp').mkdir();(run/'home').mkdir()
   env=dict(os.environ,TMPDIR=str(run/'tmp'),HOME=str(run/'home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');libs=Path(PYTHON).parents[1]/'lib/python3.12/site-packages';env['LD_LIBRARY_PATH']=str(libs/'torch/lib')+':'+str(libs/'nvidia/cu13/lib')
   with(run/'client.log').open('w')as log:
    client=subprocess.Popen([PYTHON,str(HERE/'owner-client.py'),str(run)],cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    deadline=time.monotonic()+120
    while not(run/'ready.json').exists():
     assert client.poll()is None,'Client initialization failed'
     assert time.monotonic()<deadline,'Client initialization timeout';time.sleep(.1)
    append='console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off '+f'memmap={b["reserved_bytes"]//1024}K$0x100000000 memmap={(b["text_asset_bytes"]+4095)//4096*4}K$0x{b["text_asset_phys"]:x}'
    if cfg.get('prefix_tokens'):append+=f' modelos_generic_prefix={cfg["prefix_tokens"]}'
    if cfg.get('bar_output'):append+=' modelos_generic_bar_output=1'
    if cfg.get('binding_probe'):append+=' modelos_generic_binding_probe=1'
    if cfg.get('probe_logits'):append+=f' modelos_generic_probe_logits=0x{cfg["probe_logits"]:x}'
    if cfg.get('probe_words'):append+=' modelos_generic_probe_words='+','.join(f'0x{x:x}'for x in cfg['probe_words'])
    if cfg.get('prefill_gap_us'):append+=f' modelos_generic_prefill_gap_us={cfg["prefill_gap_us"]}'
    payload=['qemu-system-x86_64','-kernel',str(image/'bzImage'),'-append',append,'-device',f'loader,file={image}/memory.bin,addr={b["data_phys"]},force-raw=on','-device',f'loader,file={b["text_asset"]},addr={b["text_asset_phys"]},force-raw=on']
    with Path('/workspaces/gpu.lock').open('a')as guard:
     fcntl.flock(guard,fcntl.LOCK_EX)
     save(Path('/workspaces/serve/last-guest.json'),dict(run=str(run),activity='M1 '+mode+' text HTTP and production GPU Op',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
     with launcher.launch(payload,run/'guest',profile='small',lock_held=True)as vm:
      base=f'http://{vm.host}:8000';deadline=time.monotonic()+90;network_deadline=None
      while True:
       assert vm.poll()is None,'Guest exited'
       text=(run/'guest/eval-boot.log').read_text(errors='replace')
       assert 'Kernel panic'not in text,'Kernel panic; see eval-boot.log'
       if ('SERVE_READY port=8000'if owner else'TEXT_GATEWAY_READY port=8000')in text:
        if network_deadline is None:network_deadline=time.monotonic()+15
        assert time.monotonic()<network_deadline,'Owner started but TCP is not ready'
       try:
        if ('SERVE_READY port=8000'if owner else'TEXT_GATEWAY_READY port=8000')in text and requests.get(base+'/health',timeout=.5).status_code==200:break
       except requests.RequestException:pass
       assert time.monotonic()<deadline,'Owner readiness timeout';time.sleep(.1)
      if owner:assert 'owner_http=1 polled_tcp=1 core_lock=0 loopback=0 cpl=0 mm=none'in text,'Wrong owner image'
      assert 'L1_RM_CONTEXT cpl=0 mm=none'in text,'GPU context boundary mismatch'
      vm.verify();save(run/'start.json',dict(base=base,qemu_pids=[vm.pid,*map(int,vm.record['vhost_threads'])],launcher=str(run/'guest/launcher.json')))
      work_deadline=time.monotonic()+180;log_bytes=(run/'guest/eval-boot.log').stat().st_size
      while client.poll()is None:
       assert vm.poll()is None,'Guest exited during workload'
       assert time.monotonic()<work_deadline,'M1 workload deadline exceeded'
       size=(run/'guest/eval-boot.log').stat().st_size
       if size!=log_bytes:
        log_bytes=size;assert 'Kernel panic'not in (run/'guest/eval-boot.log').read_text(errors='replace')[-8192:],'Kernel panic during workload'
       time.sleep(.1)
      data=json.loads((run/'done.json').read_text());result['variants'].append(dict(mode=mode,**data));save(job/'progress.json',result)
      assert client.returncode==0 and data['pass_'],data.get('error')
   client=None
  assert len({v['gate_tokens']for v in result['variants']})==1
  result.update(pass_=True,precision='BF16',boundary='Diagnostic Qwen3-0.6B captured kernels; shared 8P/32GiB tap/vhost; warm complete text HTTP/SSE TCP including in-guest tokenizer and detokenizer; cold restore excluded')
 except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
 finally:
  if client is not None and client.poll()is None:
   client.terminate()
   try:client.wait(timeout=10)
   except subprocess.TimeoutExpired:client.kill();client.wait()
  save(job/'done.json',result)
 return 0 if result['pass_']else 1
def submit(args):
 job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
 with Path('/workspaces/serve/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(exist_ok=False);source=job/'source';source.mkdir()
  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE)
  subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  shutil.copyfile('/workspaces/serve/loadgen/loadgen',job/'loadgen');(job/'loadgen').chmod(0o755)
  if not args.source_oracle and not args.closed_only:shutil.copyfile(args.reference_corpus or '/workspaces/serve/async-owner-pair-r1/reference-corpus.jsonl',job/'reference-corpus.jsonl')
  save(job/'open-config.json',dict(engine='modelos',protocol='sglang',model='perf',shape=args.open_shape,rate=32,duration_s=5,seed=20261105,corpus=str(job/'reference-corpus.jsonl'),diagnostic=True,reference_scope='input-selected original-worker batched text; closed-only capability diagnostic'if args.closed_only else'input-selected original-worker vectors, repeated; not the final unique-prompt sweep'if args.reference_corpus or args.source_oracle else'frozen ShareGPT diagnostic corpus'))
  if not args.source_oracle and not args.closed_only:prepare_corpus(job)
  shapes=[list(map(int,s.split('/')))for s in args.closed_shapes]if args.closed_shapes else None
  if shapes:assert all(len(s)==3 and min(s)>0 for s in shapes)
  if args.probe_logits is not None:assert args.binding_probe and 0<args.probe_logits<(1<<64)-(1<<32),'Logits VA requires the opt-in binding diagnostic'
  if args.probe_words:assert args.binding_probe and len(args.probe_words)<=16 and all(0<x<(1<<64)-4 and x%4==0 for x in args.probe_words),'GPU word reads require the bounded binding diagnostic'
  assert args.prefix_tokens==0 or(args.prefix_tokens in[128,1024]and shapes and[(512 if args.prefix_tokens==128 else 1088),128,1]in shapes),'Prefix diagnostic needs its independently qualified complete B1 suffix shape'
  assert 0<=args.prefill_gap_us<=10000,'Diagnostic prefill gap must be bounded'
  if args.text_reference:
   assert not args.source_oracle,'Choose an existing independent reference or acquire one'
   shutil.copyfile(args.text_reference,job/'text-reference.json')
  if args.source_oracle:
   if args.source_oracle_profile=='chunk-b1':assert shapes==[[128,128,1],[512,128,1]],'B1 chunk oracle shape mismatch'
   else:assert args.closed_only and shapes and all(s in[[128,128,24],[128,128,48]]for s in shapes),'B24/B48 oracle needs its closed-only shape gate'
   oracle_module().prepare(job,args.source_oracle_profile)
  save(job/'config.json',dict(threaded=str(args.control.resolve()),owner=str(args.image.resolve()),revision=revision,closed_shapes=shapes,source_oracle=args.source_oracle,closed_only=args.closed_only,text_reference=str(job/'text-reference.json')if args.text_reference else None,bar_output=args.bar_output,binding_probe=args.binding_probe,probe_logits=args.probe_logits,probe_words=args.probe_words,prefill_gap_us=args.prefill_gap_us,prefix_tokens=args.prefix_tokens))
  with(job/'job.log').open('w')as log:child=subprocess.Popen([PYTHON,str(source/'serve/eval/owner.py'),'run',str(job)],cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
 q=sub.add_parser('submit');q.add_argument('--image',type=Path,required=True);q.add_argument('--control',type=Path,default=Path('/workspaces/serve/m1-gpu-step-r1/image'));q.add_argument('--output',type=Path,required=True)
 q.add_argument('--open-shape',choices=['128/128','mixed'],default='128/128')
 q.add_argument('--closed-shapes',nargs='+',help='Input/output/batch triples for a capability-limited M1 diagnostic')
 q.add_argument('--reference-corpus',type=Path,help='Input-selected source-worker diagnostic vectors; recorded as repeated, not a final sweep')
 q.add_argument('--text-reference',type=Path,help='Reuse independent full worker token/text vectors without rewriting either image')
 q.add_argument('--source-oracle',action='store_true',help='Acquire complete original-worker vectors for the selected capability profile')
 q.add_argument('--source-oracle-profile',choices=['chunk-b1','buckets-24-48'],default='chunk-b1')
 q.add_argument('--prefix-tokens',type=int,default=0,help='Diagnostic: reserve and gate a generic immutable KV bank using captured suffix frames')
 q.add_argument('--closed-only',action='store_true',help='Partial bucket capability gate; no unsupported B1 idle/cancel or open-loop workload')
 q.add_argument('--bar-output',action='store_true',help='Diagnostic only: existing device-output BAR readback, same captured GPU programs and token gate')
 q.add_argument('--binding-probe',action='store_true',help='Diagnostic only: first-prefill input readback before publication and after all fences')
 q.add_argument('--probe-logits',type=lambda value:int(value,0),metavar='GPU_VA',help='Diagnostic only: source-qualified FP32 logits tensor, inspect returned argmax words')
 q.add_argument('--probe-words',type=lambda value:int(value,0),nargs='+',metavar='GPU_VA',help='Diagnostic only: at most 16 source-qualified GPU words after the first prefill fence')
 q.add_argument('--prefill-gap-us',type=int,default=0,help='Diagnostic only: bounded gap at the observed model-to-sampler boundary; never a replacement fence')
 q=sub.add_parser('run');q.add_argument('job',type=Path);args=p.parse_args()
 if args.action=='run':raise SystemExit(execute(args.job))
 try:submit(args)
 except BaseException as error:
  if args.output.is_dir():save(args.output/'done.json',dict(pass_=False,stage='prepare',error=repr(error)))
  raise
