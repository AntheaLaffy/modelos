"""Fresh process/context restarts inside one stock-Linux guest."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
job=Path(sys.argv[1]);run=Path(sys.argv[2]);system=sys.argv[3]
config=json.loads((job/'job.json').read_text());source=job/'source/serve';python='/workspaces/venvs/perf-sglang/bin/python'
os.sched_setaffinity(0,{3})
def stop_tree(process):
 children={}
 for path in Path('/proc').iterdir():
  if not path.name.isdigit():continue
  try:parent=int((path/'stat').read_text().rsplit(')',1)[1].split()[1]);children.setdefault(parent,[]).append(int(path.name))
  except (OSError,ValueError):pass
 def kill(pid):
  for child in children.get(pid,[]):kill(child)
  try:os.kill(pid,signal.SIGKILL)
  except ProcessLookupError:pass
 kill(process.pid);process.wait(timeout=30)
for stage in range(2):
 root=run/f'stage-{stage}';root.mkdir();(root/'home').mkdir();(root/'tmp').mkdir()
 env=dict(os.environ,TMPDIR=str(root/'tmp'),HOME=str(root/'home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MAX_JOBS='4',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin',LD_LIBRARY_PATH='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib',TRITON_CACHE_DIR='/workspaces/serve/stock-text-r3/triton',TORCHINDUCTOR_CACHE_DIR='/workspaces/serve/stock-text-r3/inductor')
 env.pop('PYTHONPATH',None);env.pop('LD_PRELOAD',None)
 if system=='linux':
  env.update(MODELOS_FAMILY_CONFIG=str(job/'config'),MODELOS_FAMILY_REFERENCE=config['reference_cache'],MODELOS_IMAGE_RECORDER=str(job/'cold-observer.so'),MODELOS_COLD_HOOK=str(source/'gpu-l1/production/cold-hook.py'))
  command=[python,str(source/'gpu-l1/generic/capture.py'),str(root)]
 else:
  hooks=root/'hooks';hooks.mkdir();(hooks/'sitecustomize.py').write_text('import runpy\nrunpy.run_path(%r)\n'%str(source/'gpu-l1/production/cold-hook.py'));env['PYTHONPATH']=str(hooks)
  command=[python,'-m','sglang.launch_server','--model-path','/workspaces/models/qwen3-0.6b/hf','--served-model-name','perf','--host','0.0.0.0','--port','8000','--dtype','bfloat16','--context-length','8192','--mem-fraction-static','.85','--max-running-requests','128','--max-total-tokens','65536','--chunked-prefill-size','8192','--attention-backend','triton','--cuda-graph-bs-decode','1','2','4','8','16','32','64','--cuda-graph-backend-prefill','disabled','--enable-tokenizer-batch-encode','--skip-server-warmup']
 def unpin():os.sched_setaffinity(0,{0,1,2,3})
 with(root/('launcher.log'if system=='linux'else'server.log')).open('w')as log:
  process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=unpin)
  print('COLD_SPAWN',json.dumps(dict(stage=stage,ns=time.monotonic_ns())),flush=True)
  try:
   deadline=time.monotonic()+300
   while True:
    assert process.poll()is None,'Cold factory exited'
    if system=='linux'and(root/'linux-ready.json').exists()and not(root/'linux-start.json').exists():(root/'linux-start.json').write_text(json.dumps(dict(library=str(job/'library/libmodelos-linux.so'),bind_live=True)))
    text=(root/'server.log').read_text(errors='replace')if(root/'server.log').exists()else''
    ready=('SERVE_READY port=7373'in text and'TEXT_GATEWAY_READY port=8001'in text)if system=='linux'else'The server is fired up and ready to roll!'in text
    if ready:break
    if(root/'linux-stopped.json').exists():raise RuntimeError((root/'linux-stopped.json').read_text())
    assert time.monotonic()<deadline,'Cold service readiness timeout';time.sleep(.02)
   print('COLD_READY',json.dumps(dict(stage=stage,ns=time.monotonic_ns())),flush=True);(run/f'ready-{stage}').touch()
   while not(run/f'done-{stage}').exists():
    assert process.poll()is None,'Cold service exited before token';time.sleep(.01)
  finally:
   if process.poll()is None:stop_tree(process)
   else:process.wait()
  print('COLD_STOPPED',json.dumps(dict(stage=stage,ns=time.monotonic_ns())),flush=True)
print('COLD_GUEST_PASS',flush=True)
