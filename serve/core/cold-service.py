#!/usr/bin/env python3
"""Guest-side stock SGLang start/restart; no patched kernels or sitecustomize."""
import argparse,ctypes,importlib.metadata,json,mmap,os,platform,signal,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('control',type=Path);p.add_argument('--system',choices=['sglang','linux-core'],default='sglang');p.add_argument('--profile',choices=['eager','graph-b1'],default='eager');a=p.parse_args()
cache=Path('/workspaces/build/core-cold/cache');cache.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PATH='/workspaces/venvs/perf-sglang/bin:/workspaces/build/perf/cuda/nvidia/cu13/bin:/usr/bin:/bin',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',MAX_JOBS='4',HOME=str(cache/'home'),HF_HOME=str(cache/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),TRITON_CACHE_DIR=str(cache/'triton'))
for key in ['PYTHONPATH','ENGINE_MM','LD_PRELOAD']:env.pop(key,None)
model=Path('/workspaces/models/qwen3-0.6b/hf')
start=time.monotonic()
files=list(model.glob('*.safetensors')) if a.system=='sglang' else [Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')]
assert files,'no checkpoint files found'
for f in files:
 with f.open('rb')as stream:
  while stream.read(16<<20):pass
print('COLD_PAGECACHE_READY',json.dumps(dict(guest_time=time.monotonic(),read_seconds=time.monotonic()-start)),flush=True)
command=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--host','0.0.0.0','--port','7373','--dtype','bfloat16','--context-length','2048','--mem-fraction-static','0.35','--max-running-requests','8','--max-total-tokens','16384','--chunked-prefill-size','2048','--attention-backend','triton','--skip-tokenizer-init','--skip-server-warmup']
if a.profile=='eager':command+=['--disable-cuda-graph']
else:command+=['--cuda-graph-bs-decode','1','--disable-prefill-cuda-graph']
if a.system=='linux-core':command=['/usr/bin/taskset','-c','0','/workspaces/build/core-linux-control/server']
(a.control/'command.json').write_text(json.dumps(command)+'\n')
def residency(path):
 with path.open('rb')as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)as mapping:
  pages=(len(mapping)+4095)//4096;vec=(ctypes.c_ubyte*pages)()
  address=ctypes.addressof(ctypes.c_char.from_buffer(mapping))
  if ctypes.CDLL(None,use_errno=True).mincore(ctypes.c_void_p(address),ctypes.c_size_t(len(mapping)),vec):raise OSError(ctypes.get_errno(),'mincore')
  return dict(file=str(path),pages=pages,resident=sum(v&1 for v in vec))
metadata={'kernel':platform.release(),'driver':Path('/proc/driver/nvidia/version').read_text(),'sglang':importlib.metadata.version('sglang'),'torch':importlib.metadata.version('torch')}
(a.control/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
# Cached files and compiler caches remain; each stage creates a fresh process
# group/context. Drained one-token requests allow immediate planned termination.
for stage in range(2):
 cached=[residency(f)for f in files];assert all(r['resident']==r['pages']for r in cached),'weights not fully cached'
 (a.control/f'residency-{stage}.json').write_text(json.dumps(cached)+'\n')
 with (a.control/f'server-{stage}.log').open('w')as log:
  server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  print('COLD_SPAWN',json.dumps(dict(stage=stage,pid=server.pid,guest_time=time.monotonic())),flush=True)
  try:
   while not (a.control/f'done-{stage}').exists():
    if server.poll()is not None:raise RuntimeError('SGLang startup failed: '+str(a.control/f'server-{stage}.log'))
    time.sleep(.01)
  finally:
   if server.poll()is None:os.killpg(server.pid,signal.SIGKILL)
   server.wait()
  print('COLD_STOP',json.dumps(dict(stage=stage,guest_time=time.monotonic())),flush=True)
print('COLD_SERVICE_PASS',flush=True)
