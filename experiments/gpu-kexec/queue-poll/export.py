#!/usr/bin/env python3
"""Archive original completed-matrix bytes and the interrupted observer attempt."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys
r=Path(__file__).resolve().parents[3];w=Path('/workspaces/kexec/queue-poll');d=r/'serve/gpu-kexec/experiments/queue-poll'
with (w/'recomputed-summary.json').open('w')as f:subprocess.run([sys.executable,str(Path(__file__).with_name('analyze.py')),str(w/'matrix')],stdout=f,check=True)
assert (w/'summary.json').read_bytes()==(w/'recomputed-summary.json').read_bytes()
shutil.copyfile(w/'summary.json',d/'summary.json')
for group in ['matrix','pre-repair-matrix']:
 for src in sorted((w/group).iterdir()):
  if not src.is_dir():continue
  target=d/group/src.name;target.mkdir(parents=True,exist_ok=True)
  for name in ['boot.log','client.json','result.json','timing.bin','requests.bin']:
   p=src/name;assert p.is_file(),p;shutil.copyfile(p,target/name)
for name in ['build.json','build-pre-repair.json','build.log','build-kmsg.log','compiler.log','run-order.json','matrix.log','matrix-pre-repair.log','observer-no-gpu.log','observer-no-gpu.json','leader.patch']:
 shutil.copyfile(w/name,d/name)
art=d/'artifacts';art.mkdir(exist_ok=True)
shutil.copyfile(w/'leader.cubin',art/'leader.cubin')
shutil.copyfile(Path('/workspaces/kexec/continuation/continuation.cubin'),art/'original.cubin')
headers={}
for name in ['dps_arch.cuh','dps_scheduler.cuh','qwen-gpu.h']:
 headers[str(w/name)]=hashlib.sha256((w/name).read_bytes()).hexdigest()
p=Path('/workspaces/megakernel/qwen5090/megakernel_dynamic/cuda/qwen_dps.h');headers[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(d/'header-sha256.json').write_text(json.dumps(headers,indent=2)+'\n')
inputs=json.loads((w/'build.json').read_text())['unchanged_inputs']
for key,a in inputs.items():
 p=Path(a['path']);assert p.is_file() and p.stat().st_size==a['bytes'],key
 assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256'],key
(d/'input-recheck.json').write_text(json.dumps(dict(status='all seven original input hashes and lengths still match',artifacts=inputs),indent=2)+'\n')
version=subprocess.check_output(['/workspaces/build/perf/cuda/nvidia/cu13/bin/nvcc','--version'],text=True)
(d/'toolchain.txt').write_text(version)
raw={}
for group in ['matrix','pre-repair-matrix','artifacts']:
 for p in sorted((d/group).rglob('*')):
  if p.is_file():raw[str(p.relative_to(d))]=hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['build.json','build-pre-repair.json','build.log','build-kmsg.log','compiler.log','run-order.json','matrix.log','matrix-pre-repair.log','observer-no-gpu.log','observer-no-gpu.json','leader.patch','header-sha256.json','input-recheck.json','toolchain.txt']:
 raw[name]=hashlib.sha256((d/name).read_bytes()).hexdigest()
(d/'raw-sha256.json').write_text(json.dumps(raw,indent=2)+'\n')
print('exported original raw files:',len(raw))
