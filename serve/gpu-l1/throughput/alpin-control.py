#!/usr/bin/env python3
"""Read-only actual-input qualification of the existing FP32 AlpinDale port."""
import argparse,hashlib,importlib.util,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/workspaces/repository');D=R/'docs/gpu-serve'
p=argparse.ArgumentParser();p.add_argument('action',choices=['build','guest','analyze']);p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/throughput/alpin-fp32-control'));p.add_argument('--name',default='l1-throughput-alpin-fp32-inputs');a=p.parse_args();B=a.out
assert re.fullmatch(r'[A-Za-z0-9_-]+',a.name)
sha=lambda f:hashlib.file_digest(Path(f).open('rb'),'sha256').hexdigest()
if a.action=='build':
 B.mkdir(parents=True,exist_ok=False)
 source=Path('/workspaces/megakernel/qwen-fp32');extension=Path('/workspaces/megakernel/torch-extensions-fp32/qwen_megakernel_C/qwen_megakernel_C.so')
 producer=json.loads((R/'docs/megakernel/results/qwen-fp32/correctness.json').read_text());assert producer['all_equal_fp32'] and producer['all_equal_hf_fp32'] and producer['activation_fp32']
 gold=json.loads((R/'docs/minimal-serve/reference.json').read_text());gold['cases']+=json.loads((D/'l1-throughput-reference.json').read_text())['cases'];assert len(gold['cases'])==53
 (B/'golden.json').write_text(json.dumps(gold,indent=2)+'\n')
 files={str(f):sha(f) for f in source.rglob('*') if f.is_file() and f.suffix in ('.py','.cu','.cpp','.cuh','.h')};files[str(extension)]=sha(extension)
 (B/'provenance.json').write_text(json.dumps({'source':str(source),'extension':str(extension),'files':files,'producer':producer,'precision':'BF16 weights, FP32 hidden/KV/RoPE; padded argmax and barrier fix already qualified by producer','scope':'unchanged engine, actual-input qualification only; no eligible throughput yet'},indent=2)+'\n')
 init=B/'root';(init/'bin').mkdir(parents=True);base=Path('/workspaces/build/perf/init-root')
 shutil.copyfile(base/'bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
 for n in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:(init/'bin'/n).symlink_to('busybox')
 for n in ['netfs','9pnet','9pnet_virtio','9p','drm','nvidia','nvidia-uvm']:shutil.copyfile(base/(n+'.ko'),init/(n+'.ko'))
 for n in ['dev','proc','sys','sysroot']:(init/n).mkdir()
 script=(R/'serve/gpu-l1/throughput/thin-init.sh').read_text()
 for n in ['drm','nvidia','nvidia-uvm']:script=script.replace('/sysroot/'+n+'.ko','/'+n+'.ko')
 script=script[:script.index('if [ "${L1_NO_RECORD')]+'''chroot /sysroot /usr/bin/env HOME=/tmp/l1-alpin-control PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false LD_LIBRARY_PATH=/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:/usr/lib /workspaces/venvs/perf-vllm/bin/python '''+str(B/'alpin-control.py')+' guest --out '+str(B)+'''
status=$?
echo L1_REFERENCE_EXIT=$status
poweroff -f
'''
 (init/'init').write_text(script);(init/'init').chmod(0o755);shutil.copyfile(__file__,B/'alpin-control.py')
 subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(B/'init.cpio.gz')],check=True)
 names=['golden.json','provenance.json','root/init','alpin-control.py','init.cpio.gz'];(B/'SHA256SUMS').write_text(''.join(sha(B/n)+'  '+str(B/n)+'\n' for n in names));print(B)
elif a.action=='guest':
 import torch
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 provenance=json.loads((B/'provenance.json').read_text());source=Path(provenance['source']);extension=Path(provenance['extension'])
 for f,h in provenance['files'].items():assert sha(f)==h
 # Import the existing extension directly: no JIT build/cache writes to its owner.
 spec=importlib.util.spec_from_file_location('qwen_megakernel_C',extension);ext=importlib.util.module_from_spec(spec);spec.loader.exec_module(ext)
 spec=importlib.util.spec_from_file_location('qwen_megakernel.build',source/'qwen_megakernel/build.py');build=importlib.util.module_from_spec(spec);spec.loader.exec_module(build);build._module=ext;sys.modules['qwen_megakernel.build']=build
 sys.path.insert(0,str(source));from qwen_megakernel.model import Decoder,load_weights
 weights,tokenizer=load_weights('/workspaces/models/qwen3-0.6b/hf',verbose=False);cfg=json.loads(Path('/workspaces/models/qwen3-0.6b/hf/config.json').read_text());freq=1.0/(cfg['rope_theta']**(torch.arange(0,128,2,dtype=torch.float32)/128));angles=torch.outer(torch.arange(2048,dtype=torch.float32),freq)
 weights['cos_table']=angles.cos().repeat(1,2).cuda().contiguous();weights['sin_table']=angles.sin().repeat(1,2).cuda().contiguous()
 decoder=Decoder(weights=weights,tokenizer=tokenizer,verbose=False);decoder._hidden=decoder._hidden.float();decoder._k_cache=decoder._k_cache.float();decoder._v_cache=decoder._v_cache.float()
 result={'extension_sha256':sha(extension),'precision':provenance['precision'],'cases':[],'eligible_rate':None,'scope':'same producer FP32 API; actual-input quality only, no TCP/performance claim'}
 with torch.inference_mode():
  for cid,c in enumerate(json.loads((B/'golden.json').read_text())['cases']):
   begin=time.perf_counter();decoder.reset()
   for token in c['input_ids'][:-1]:decoder.step(token)
   token=c['input_ids'][-1];actual=[]
   for _ in c['output_ids']:token=decoder.step(token);actual.append(token)
   row={'case':cid,'input_ids':c['input_ids'],'expected':c['output_ids'],'actual':actual,'equal':actual==c['output_ids'],'diagnostic_elapsed_seconds':time.perf_counter()-begin};result['cases'].append(row);print('ALPIN_INPUT case='+str(cid)+' equal='+str(row['equal']),flush=True)
 for f,h in provenance['files'].items():assert sha(f)==h
 result['qualified']=all(c['equal'] for c in result['cases']);print('ALPIN_INPUT_RESULT '+json.dumps(result),flush=True);print('ALPIN_INPUT_DONE cases=53 qualified='+str(int(result['qualified'])),flush=True)
 raise SystemExit(0 if result['qualified'] else 2)
else:
 stem=D/a.name;r=json.loads(Path(str(stem)+'-result.json').read_text());log=Path(str(stem)+'-boot.log').read_text();raw=json.loads(re.search(r'ALPIN_INPUT_RESULT (\{[^\n]+\})',log)[1]);gold=json.loads((B/'golden.json').read_text())['cases'];provenance=json.loads((B/'provenance.json').read_text())
 assert r['qemu_exit']==0 and not r['needs_host_reboot'] and not r['recording'];assert r['after']['0000:02:00.0']['vendor']=='0x10de'
 assert raw['extension_sha256']==provenance['files'][provenance['extension']] and len(raw['cases'])==len(gold)==53
 failures=[]
 for row,c in zip(raw['cases'],gold):
  assert row['input_ids']==c['input_ids'] and row['expected']==c['output_ids'] and row['equal']==(row['actual']==c['output_ids'])
  if not row['equal']:
   i=next(i for i,(x,y) in enumerate(zip(row['actual'],c['output_ids'])) if x!=y);failures.append({'case':row['case'],'first_index':i,'got':row['actual'][i],'expected':c['output_ids'][i]})
 assert raw['qualified']==(not failures) and r['reference_pass']==raw['qualified']
 result={'execution_complete':True,'qualified':not failures,'complete_equal_cases':53-len(failures),'expected_positions':sum(len(c['output_ids']) for c in gold),'first_mismatches':failures,'provenance':provenance,'raw':raw,'eligible_rate':None}
 Path(str(stem)+'-checked.json').write_text(json.dumps(result,indent=2)+'\n');print({k:result[k] for k in ['qualified','complete_equal_cases','expected_positions','first_mismatches']})
