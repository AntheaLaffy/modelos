#!/usr/bin/env python3
"""Read-only strict-token eligibility of the qualified DPS static engine.

This consumes its published binary/source; it neither tunes DPS nor replaces
its owner's native port. A failing quality gate has no eligible rate.
"""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/workspaces/repository');D=R/'docs/gpu-serve';B=Path('/workspaces/build/gpu-serve/throughput/dps-static-control')
p=argparse.ArgumentParser();p.add_argument('action',choices=['build','guest','precision','analyze','precision-analyze']);p.add_argument('--out',type=Path,default=B);p.add_argument('--name',default='l1-throughput-dps-static-inputs');p.add_argument('--qualification',type=Path,default=R/'docs/megakernel/optimization/static/result.json');p.add_argument('--candidate-source',type=Path);p.add_argument('--guest-action',choices=['guest','precision'],default='guest');a=p.parse_args();B=a.out
assert re.fullmatch(r'[A-Za-z0-9_-]+',a.name)
sha=lambda f:hashlib.file_digest(Path(f).open('rb'),'sha256').hexdigest()
if a.action=='build':
 B.mkdir(parents=True,exist_ok=False)
 qualified=json.loads(a.qualification.read_text());source=Path(qualified['config']['source']);extension=next((source/'cuda').glob('qwen_dps_C*.so'))
 assert qualified['qualified'] and qualified['config']['sched']=='static'
 assert sha(source/'cuda/qwen_dps_megakernel.cu')==qualified['kernel_source_sha256']
 assert sha(extension)==qualified['extension_sha256']
 if a.candidate_source:
  parent=qualified;source=a.candidate_source;extension=next((source/'cuda').glob('qwen_dps_C*.so'))
  qualified={'qualified':False,'parent_qualification':parent,'config':dict(parent['config'],source=str(source)), 'kernel_source_sha256':sha(source/'cuda/qwen_dps_megakernel.cu'),'extension_sha256':sha(extension),'scope':'unqualified candidate until this full input gate passes'}
 gold=json.loads((R/'docs/minimal-serve/reference.json').read_text());gold['cases']+=json.loads((D/'l1-throughput-reference.json').read_text())['cases'];assert len(gold['cases'])==53
 (B/'golden.json').write_text(json.dumps(gold,indent=2)+'\n');(B/'qualified.json').write_text(json.dumps(qualified,indent=2)+'\n')
 sources={str(f):sha(f) for f in source.rglob('*') if f.suffix in ('.py','.cpp','.cu','.cuh','.h','.so') and f.is_file() and 'build' not in f.parts}
 (B/'source-hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
 init=B/'root';(init/'bin').mkdir(parents=True);base=Path('/workspaces/build/perf/init-root')
 shutil.copyfile(base/'bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
 for name in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:(init/'bin'/name).symlink_to('busybox')
 for name in ['netfs','9pnet','9pnet_virtio','9p','drm','nvidia','nvidia-uvm']:shutil.copyfile(base/(name+'.ko'),init/(name+'.ko'))
 for name in ['dev','proc','sys','sysroot']:(init/name).mkdir()
 script=(R/'serve/gpu-l1/throughput/thin-init.sh').read_text()
 for module in ['drm','nvidia','nvidia-uvm']:script=script.replace('/sysroot/'+module+'.ko','/'+module+'.ko')
 script=script[:script.index('if [ "${L1_NO_RECORD')]+'''chroot /sysroot /usr/bin/env HOME=/tmp/l1-static-control PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false LD_LIBRARY_PATH=/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:/usr/lib /workspaces/venvs/perf-vllm/bin/python '''+str(B/'mature-eligibility.py')+' '+a.guest_action+' --out '+str(B)+'''
status=$?
echo L1_REFERENCE_EXIT=$status
poweroff -f
'''
 (init/'init').write_text(script);(init/'init').chmod(0o755)
 subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(B/'init.cpio.gz')],check=True)
 shutil.copyfile(__file__,B/'mature-eligibility.py')
 files=['golden.json','qualified.json','source-hashes.json','mature-eligibility.py','root/init','init.cpio.gz'];(B/'SHA256SUMS').write_text(''.join(sha(B/n)+'  '+str(B/n)+'\n' for n in files))
 print(B)
elif a.action=='guest':
 import torch
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 qualified=json.loads((B/'qualified.json').read_text());sources=json.loads((B/'source-hashes.json').read_text())
 for f,h in sources.items():assert sha(f)==h
 sys.path.insert(0,qualified['config']['source']);from qwen_dps import DpsDecoder,load_weights
 weights,tokenizer,hf=load_weights('/workspaces/models/qwen3-0.6b/hf');decoder=DpsDecoder(weights,tokenizer,sched='static');del hf;torch.cuda.empty_cache()
 assert sha(decoder.ext.__file__)==qualified['extension_sha256']
 result={'scope':'stock immutable DPS static strict CPU-FP32 actual-serving-input gate; not throughput or native acceptance','extension_sha256':sha(decoder.ext.__file__),'kernel_source_sha256':qualified['kernel_source_sha256'],'runtime':decoder.info(),'max_seq_allocated':decoder.k_cache.shape[-2],'torch':torch.__version__,'cases':[]}
 gold=json.loads((B/'golden.json').read_text())['cases']
 with torch.inference_mode():
  for i,case in enumerate(gold):
   assert len(case['input_ids'])+len(case['output_ids'])<=result['max_seq_allocated']
   begin=time.perf_counter();actual=decoder.generate_ids(case['input_ids'],len(case['output_ids']));elapsed=time.perf_counter()-begin
   result['cases'].append({'case':i,'input_ids':case['input_ids'],'expected':case['output_ids'],'actual':actual,'equal':actual==case['output_ids'],'diagnostic_elapsed_seconds':elapsed,'launch':list(decoder.last_launch)})
   print('DPS_STATIC_INPUT case='+str(i)+' equal='+str(result['cases'][-1]['equal']),flush=True)
 for f,h in sources.items():assert sha(f)==h
 result['qualified']=all(c['equal'] for c in result['cases']);result['eligible_rate']=None
 print('DPS_STATIC_INPUT_RESULT '+json.dumps(result),flush=True)
 print('DPS_STATIC_INPUT_DONE cases=53 qualified='+str(int(result['qualified'])),flush=True)
 raise SystemExit(0 if result['qualified'] else 2)
elif a.action=='precision':
 import torch,gc
 from transformers import AutoModelForCausalLM
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 witnesses=[(11,10),(15,0),(20,30)];gold=json.loads((B/'golden.json').read_text())['cases'];rows=[]
 def top(logits,expected,got):
  values,ids=logits.float().topk(8);return {'argmax':int(ids[0]),'top_ids':ids.tolist(),'top_logits':values.tolist(),'expected_logit':float(logits[expected]),'dps_logit':float(logits[got])}
 for dtype in (torch.float32,torch.float16,torch.bfloat16):
  model=AutoModelForCausalLM.from_pretrained('/workspaces/models/qwen3-0.6b/hf',dtype=dtype,attn_implementation='eager',local_files_only=True).cuda().eval()
  with torch.inference_mode():
   head=model.lm_head.weight.float()
   for cid,index in witnesses:
    c=gold[cid];prefix=c['input_ids']+c['output_ids'][:index];expected=c['output_ids'][index];got={11:1,15:69,20:9120}[cid]
    output=model(input_ids=torch.tensor([prefix],device='cuda'),use_cache=False,output_hidden_states=True,logits_to_keep=1)
    logits=output.logits[0,-1];hidden=output.hidden_states[-1][0,-1];unrounded=torch.nn.functional.linear(hidden.float(),head)
    rows.append({'dtype':str(dtype),'case':cid,'output_index':index,'prefix_length':len(prefix),'prefix_sha256':hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),'expected_id':expected,'dps_id':got,'original_logits':top(logits,expected,got),'fp32_head_same_hidden':top(unrounded,expected,got)})
    print('DPS_PRECISION_ROW '+json.dumps(rows[-1]),flush=True)
    del output,logits,hidden,unrounded
  del head,model;gc.collect();torch.cuda.empty_cache()
 print('DPS_PRECISION_RESULT '+json.dumps({'rows':rows,'tf32':False,'attention':'eager for every dtype','scope':'identical teacher-forced prefix; independent HF precision/last-head control, not DPS hidden-state or performance attribution'}),flush=True)
 print('DPS_PRECISION_DONE rows=9',flush=True)
elif a.action=='precision-analyze':
 stem=D/a.name;receipt=json.loads(Path(str(stem)+'-result.json').read_text());log=Path(str(stem)+'-boot.log').read_text();raw=json.loads(re.search(r'DPS_PRECISION_RESULT (\{[^\n]+\})',log)[1]);assert receipt['reference_pass'] and receipt['qemu_exit']==0 and not receipt['needs_host_reboot'] and len(raw['rows'])==9
 assert all(v['vendor']=='0x10de' for k,v in receipt['after'].items() if k.startswith('0000:02:00.'))
 gold=json.loads((B/'golden.json').read_text())['cases']
 for r in raw['rows']:
  c=gold[r['case']];assert r['expected_id']==c['output_ids'][r['output_index']]
  prefix=c['input_ids']+c['output_ids'][:r['output_index']];assert r['prefix_sha256']==hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
 result={'execution_complete':True,'rows':raw['rows'],'scope':raw['scope'],'tf32':False,'attention':'eager','eligible_rate':None};Path(str(stem)+'-checked.json').write_text(json.dumps(result,indent=2)+'\n')
 print([(r['dtype'],r['case'],r['expected_id'],r['original_logits']['argmax'],r['fp32_head_same_hidden']['argmax']) for r in raw['rows']])
else:
 stem=D/a.name;receipt=json.loads(Path(str(stem)+'-result.json').read_text());log=Path(str(stem)+'-boot.log').read_text();raw=json.loads(re.search(r'DPS_STATIC_INPUT_RESULT (\{[^\n]+\})',log)[1]);gold=json.loads((B/'golden.json').read_text())['cases'];qualified=json.loads((B/'qualified.json').read_text())
 assert receipt['qemu_exit']==0 and not receipt['needs_host_reboot'] and not receipt['recording']
 assert all(v['vendor']=='0x10de' for k,v in receipt['after'].items() if k.startswith('0000:02:00.'))
 assert raw['extension_sha256']==qualified['extension_sha256'] and raw['kernel_source_sha256']==qualified['kernel_source_sha256'] and len(raw['cases'])==len(gold)==53
 failures=[];matched=0
 for c,g in zip(raw['cases'],gold):
  assert c['input_ids']==g['input_ids'] and c['expected']==g['output_ids']
  equal=c['actual']==g['output_ids'];assert c['equal']==equal
  matched+=sum(x==y for x,y in zip(c['actual'],g['output_ids']))
  if not equal:
   index=next((i for i,(x,y) in enumerate(zip(c['actual'],g['output_ids'])) if x!=y),min(len(c['actual']),len(g['output_ids'])))
   failures.append({'case':c['case'],'shape':[len(g['input_ids']),len(g['output_ids'])],'first_index':index,'got':c['actual'][index] if index<len(c['actual']) else None,'expected':g['output_ids'][index] if index<len(g['output_ids']) else None})
 assert raw['qualified']==(not failures) and receipt['reference_pass']==raw['qualified']
 result={'execution_complete':True,'qualified':not failures,'cases':53,'complete_equal_cases':53-len(failures),'matching_positions':matched,'expected_positions':sum(len(g['output_ids']) for g in gold),'first_mismatches':failures,'eligible_rate':None,'extension_sha256':raw['extension_sha256'],'kernel_source_sha256':raw['kernel_source_sha256'],'source_files_sha256':json.loads((B/'source-hashes.json').read_text()),'raw':raw,'scope':'no changes to source, extension, engine or precision; broad eligibility only; unmatched rates excluded'}
 Path(str(stem)+'-checked.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['execution_complete','qualified','complete_equal_cases','matching_positions','expected_positions','first_mismatches']},indent=2))
