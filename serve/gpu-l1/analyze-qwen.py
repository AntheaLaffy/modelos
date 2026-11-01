#!/usr/bin/env python3
"""Independently compare every logged GPU token with the existing CPU golden."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'));p.add_argument('--result',type=Path);p.add_argument('--log',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 report=a.repo/'docs/gpu-serve';result=a.result or report/'l1-qwen-result.json';log=a.log or report/'l1-qwen.log';out=a.output or report/'l1-qwen-checked.json'
 manifest=json.loads(result.read_text());text=log.read_text();golden=a.repo/'docs/minimal-serve/reference.json';reference=json.loads(golden.read_text());cases=[]
 pattern=r'\[\s*([0-9.]+)\]\s+L1_QWEN_TOKEN case=(\d+) index=(\d+) got=(\d+) expected=(\d+)'
 parsed=[(float(t),int(c),int(i),int(g),int(e)) for t,c,i,g,e in re.findall(pattern,text)]
 assert len(parsed)==320,f'expected 320 token records, got {len(parsed)}'
 for case,ref in enumerate(reference['cases']):
  actual=[x for x in parsed if x[1]==case];assert [x[2] for x in actual]==list(range(64))
  assert [x[3] for x in actual]==ref['output_ids'],f'GPU tokens differ from CPU case {case}'
  assert all(x[3]==x[4] for x in actual)
  elapsed=actual[-1][0]-actual[0][0]
  cases.append({'case':case,'input_tokens':len(ref['input_ids']),'new_tokens':64,'match':True,'output_ids':[x[3] for x in actual],
                'first_output_kernel_seconds':actual[0][0],'last_output_kernel_seconds':actual[-1][0],
                'functional_decode_tokens_per_second_excluding_prefill':63/elapsed})
 finish=re.search(r'L1_QWEN_FINISH status=0x0 release=1 matched=320 steps=(\d+) elapsed_ns=(\d+)',text);assert finish
 assert manifest['pass'] and manifest['qwen_pass'] and manifest['qemu_exit']==0
 assert manifest['after']['0000:02:00.0']['vendor']=='0x10de'
 assert 'L1_RM_FREE status=0x00000000' in text and 'L1_RM_CONTEXT cpl=0 mm=none' in text
 assert '-initrd' not in manifest['command']
 assert 'MODELOS_PRIVILEGE cpl=0' in text and 'pid1_mm=none' in text
 config=Path('/workspaces/logs/gpu-serve/qwen-kernel.config')
 cfg=config.read_text()
 for option in ('MODELOS_KERNEL_ONLY','MODELOS_L1','MODELOS_L1_QWEN'):
  assert f'CONFIG_{option}=y' in cfg
 for option in ('BLK_DEV_INITRD','BINFMT_ELF','MULTIUSER'):
  assert f'# CONFIG_{option} is not set' in cfg
 gpu_image=Path('/workspaces/logs/gpu-serve/qwen-compiled-image.json')
 d={'pass':True,'classification':f'functional equivalence, {manifest.get("streams",1)} persistent CTA streams; not a performance claim',
    'config_sha256':sha(config),'reference_sha256':sha(golden),'console_sha256':sha(log),'runner_manifest_sha256':sha(result),
    'weights_sha256':sha('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin'),
    'gpu_image':json.loads(gpu_image.read_text()) if gpu_image.exists() else None,
    'gpu_steps':int(finish[1]),'inference_seconds_including_prefill':int(finish[2])/1e9,
    'cases':cases,'persistent_launches':1,'release_semaphore':1,'rm_client_free_status':0,
    'kernel_only':True,'guest_mib':manifest.get('guest_mib',8192),'vcpus':manifest.get('vcpus',4),'source_note':'Pinned public source commits are documented in l1.md; raw run archive is in the runner manifest.'}
 if manifest.get('streams',1)>1:
  intervals=[dict(slot=int(n),sm=int(sm),start=int(st),end=int(en)) for n,sm,st,en in re.findall(r'L1_QWEN_GPU_INTERVAL slot=(\d+) sm=(\d+) start=(\d+) end=(\d+)',text)]
  assert len(intervals)==manifest['streams'] and len({x['slot'] for x in intervals})==len(intervals)
  overlap=min(x['end'] for x in intervals)-max(x['start'] for x in intervals);assert overlap>0
  assert f'L1_QWEN_CONCURRENT_PASS streams={manifest["streams"]} peak={manifest["streams"]}' in text
  assert len(re.findall(r'L1_QWEN_CASE_PASS .*request_echo=\d+ canaries=32',text))==5
  d['concurrency']={'streams':manifest['streams'],'gpu_intervals':intervals,'overlap_ns':overlap,'distinct_state_arenas':manifest['streams'],'checked_canary_words_per_request':32,'request_id_echo':True}
 if d['gpu_image']:d['gpu_image'].pop('payloads',None)
 out.write_text(json.dumps(d,indent=2)+'\n');print('L1_QWEN_INDEPENDENT_CHECK_PASS cases=5 tokens=320 steps='+str(d['gpu_steps']))
if __name__=='__main__':main()