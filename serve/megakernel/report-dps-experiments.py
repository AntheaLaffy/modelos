#!/usr/bin/env python3
"""Independently validate and retain the exact-token DPS experiment ledger."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics

repo=Path(__file__).resolve().parents[2]
base=Path('/workspaces/megakernel/optimization')
public=repo/'docs/megakernel/optimization'
short=json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
shape=json.loads((repo/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
rows=[]
defaults={'generic':False,'splits':8,'min_ctas':1,'profile':False,'chunk_divisor':1,'prefill_parallel':False}
axes=['sched','sms','threads','generic','splits','min_ctas','profile','chunk_divisor','prefill_parallel','ring','sstages','cluster']
for config_file in sorted((base/'configs').glob('*.json')):
 cfg=json.loads(config_file.read_text());name=cfg['name']
 guest=base/f'guest-{name}.log'
 if not guest.exists():continue
 text=guest.read_text()
 match=re.search(r'MEGAKERNEL_GUEST_START (\S+)',text)
 if not match:continue
 raw=Path(match[1])
 if not (raw/'manifest.json').exists():continue
 manifest=json.loads((raw/'manifest.json').read_text())
 assert manifest['before']==manifest['after'],name
 assert manifest['after']['0000:02:00.0']['vendor']=='0x10de'
 assert manifest['command'][manifest['command'].index('-m')+1]=='24576'
 assert manifest['command'][manifest['command'].index('-smp')+1]=='4'
 if cfg['parent']:
  parent=json.loads((base/'configs'/f"{cfg['parent']}.json").read_text())
  changes=[key for key in axes if cfg.get(key,defaults.get(key))!=parent.get(key,defaults.get(key))]
  assert changes==[cfg['changed_axis']],(name,changes,cfg['changed_axis'])
 out=public/name;out.mkdir(exist_ok=True)
 for fname in ('manifest.json','console.log'):shutil.copyfile(raw/fname,out/fname)
 shutil.copyfile(config_file,out/'config.json')
 src_patch=base/'sources'/f'{name}.patch'
 if src_patch.exists() and src_patch.stat().st_size:shutil.copyfile(src_patch,out/'source.patch')
 log=base/'sources'/f'{name}-build.log'
 if log.exists():shutil.copyfile(log,out/'build.log')
 row={'name':name,'parent':cfg['parent'],'changed_axis':cfg['changed_axis'],
      'config':cfg,'qualified':False,'eligible_rate':None,'raw_guest':str(raw)}
 result=base/'results'/name/'result.json'
 if result.exists():
  d=json.loads(result.read_text())
  assert len(d['cases'])==5
  equal=[]
  for i,(actual,expected) in enumerate(zip(d['cases'],short)):
   assert actual['input_ids']==expected['input_ids'] and actual['expected']==expected['output_ids']
   good=actual['actual']==expected['output_ids'];assert good==actual['equal']
   equal.append(good)
  valid=all(equal) and d['warm_output']==shape['output_ids']
  if valid:
   assert len(d['timings'])==3
   for t in d['timings']:
    assert (t['output_ids']==shape['output_ids'])==t['equal']
    valid &= t['equal']
    assert abs(t['tokens_per_second']-128/t['elapsed_seconds'])<1e-8
  assert valid==d['qualified'],name
  eligible=statistics.median(t['tokens_per_second'] for t in d['timings']) if valid and not cfg.get('profile') else None
  assert eligible==d['eligible_rate']
  source=Path(cfg['source'])
  assert hashlib.sha256((source/'cuda/qwen_dps_megakernel.cu').read_bytes()).hexdigest()==d['kernel_source_sha256']
  library=next((source/'cuda').glob('qwen_dps_C*.so'))
  assert hashlib.sha256(library.read_bytes()).hexdigest()==d['extension_sha256']
  row.update(qualified=valid,eligible_rate=eligible,runtime=d['runtime'],
             short_matching_positions=d['short_matching_positions'],extension_sha256=d['extension_sha256'])
  if cfg.get('profile') and valid:
   row['phase_ns_medians']={key:statistics.median(t['phase_ns'][key] for t in d['timings']) for key in d['timings'][0]['phase_ns']}
  shutil.copyfile(result,out/'result.json')
 else:
  assert not manifest['pass'],name
  row['failure']='No numerical result; inspect retained guest/compiler error, no rate eligible'
 rows.append(row)
eligible=[r for r in rows if r['eligible_rate'] is not None]
best=max(eligible,key=lambda r:r['eligible_rate'])
status='target reached; native gate pending' if best['eligible_rate']>=664.56 else 'running'
pair=public/'native-paired-results.json'
if pair.exists():
 d=json.loads(pair.read_text())
 if d['pass'] and d.get('engine_extension_sha256')==best['extension_sha256']:
  status='target reached; matched native gate passed'
summary={'status':status,
         'baseline':511.2,'target':664.56,'best':best['name'],'best_rate':best['eligible_rate'],
         'speedup':best['eligible_rate']/511.2,'experiments':rows}
(public/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('LEDGER_VALIDATED',len(rows),'BEST',best['name'],best['eligible_rate'])
