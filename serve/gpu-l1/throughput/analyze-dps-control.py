#!/usr/bin/env python3
"""Independently verify the broader-input rejection; do not qualify a rate."""
import hashlib,json,re,argparse
from pathlib import Path
R=Path('/workspaces/repository');D=R/'docs/gpu-serve';B=Path('/workspaces/build/gpu-serve/throughput/dps-control')
parser=argparse.ArgumentParser();parser.add_argument('--name',default='l1-throughput-dps-shape-witness');args=parser.parse_args();assert all(c.isalnum() or c in '-_' for c in args.name)
log=(D/(args.name+'-boot.log')).read_text();receipt=json.loads((D/(args.name+'-result.json')).read_text())
assert not receipt['reference_pass'] and receipt['after']['0000:02:00.0']['vendor']=='0x10de' and receipt['qemu_exit']==0
before=(B/'model-before.sha256').read_text().split()[0];after=(B/'model-after.sha256').read_text().split()[0]
assert before==after==json.loads((R/'docs/megakernel/native/fp16-image.json').read_text())['target_sha256']
gold=json.loads((R/'docs/minimal-serve/reference.json').read_text())['cases'];shape=json.loads((D/'l1-throughput-reference.json').read_text())['cases'];gold += [c for c in shape if sum(c['shape'])<=256]
runs={int(c):list(map(int,ids.split(','))) for c,ids in re.findall(r'DPS_SHAPE_OUTPUT case=(\d+) ids=([\d,]+)',log)}
c,i,got,want=map(int,re.search(r'DPS_BAD repeat=0 case=(\d+) index=(\d+) got=(\d+) expected=(\d+)',log).groups())
assert all(runs[k]==gold[k]['output_ids'] for k in range(c))
assert runs[c][:i]==gold[c]['output_ids'][:i] and runs[c][i]==got!=want==gold[c]['output_ids'][i]
original=(D/'l1-throughput-dps-shape-control-boot.log').read_text()
assert f'DPS_BAD repeat=0 case={c} index={i} got={got} expected={want}' in original
out={'analysis_pass':True,'eligible_for_current_serving_gate':False,'classification':'new-input stock-driver numerical witness; no ModelOS timing rate is qualified','completed_matching_cases':c,'attempted_cases':c+1,'planned_cases':len(gold),'witness':{'control_case':c,'shape':gold[c].get('shape'),'shape_case':gold[c].get('case'),'seed':gold[c].get('seed'),'first_mismatch_index':i,'got':got,'expected':want,'input_ids':gold[c]['input_ids'],'output_ids':runs[c],'reference_ids':gold[c]['output_ids']},'qualified_cubin_sha256':receipt['variant_sha256'],'fp16_model_sha256_before_and_after':before,'source_reference_sha256':json.loads((B/'provenance.json').read_text())['source_reference_sha256'],'raw_directories':[json.loads((D/'l1-throughput-dps-shape-control-result.json').read_text())['raw_directory'],receipt['raw_directory']],'not_executed':'remaining cases after first mismatch, including 64/1; 1024/16 outside the qualified 256-token wrapper contract','cause':'not isolated: precision and engine numerical behavior need a framework-lane investigation; prior six-case qualification remains valid','post_gpu_vendor':'0x10de'}
(D/(args.name+'-checked.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='witness'},indent=2));print('FIRST_MISMATCH',c,i,got,want)
