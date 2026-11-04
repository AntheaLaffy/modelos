#!/usr/bin/env python3
"""Compile admitted production placements into immutable native Image metadata."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
base=Path('/workspaces/build/core-strata');assert args.run.resolve().is_relative_to(base/'runs') and args.out.resolve().is_relative_to(base)
plan=json.loads((args.run/'capture/native-plan.json').read_text());layers=plan['tier_map'];assert len(layers)==48
component=json.loads((base/'cpu-production/mixed-component.json').read_text())
abi={(c['format'][2],c['format'][3]):c['format'][11] for c in component['cases']}
lines=['static const struct mos_strata_expert_format strata_image_formats[]={']
for layer in layers:
 s=layer['shape'];assert len(s)==20 and len(layer['experts'])==512
 f=[s[0],s[1],s[2],s[3],s[6],s[7],s[8],s[9],s[10],s[11],s[12],abi[(s[2],s[3])],int(any(s[14:19])),0]
 lines.append('{'+','.join(str(x)+'ULL' for x in f)+'},')
lines+=['};','static const mos_u32 strata_image_pcie_num[]={'+','.join(str(l['shape'][19]) for l in layers)+'};',
 'static const struct mos_strata_residency strata_image_initial[]={']
for layer in layers:
 for e in layer['experts']:
  ram,gpu=e['ram'],e['gpu'];flags=int(bool(ram))+2*bool(gpu);assert flags
  fields=[flags,ram['allocation'] if ram else 0,gpu['allocation'] if gpu else 0,e['slot'],ram['offset'] if ram else 0,gpu['offset'] if gpu else 0,e['gpu_va'],e.get('ram_gpu_va',0)]
  lines.append('{'+','.join(str(x)+('LL' if x<0 else 'ULL') for x in fields)+'},')
lines+=['};','static const struct mos_strata_tier_image strata_tier_image={48,512,strata_image_formats,strata_image_pcie_num,strata_image_initial};']
(args.out/'strata-tier-data.h').write_text('\n'.join(lines)+'\n')
print('STRATA_TIER_IMAGE',48*512,'expert identities; metadata only',flush=True)
