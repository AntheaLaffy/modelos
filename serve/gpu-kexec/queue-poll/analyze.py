#!/usr/bin/env python3
"""Reuse the fixed independent token/serial/checkpoint oracle, summarize guests."""
from pathlib import Path
import importlib.util,sys,json,statistics
old=Path(__file__).resolve().parents[1]/'state-cost/analyze.py'
spec=importlib.util.spec_from_file_location('state_cost_oracle',old);oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
def analyze(base):
 paths=sorted(base.glob('*/result.json'));assert len(paths)==12,len(paths)
 rows=[]
 for path in paths:
  raw=json.loads(path.read_text());row=oracle.analyze_run(path.parent)
  assert raw['pass'] and raw['policy']=='eager' and not raw['busy_probe']
  row['linux_target_initramfs_sha256']=raw['linux_target_initramfs_sha256'];row['variant']=raw['variant'];row['condition']=row['receiver']+'-'+row['variant']
  row['after_first_new_token_seconds']=row['client_complete_after_handoff_seconds']-row['client_pause_seconds']
  c=json.loads((path.parent/'client.json').read_text());events=[x for x in c['events']if x['kind']=='token' and x['phase']=='receiver' and not x['duplicate']]
  itl=[(y['t_ns']-x['t_ns'])/1e9 for x,y in zip(events,events[1:])if x['id']==y['id'] and y['seq']==x['seq']+1]
  row['within_stream_itl_median_seconds']=statistics.median(itl)
  rows.append(row)
 assert len({r['source_sha256']for r in rows})==len({r['initrd_sha256']for r in rows})==1
 assert len({r['checkpoint_sha256']for r in rows})==len({r['linux_target_initramfs_sha256']for r in rows})==1
 for os in ['modelos','linux']:assert len({r['target_sha256']for r in rows if r['receiver']==os})==1
 for variant in ['original','leader']:assert len({r['cubin_sha256']for r in rows if r['variant']==variant})==1
 assert len({r['cubin_sha256']for r in rows})==2
 def stats(v):return dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v))
 summary={}
 for condition in ['modelos-original','modelos-leader','linux-original','linux-leader']:
  group=[r for r in rows if r['condition']==condition];assert len(group)==3
  info={}
  for metric in ['client_pause_seconds','client_complete_after_handoff_seconds','after_first_new_token_seconds','within_stream_itl_median_seconds']:
   info[metric]=stats([r[metric]for r in group])
  for field in ['elapsed_ns','submit_ns','wait_ns','publish_ns','crc_ns','gpu_ns','ack_ns','polls','reschedules']:
   info[field]=stats([statistics.median(t[field]for t in r['timings'])for r in group])
  summary[condition]=info
 return dict(role='same-engine command-polling adapter ablation; no intrinsic OS/SOTA claim',logical_tokens=12*448,new_receiver_tokens=12*256,rows=rows,summary=summary)
if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
