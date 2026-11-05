#!/usr/bin/env python3
"""Recompute paired engine results from full raw token arrays."""
from pathlib import Path
import hashlib,json,re,statistics,sys
base=Path(sys.argv[1]);root=Path(__file__).resolve().parents[3]
gold=json.loads((root/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((root/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][:1]
rows=[]
for p in sorted(base.glob('*/result.json')):
 r=json.loads(p.read_text());text=(p.parent/'boot.log').read_text(errors='replace');requests={'linux':[],'modelos':[]}
 for os_,c,k,n,wall,gpu,ids in re.findall(r'KEXEC_DPS_REQUEST os=(\w+) case=(\d+) repeat=(\d+) count=(\d+) elapsed_ns=(\d+) gpu_ns=(\d+) ids=([\d,]+)',text):
  c,k,n=int(c),int(k),int(n);ids=list(map(int,ids.split(',')));assert ids==gold[c]['output_ids'] and n==len(ids),(p,os_,c,k)
  requests[os_].append(dict(case=c,repeat=k,count=n,elapsed_ns=int(wall),gpu_ns=int(gpu),ids=ids))
 assert r['pass']and all(len(v)==24 and sum(x['count']for x in v)==1792 and {(x['case'],x['repeat'])for x in v}=={(c,k)for k in range(4)for c in range(6)}for v in requests.values()),p
 assert r['after_vendor']=='0x10de'and r['qemu_exit']==0
 assert 'KEXEC_DPS_SOURCE_PROBE status=1 command=25 ack=25'in text and 'KEXEC_DPS_PREJUMP_PROBE status=1 command=26 ack=26'in text
 row={k:r[k]for k in ['copy','cubin_sha256','source_sha256','target_sha256','initrd_sha256','pause_first_completed_request_seconds','kexec_first_completed_request_seconds']};row['run']=p.parent.name
 for os_,v in requests.items():
  x=[q for q in v if q['case']==5 and q['repeat']>0]
  row[os_]={'output_tokens_per_second':statistics.median(128e9/q['elapsed_ns']for q in x),'gpu_output_tokens_per_second':statistics.median(128e9/q['gpu_ns']for q in x),'wall_ns':[q['elapsed_ns']for q in x],'gpu_ns':[q['gpu_ns']for q in x]}
 q=re.search(r'KEXEC_LIVE_QUARANTINE bytes=(\d+) scratch=(\d+)',text);assert q
 row['quarantine_bytes'],row['scratch_bytes']=map(int,q.groups());rows.append(row)
assert len(rows)==6 and all(sum(r['copy']==m for r in rows)==3 for m in ['tma','emulated'])
assert len({(r['source_sha256'],r['target_sha256'],r['initrd_sha256'])for r in rows})==1
assert all(len({r['cubin_sha256']for r in rows if r['copy']==m})==1 for m in ['tma','emulated'])
summary={'role':'selected DPS Model Instance data-plane continuity and compatibility-path attribution; no C1 OS speedup','rows':rows,'generated_token_comparisons':6*2*1792,'new_kernel_token_comparisons':6*1792,'rates':{},'handoff':{}}
for mode in ['tma','emulated']:
 subset=[r for r in rows if r['copy']==mode]
 summary['rates'][mode]={}
 for os_ in ['linux','modelos']:
  vals=[r[os_]['output_tokens_per_second']for r in subset]
  summary['rates'][mode][os_]={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'independent_guests':3}
 summary['handoff'][mode]={}
 for metric in ['pause_first_completed_request_seconds','kexec_first_completed_request_seconds']:
  vals=[r[metric]for r in subset];summary['handoff'][mode][metric]={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'resolution_seconds':.1}
 summary['rates'][mode]['modelos_linux_ratio']=summary['rates'][mode]['modelos']['median']/summary['rates'][mode]['linux']['median']
summary['tma_emulated_ratio']={os_:summary['rates']['tma'][os_]['median']/summary['rates']['emulated'][os_]['median']for os_ in ['linux','modelos']}
print(json.dumps(summary,indent=2))
