#!/usr/bin/env python3
"""Actual TCP receipts, sequence continuity and same-core recovery comparison."""
from pathlib import Path
import json,re,statistics,sys
from client import GOLD
def analyze_run(path):
 r=json.loads((path/'result.json').read_text());c=json.loads((path/'client.json').read_text());t=(path/'boot.log').read_text(errors='replace')
 assert c['pass']and r['client_pass']and r['qemu_exit']==0 and r['before_vendor']==r['after_vendor']=='0x10de',(path,c.get('error'))
 assert c['output_ids']==[x['output_ids']for x in GOLD]and c['acks']==[len(x['output_ids'])for x in GOLD]
 assert 'KEXEC_DPS_SOURCE_PROBE status=1 command=49 ack=49'in t and 'KEXEC_DPS_PREJUMP_PROBE status=1 command=50 ack=50'in t
 assert 'KEXEC_TCP_RESUME_REJECT id=1 generation=2 ack=31 serial=50'in t
 assert 'KEXEC_TCP_READY mode='+r['receiver']+' port=7373 mm=none serial=50'in t
 if r['receiver']=='modelos':assert 'MODELOS_PRIVILEGE cpl=0'in t and 'pid1_mm=none'in t and 'KEXEC_TCP_LINUX_INIT'not in t
 else:
  target_boot=t[t.rfind('KEXEC_EXEC_BEGIN'):]
  assert 'Run /init as init process'in target_boot and ('KEXEC_TCP_LINUX_INIT'in target_boot or ('KEXEC_TCP_LINUX_'in target_boot and 'busybox ('in target_boot))
 gpu=[tuple(map(int,x))for x in re.findall(r'KEXEC_TCP_GPU id=(\d+) seq=(\d+) serial=(\d+) elapsed_ns=(\d+)',t)]
 raw_gpu_count=len(gpu);gpu=list(dict.fromkeys(gpu))
 assert raw_gpu_count==len(gpu) or (r['receiver']=='linux'and raw_gpu_count==2*len(gpu))
 expected={(id,seq)for id,tc in enumerate(GOLD,1)for seq in range(32,len(tc['output_ids']))}
 assert len(gpu)==len(expected)==256 and {(id,seq)for id,seq,serial,elapsed in gpu}==expected
 assert [x[2]for x in gpu]==list(range(51,307))
 complete=[tuple(map(int,x))for x in re.findall(r'KEXEC_TCP_COMPLETE id=(\d+) emitted=(\d+) acked=(\d+) budget=(\d+)',t)]
 raw_complete_count=len(complete);complete=list(dict.fromkeys(complete))
 assert raw_complete_count==len(complete) or (r['receiver']=='linux'and raw_complete_count==2*len(complete))
 assert complete==[(id,len(tc['output_ids']),len(tc['output_ids']),0)for id,tc in enumerate(GOLD,1)]
 events=c['events'];received=[x for x in events if x['kind']=='token'];assert len(received)==450
 for x in received:assert x['token']==GOLD[x['id']-1]['output_ids'][x['seq']]
 duplicates=[x for x in received if x['duplicate']];assert [(x['id'],x['seq'])for x in duplicates]==[(1,31),(1,32)]
 assert len([x for x in events if x['kind']=='drop_before_ack'])==1
 handoff=next(x['t_ns']for x in events if x['kind']=='handoff_received')
 first=next(x['t_ns']for x in received if x['phase']=='receiver'and not x['duplicate'])
 last_prefix=max(x['t_ns']for x in received if x['phase']=='source')
 connected=next(x['t_ns']for x in events if x['kind']=='connected'and x['phase']=='stale_generation')
 m=r['markers'];assert 'KEXEC_EXEC_BEGIN'in m and first>=m['KEXEC_EXEC_BEGIN']
 return dict(run=path.name,receiver=r['receiver'],logical_tokens=448,receiver_new_tokens=256,wire_token_receipts=450,duplicate_receipts=2,gpu_commands=256,raw_gpu_console_records=raw_gpu_count,client_pause_seconds=(first-handoff)/1e9,last_prefix_to_new_token_seconds=(first-last_prefix)/1e9,kexec_to_client_new_token_seconds=(first-m['KEXEC_EXEC_BEGIN'])/1e9,reconnect_hello_ready_seconds=(connected-handoff)/1e9,listener_bind_after_kexec_seconds=(m['KEXEC_TCP_READY']-m['KEXEC_EXEC_BEGIN'])/1e9,client_after_listener_bind_seconds=(first-m['KEXEC_TCP_READY'])/1e9,client_complete_after_handoff_seconds=(events[-1]['t_ns']-handoff)/1e9,gpu_command_median_ns=statistics.median(x[3]for x in gpu),reconnect_attempts=sum(x['kind']=='connect_retry'and x['phase']!='source'for x in events),**{k:r[k]for k in ['source_sha256','target_sha256','initrd_sha256','cubin_sha256']})
def matrix(base):
 paths=sorted(base.glob('*/result.json'));assert len(paths)==6 and all(json.loads(p.read_text())['pass']for p in paths)
 rows=[analyze_run(p.parent)for p in paths];assert sorted(r['receiver']for r in rows)==['linux']*3+['modelos']*3
 assert len({tuple(r[k]for k in ['source_sha256','initrd_sha256','cubin_sha256'])for r in rows})==1
 result={'role':'C2 same-core external TCP recovery; not C1 throughput or durable exactly-once','rows':rows,'summary':{}}
 for mode in ['modelos','linux']:
  v=[r for r in rows if r['receiver']==mode];assert len({r['target_sha256']for r in v})==1
  result['summary'][mode]={}
  for key in ['client_pause_seconds','last_prefix_to_new_token_seconds','kexec_to_client_new_token_seconds','reconnect_hello_ready_seconds','listener_bind_after_kexec_seconds','client_after_listener_bind_seconds','client_complete_after_handoff_seconds','gpu_command_median_ns']:
   vals=[r[key]for r in v];result['summary'][mode][key]=dict(n=len(vals),median=statistics.median(vals),min=min(vals),max=max(vals))
 result['logical_tokens']=6*448;result['new_receiver_tokens']=6*256;result['wire_token_receipts']=6*450
 return result
if __name__=='__main__':print(json.dumps(matrix(Path(sys.argv[1])),indent=2))
