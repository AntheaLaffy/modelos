#!/usr/bin/env python3
"""Actual TCP receipts, sequence continuity and same-core recovery comparison."""
from pathlib import Path
import json,re,statistics,sys,struct,hashlib
sys.path.append(str(Path(__file__).resolve().parents[1]/"tcp"))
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
 raw_log_gpu=[tuple(map(int,x))for x in re.findall(r'KEXEC_TCP_GPU id=(\d+) seq=(\d+) serial=(\d+) elapsed_ns=(\d+)',t)]
 record=struct.Struct('<6I7Q');data=(path/'timing.bin').read_bytes();assert len(data)==768*record.size and r['timing_stride']==record.size
 fields=['valid','id','seq','serial','polls','reschedules','elapsed_ns','submit_ns','wait_ns','publish_ns','crc_ns','gpu_ns','ack_ns'];timings=[]
 for index in range(768):
  q=dict(zip(fields,record.unpack_from(data,index*record.size)));assert q['valid']in [0,1]
  if not q['valid']:continue
  assert q['id']==index//128+1 and q['seq']==index%128
  assert q['submit_ns']+q['wait_ns']+q['publish_ns']==q['elapsed_ns'] and q['gpu_ns']>0 and q['crc_ns']<=q['publish_ns']
  assert q['crc_ns']>0 and q['ack_ns']>0
  timings.append(q)
 gpu=[(q['id'],q['seq'],q['serial'],q['elapsed_ns'])for q in sorted(timings,key=lambda q:q['serial'])]
 raw_gpu_count=len(raw_log_gpu)
 if r['policy']=='eager-verbose':assert sorted(set(raw_log_gpu))==sorted(gpu)
 else:assert not raw_log_gpu
 # Independent request checkpoint bytes: no GPU/CPU pointer is accepted from the client.
 snapshot=(path/'requests.bin').read_bytes();magic,version,size,count,split,checksum,reserved=struct.unpack_from('<8s6I',snapshot)
 assert magic==b'MOSREQ02'and version==2 and size==len(snapshot)==3368 and count==6 and split==32 and reserved==0
 check=bytearray(snapshot);check[24:28]=bytes(4);h=2166136261
 for byte in check:h=((h^byte)*16777619)&0xffffffff
 assert h==checksum
 for case_index,tc in enumerate(GOLD):
  words=struct.unpack_from('<139I',snapshot,32+case_index*556)
  id,generation,slot,case,emitted,pos,last,budget,acked,inputs,total=words[:11]
  assert (id,generation,slot,case)==(case_index+1,1,case_index,case_index)and emitted==acked==total==len(tc['output_ids'])and budget==0 and inputs==len(tc['input_ids'])and pos==inputs+emitted-1 and last==tc['output_ids'][-1]and list(words[11:11+total])==tc['output_ids']
 checkpoints=list(dict.fromkeys(re.findall(r'KEXEC_TCP_CHECKPOINT id=(\d+) elapsed_ns=(\d+) checksum=(\d+) valid=1',t)))
 assert [int(x[0])for x in checkpoints]==list(range(1,7))
 if r['receiver']=='modelos'and 'busy_probe'in r:
  marker='MODELOS_GPU_BUSY_PROBE'if r['busy_probe']else 'MODELOS_GPU_WORKER_PARK'
  assert {int(x)for x in re.findall(marker+r' cpu=(\d+)',t)}==set(range(4))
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
 return dict(run=path.name,receiver=r['receiver'],policy=r['policy'],busy_probe=r.get('busy_probe',True),timings=timings,checkpoint_sha256=hashlib.sha256(snapshot).hexdigest(),checkpoint_elapsed_ns=[int(x[1])for x in checkpoints],logical_tokens=448,receiver_new_tokens=256,wire_token_receipts=450,duplicate_receipts=2,gpu_commands=256,raw_gpu_console_records=raw_gpu_count,client_pause_seconds=(first-handoff)/1e9,last_prefix_to_new_token_seconds=(first-last_prefix)/1e9,kexec_to_client_new_token_seconds=(first-m['KEXEC_EXEC_BEGIN'])/1e9,reconnect_hello_ready_seconds=(connected-handoff)/1e9,listener_bind_after_kexec_seconds=(m['KEXEC_TCP_READY']-m['KEXEC_EXEC_BEGIN'])/1e9,client_after_listener_bind_seconds=(first-m['KEXEC_TCP_READY'])/1e9,client_complete_after_handoff_seconds=(events[-1]['t_ns']-handoff)/1e9,gpu_command_median_ns=statistics.median(x[3]for x in gpu),reconnect_attempts=sum(x['kind']=='connect_retry'and x['phase']!='source'for x in events),**{k:r[k]for k in ['source_sha256','target_sha256','initrd_sha256','cubin_sha256']})
def matrix(base):
 paths=sorted(base.glob('*/result.json'));assert len(paths)==9 and all(json.loads(p.read_text())['pass']for p in paths)
 rows=[analyze_run(p.parent)for p in paths]
 assert len({(r['source_sha256'],r['initrd_sha256'],r['cubin_sha256'])for r in rows})==1
 assert len({r['checkpoint_sha256']for r in rows})==1
 for r in rows:
  assert r['policy']=='eager'
  r['condition']='linux'if r['receiver']=='linux'else 'modelos-busy'if r['busy_probe']else 'modelos-parked'
 summary={}
 for condition in ['modelos-busy','modelos-parked','linux']:
  group=[r for r in rows if r['condition']==condition];assert len(group)==3
  def stats(v):return dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v))
  info={}
  for metric in ['client_pause_seconds','client_complete_after_handoff_seconds','gpu_command_median_ns']:
   info[metric]=stats([r[metric]for r in group])
  for field in ['elapsed_ns','submit_ns','wait_ns','publish_ns','crc_ns','gpu_ns','ack_ns','polls','reschedules']:
   info[field]=stats([statistics.median(t[field]for t in r['timings'])for r in group])
  info['checkpoints_ns']=stats([sum(r['checkpoint_elapsed_ns'])for r in group]);summary[condition]=info
 assert len({r['target_sha256']for r in rows if r['receiver']=='modelos'})==1
 for row in rows:
  row['after_first_new_token_seconds']=row['client_complete_after_handoff_seconds']-row['client_pause_seconds']
  row['per_token_crc_and_ack_total_ns']=sum(q['crc_ns']+q['ack_ns']for q in row['timings'])
 for condition,info in summary.items():
  group=[r for r in rows if r['condition']==condition]
  for key in ['after_first_new_token_seconds','per_token_crc_and_ack_total_ns']:
   vals=[r[key]for r in group];info[key]={'n':len(vals),'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
 return dict(role='supporting completion-wait/CPU-proof attribution; no SOTA or C1-goodput claim',rows=rows,summary=summary,logical_tokens=9*448,new_receiver_tokens=9*256,wire_token_receipts=9*450)
if __name__=='__main__':print(json.dumps(matrix(Path(sys.argv[1])),indent=2))
