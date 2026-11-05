#!/usr/bin/env python3
"""Analyze the real K1 request-state comparison, with separate negative control."""
import csv,hashlib,json,re,statistics,struct,subprocess,sys
from pathlib import Path
base=Path(sys.argv[1]if len(sys.argv)>1 else '/workspaces/kexec/request-state')
golden=json.loads(Path('/workspaces/kexec/pinned-l1-inputs/docs/minimal-serve/reference.json').read_text())['cases'][0]
rows=[]
for action in ('restore','replay'):
 for emitted in (8,32):
  for p in sorted((base/(action+'-'+str(emitted))).glob('block-*/*/result.json')):
   d=json.loads(p.read_text());text=(p.parent/'boot.log').read_text(errors='replace');target=text.split('KEXEC_EXEC_BEGIN')[-1]
   def one(pattern):
    m=re.search(pattern,target);assert m,(p,pattern);return m
   assert d['pass'] and d['request_pass'] and d['payload_pass'] and d['qemu_exit']==0 and not d['needs_host_reboot'],p
   assert all(v['driver']=='vfio-pci'for v in d['after'].values()),p
   expected=[(i,golden['output_ids'][i],golden['output_ids'][i])for i in range(emitted,emitted+8)]
   assert [tuple(x)for x in d['request_observed']]==expected,p
   assert 'KEXEC_REQUEST_PRODUCER_PASS context_released=1'in text and 'cuCtxDestroy_v2(ctx) status=0'in text,p
   assert 'KEXEC_NVIDIA_SHUTDOWN keep=0'in text and not d['producer_flr_observed'],p
   assert 'kho_boot=1'in target and 'cpl=0 mm=none'in target and 'pid1_mm=none'in target,p
   assert 'L1_RM_FREE status=0x00000000'in target,p
   cursor=len(golden['input_ids'])+emitted-1;steps=8+(cursor if action=='replay'else 0)
   assert re.search(r'L1_QWEN_FINISH status=0x0 release=1 matched=8 steps='+str(steps)+r'\b',target),p
   area=one(r'KEXEC_REQUEST_ARENA mode=(\w+) old_gpu_va=(0x[\da-f]+) new_gpu_va=(0x[\da-f]+) bytes=(\d+) zeroed=1 copied=(\d) elapsed_ns=(\d+)')
   assert area[1]==action and area[2]!=area[3] and int(area[5])==(action=='restore'),p
   old=re.search(r'KEXEC_REQUEST_CHECKPOINT_READY emitted=(\d+) position=(\d+) next=(\d+) arena=(\d+) old_gpu_va=(0x[\da-f]+) state_fnv=([\da-f]+) snapshot_ns=(\d+)',text);assert old,p
   new=one(r'KEXEC_REQUEST_VALIDATED kho_boot=1 phys=(0x[\da-f]+) arena=(\d+) emitted=(\d+) position=(\d+) next=(\d+) generation=(\d+) state_fnv=([\da-f]+)')
   assert (int(old[1]),int(old[2]))==(emitted,cursor) and (int(new[3]),int(new[4]))==(emitted,cursor),p
   assert old[6]==new[7] and old[5]==area[2],p
   pause=d['markers']['KEXEC_FIRST_TOKEN']-d['markers']['KEXEC_REQUEST_QUIESCE_BEGIN']
   assert abs(pause-d['request_pause_seconds'])<1e-9,p
   first=float(one(r'\[\s*([\d.]+)\]\s*KEXEC_FIRST_TOKEN')[1])
   rows.append(dict(action=action,emitted=emitted,block=p.parent.parent.name,run=str(p.parent),pause_seconds=pause,kexec_seconds=d['first_token_seconds'],target_first_seconds=first,producer_snapshot_ms=int(old[7])/1e6,arena_copy_or_zero_ms=int(area[6])/1e6,successor_gpu_steps=steps,new_tokens=8,arena_bytes=int(area[4]),state_fnv=old[6],old_gpu_va=area[2],new_gpu_va=area[3],image_sha256=d['target_image_sha256']))
assert len(rows)==12,len(rows)
assert len({r['image_sha256']for r in rows})==1
for action in ('restore','replay'):
 for emitted in (8,32):assert sum(r['action']==action and r['emitted']==emitted for r in rows)==3
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('action emitted n pause_median_s pause_min_s pause_max_s kexec_median_s',file=sys.stderr)
for action in ('restore','replay'):
 for emitted in (8,32):
  rs=[r for r in rows if r['action']==action and r['emitted']==emitted];xs=[r['pause_seconds']for r in rs]
  print(action,emitted,len(rs),f'{statistics.median(xs):.6f}',f'{min(xs):.6f}',f'{max(xs):.6f}',f'{statistics.median(r["kexec_seconds"]for r in rs):.6f}',file=sys.stderr)
# Inspect the native QMP physical-RAM snapshots independently of the guest log.
for emitted in (8,32):
 p=base/('checkpoint-'+str(emitted)+'.bin');header=p.open('rb').read(4096)
 values=struct.unpack_from('<8sII5Q10I',header)
 names=('magic','version','header_bytes','arena_bytes','layout_tag','old_gpu_va','instance_generation','request_generation','model_fnv','cubin_fnv','state_fnv','header_fnv','case_id','emitted','position','next_token','capacity','history_count')
 info=dict(zip(names,values));assert info['magic']==b'Q3REQ001' and info['emitted']==emitted
 assert p.stat().st_size==4096+info['arena_bytes'] and info['position']==26+emitted-1
 history=struct.unpack_from('<256I',header,96);outputs=struct.unpack_from('<64I',header,1120)
 assert list(history[:info['position']])==golden['input_ids']+golden['output_ids'][:emitted-1]
 assert list(outputs[:emitted])==golden['output_ids'][:emitted] and info['next_token']==golden['output_ids'][emitted-1]
 assert info['capacity']==256 and info['layout_tag']==int(hashlib.sha256(Path('/workspaces/kexec/pinned-l1-inputs/serve/qwen.h').read_bytes()).hexdigest()[:16],16)
 h=2166136261
 for i,b in enumerate(header):h=((h^(0 if 68<=i<72 else b))*16777619)&0xffffffff
 assert h==info['header_fnv']
 actual=int(subprocess.check_output(['/workspaces/kexec/hash-file',str(p),'4096'],text=True));assert actual==info['state_fnv']
 assert any(int(r['state_fnv'],16)==actual and int(r['old_gpu_va'],16)==info['old_gpu_va']for r in rows if r['emitted']==emitted)
 print('CHECKPOINT_DUMP_VALID',emitted,p.stat().st_size,hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),file=sys.stderr)
negative=list((base/'corrupt').glob('*/result.json'));assert len(negative)==1
p=negative[0];d=json.loads(p.read_text());target=(p.parent/'boot.log').read_text(errors='replace').split('KEXEC_EXEC_BEGIN')[-1]
assert d['request_rejected'] and not d['pass'] and not d['request_pass'] and d['qemu_exit']==0 and not d['needs_host_reboot']
assert 'KEXEC_REQUEST_REJECT reason=state-fnv'in target and 'L1_QWEN_PERSISTENT_SUBMIT'not in target and 'KEXEC_REQUEST_TOKEN'not in target
print('CORRUPTED_STATE_REJECTED_BEFORE_REQUEST_LAUNCH',file=sys.stderr)
