#!/usr/bin/env python3
"""Recompute actual GPU tokens, allocator reuse and captured bitmap evidence."""
from pathlib import Path
import gzip,hashlib,json,re,statistics,struct,sys
base=Path(sys.argv[1]);root=Path(__file__).resolve().parents[3]
gold=json.loads((root/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((root/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][:1]
rows=[]
def snapshot(path):
 blob=path.read_bytes()if path.suffix!='.gz'else gzip.decompress(path.read_bytes())
 magic,version,head,maxpfn,free,protect,bitbytes,status,checksum,flags=struct.unpack_from('<8sIIQQQIIII',blob)
 assert magic==b'KHOFB001'and version==1 and head==56 and bitbytes==((maxpfn+63)//64)*8 and head+bitbytes<=len(blob)
 bits=blob[head:head+bitbytes];v=bytearray(blob[:head+bitbytes]);v[48:52]=b'\0'*4;h=2166136261
 for byte in v:h=((h^byte)*16777619)&0xffffffff
 return dict(sha256=hashlib.sha256(blob).hexdigest(),status=status,capture_flags=flags,max_pfn=maxpfn,free_pages=free,bitmap_population=int.from_bytes(bits,'little').bit_count(),checksum_valid=h==checksum,queue_marked_free=bool(bits[(protect>>12)//8]&(1<<((protect>>12)%8))),protected_phys=protect)
for p in sorted(base.glob('*/result.json')):
 r=json.loads(p.read_text());t=(p.parent/'boot.log').read_text(errors='replace');req={'linux':[],'modelos':[]}
 for os_,c,k,n,wall,gpu,ids in re.findall(r'KEXEC_DPS_REQUEST os=(\w+) case=(\d+) repeat=(\d+) count=(\d+) elapsed_ns=(\d+) gpu_ns=(\d+) ids=([\d,]+)',t):
  c,k,n=int(c),int(k),int(n);ids=list(map(int,ids.split(',')));assert ids==gold[c]['output_ids']and n==len(ids),(p,os_,c,k)
  req[os_].append(dict(case=c,repeat=k,count=n,elapsed_ns=int(wall),gpu_ns=int(gpu)))
 assert all(len(v)==24 and sum(x['count']for x in v)==1792 and {(x['case'],x['repeat'])for x in v}=={(c,k)for k in range(4)for c in range(6)}for v in req.values()),p
 assert r['pass'] and r['after_vendor']=='0x10de'and r['qemu_exit']==0
 assert 'MODELOS_PRIVILEGE cpl=0'in t and 'pid1_mm=none'in t
 before=re.search(r'KEXEC_LIVE_QUARANTINE bytes=(\d+) scratch=(\d+)',t);assert before
 reclaimed=re.search(r'KEXEC_FREE_RECLAIM source_pages=(\d+) returned_pages=(\d+) returned_bytes=(\d+)',t)
 arena=re.search(r'KEXEC_ARENA_ADMITTED bytes=(\d+) blocks=(\d+) fill_ns=(\d+) free_before=(\d+) free_after=(\d+)',t)
 freed=re.search(r'KEXEC_ARENA_RELEASE bytes=(\d+) bad_blocks=(\d+) check_free_ns=(\d+) free_before=(\d+) free_after=(\d+) live_blocks=(\d+)',t)
 denied=re.search(r'KEXEC_ARENA_DENIED need=(\d+) free=(\d+)',t)
 row={k:r[k]for k in ['policy','source_sha256','target_sha256','initrd_sha256','cubin_sha256','pause_first_completed_request_seconds','kexec_first_completed_request_seconds']};row['run']=p.parent.name
 row.update(quarantine_before_bytes=int(before[1]),scratch_bytes=int(before[2]),returned_bytes=int(reclaimed[3])if reclaimed else 0,arena_bytes=int(arena[1])if arena else 0,arena_denied=bool(denied),checksum_rejected='KEXEC_FREE_REJECT reason=checksum'in t)
 row['remaining_non_scratch_reserved_bytes']=row['quarantine_before_bytes']-row['returned_bytes']
 if reclaimed:assert int(reclaimed[2])*4096==int(reclaimed[3])<=int(reclaimed[1])*4096
 if arena:
  assert freed and int(arena[1])==int(freed[1])==8<<30 and int(arena[2])==4096 and int(freed[2])==0 and int(freed[6])==0
  row.update(fill_ns=int(arena[3]),free_before_bytes=int(arena[4]),free_while_held_bytes=int(arena[5]),check_free_ns=int(freed[3]),free_after_release_bytes=int(freed[5]),bad_blocks=int(freed[2]),live_blocks=int(freed[6]))
 else:
  assert denied;row['free_before_bytes']=int(denied[2])
 if r['policy']=='reclaim':assert reclaimed and arena and row['returned_bytes']>8<<30
 elif r['policy']=='retain':assert not reclaimed and denied and 'KEXEC_FREE_POLICY enabled=0'in t
 else:assert not reclaimed and denied and row['checksum_rejected']
 for os_,v in req.items():
  x=[q for q in v if q['case']==5 and q['repeat']>0]
  row[os_+'_tokens_per_second']=statistics.median(128e9/q['elapsed_ns']for q in x)
 for name in ['snapshot.bin','snapshot.bin.gz']:
  path=p.parent/name
  if path.exists():row['snapshot']=snapshot(path);break
 assert 'snapshot'in row,p
 if 'snapshot'in row:
  s=row['snapshot'];assert s['status']==1 and s['capture_flags']==1 and not s['queue_marked_free']
  if r['policy']=='corrupt':assert not s['checksum_valid'] and s['bitmap_population']==s['free_pages']+1
  else:assert s['checksum_valid']and s['bitmap_population']==s['free_pages']
  if reclaimed:assert int(reclaimed[1])==s['free_pages']
 rows.append(row)
assert len(rows)==5 and sorted(r['policy']for r in rows)==['corrupt','reclaim','reclaim','reclaim','retain']
assert len({tuple(r[k]for k in ['source_sha256','target_sha256','initrd_sha256','cubin_sha256'])for r in rows})==1
metrics=['returned_bytes','remaining_non_scratch_reserved_bytes','free_before_bytes','fill_ns','check_free_ns','modelos_tokens_per_second','pause_first_completed_request_seconds','kexec_first_completed_request_seconds']
positive=[r for r in rows if r['policy']=='reclaim']
summary={'role':'C2 conservative free-page transfer and real capacity reuse; no SOTA/OS goodput claim','rows':rows,'token_comparisons':5*2*1792,'new_kernel_token_comparisons':5*1792,'reclaim':{}}
for key in metrics:
 vals=[r[key]for r in positive];summary['reclaim'][key]={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'n':len(vals)}
print(json.dumps(summary,indent=2))
