#!/usr/bin/env python3
"""Matched complete-pause analysis for two actual kernel replacements."""
import csv,hashlib,json,re,statistics,subprocess,sys
from pathlib import Path
b=Path(sys.argv[1]if len(sys.argv)>1 else '/workspaces/kexec/linux-handoff')
golden=json.loads(Path('/workspaces/kexec/pinned-l1-inputs/docs/minimal-serve/reference.json').read_text())['cases'][0]
root_uuid=subprocess.check_output(['/usr/sbin/blkid','-s','UUID','-o','value',str(b/'diskroot.ext4')],text=True).strip()
rows=[]
for profile in ('linux','modelos','diskroot'):
 receiver='linux'if profile=='diskroot'else profile
 for emitted in ((8,)if profile=='diskroot'else(8,32)):
  paths=sorted((b/f'{profile}-{emitted}').glob('block-*/*/result.json'))
  assert len(paths)==3,(profile,emitted,len(paths))
  for p in paths:
   d=json.loads(p.read_text());log=(p.parent/'boot.log').read_text(errors='replace');target=log.split('KEXEC_EXEC_BEGIN')[-1]
   def one(pattern):
    m=re.search(pattern,target);assert m,(p,pattern);return m
   assert d['receiver']==receiver and d['pass'] and d['request_pass'] and d['payload_pass'] and d['qemu_exit']==0 and not d['needs_host_reboot'],p
   assert d['after']['0000:02:00.0']['vendor']=='0x10de'and all(v['driver']=='vfio-pci'for v in d['after'].values()),p
   assert not d['producer_flr_observed']and 'KEXEC_NVIDIA_SHUTDOWN keep=0'in log and 'KEXEC_REQUEST_PRODUCER_PASS context_released=1'in log,p
   expected=[(i,golden['output_ids'][i],golden['output_ids'][i])for i in range(emitted,emitted+8)]
   assert [tuple(x)for x in d['request_observed']]==expected,p
   observed=[tuple(map(int,x))for x in re.findall(r'KEXEC_REQUEST_PRODUCER_TOKEN index=(\d+) token=(\d+) expected=(\d+)',log)]
   assert observed==[(i,golden['output_ids'][i],golden['output_ids'][i])for i in range(emitted)],p
   position=len(golden['input_ids'])+emitted-1
   old=re.search(r'KEXEC_REQUEST_CHECKPOINT_READY emitted=(\d+) position=(\d+) next=(\d+) arena=(\d+) old_gpu_va=(0x[\da-f]+) state_fnv=([\da-f]+) snapshot_ns=(\d+)',log);assert old,p
   assert tuple(map(int,old.groups()[:2]))==(emitted,position),p
   phase={name:int(ns)for name,ns in re.findall(r'KEXEC_LINUX_PHASE name=([\w-]+) uptime_ns=(\d+)',target)}
   if receiver=='linux':
    v=one(r'KEXEC_LINUX_VALIDATED kho_boot=1 arena=(\d+) emitted=(\d+) position=(\d+) next=(\d+) generation=(\d+) state_fnv=([\da-f]+)')
    assert (int(v[2]),int(v[3]))==(emitted,position)and v[6]==old[6],p
    assert 'KEXEC_LINUX_REGION name=modelos-request'in target and 'KEXEC_LINUX_REGION name=modelos-image'in target,p
    assert 'KEXEC_LINUX_READY status=0'in target and 'KEXEC_LINUX_RELEASE status=0 drained=1 context_released=1'in target,p
    a=one(r'KEXEC_LINUX_ARENA old_gpu_va=(0x[\da-f]+) new_gpu_va=(0x[\da-f]+) bytes=(\d+) zeroed=1 copied=1')
    relative=int(one(r'KEXEC_FIRST_TOKEN .*receiver=linux uptime_ns=(\d+)')[1])/1e9
    assert int(a[3])==int(old[4]),p
    oldva,newva=a[1],a[2]
   else:
    v=one(r'KEXEC_REQUEST_VALIDATED kho_boot=1 phys=0x[\da-f]+ arena=(\d+) emitted=(\d+) position=(\d+) next=(\d+) generation=(\d+) state_fnv=([\da-f]+)')
    assert (int(v[2]),int(v[3]))==(emitted,position)and v[6]==old[6],p
    assert 'cpl=0 mm=none'in target and 'pid1_mm=none'in target and 'L1_RM_FREE status=0x00000000'in target,p
    assert 'release=1 matched=8 steps=8'in target,p
    a=one(r'KEXEC_REQUEST_ARENA mode=restore old_gpu_va=(0x[\da-f]+) new_gpu_va=(0x[\da-f]+) bytes=(\d+) zeroed=1 copied=1')
    assert a[1]!=a[2]and int(a[3])==int(old[4]),p
    oldva,newva=a[1],a[2];relative=float(one(r'\[\s*([\d.]+)\]\s*KEXEC_FIRST_TOKEN')[1])
   pause=d['markers']['KEXEC_FIRST_TOKEN']-d['markers']['KEXEC_REQUEST_QUIESCE_BEGIN']
   assert abs(pause-d['request_pause_seconds'])<1e-9,p
   row=dict(profile=profile,receiver=receiver,emitted=emitted,block=p.parent.parent.name,raw=str(p.parent),pause_s=pause,kexec_s=d['first_token_seconds'],target_first_s=relative,snapshot_ms=int(old[7])/1e6,arena_bytes=int(old[4]),state_fnv=old[6],old_gpu_va=oldva,new_gpu_va=newva,producer_image_sha256=d['image_sha256'],target_image_sha256=d['target_image_sha256'])
   for name in ('client-entry','image-validated','state-validated','cu-init','context-created','cubin-loaded','weights-ready','state-ready','persistent-launched'):row[name+'_s']=phase[name]/1e9 if name in phase else ''
   init=re.search(r'\[\s*([\d.]+)\]\s*Run /init as init process',target)
   row['linux_init_s']=float(init[1])if init else ''
   assert bool(init)==(receiver=='linux'),p
   for name,pattern in [('initrd_unpack_start_s',r'Unpacking initramfs'),('initrd_free_s',r'Freeing initrd memory'),('module_ready_s',r'NVRM: loading NVIDIA UNIX Open Kernel Module')]:
    m=re.search(r'\[\s*([\d.]+)\]\s*'+pattern,target);row[name]=float(m[1])if m else ''
   if receiver=='linux':assert row['initrd_unpack_start_s']!=''and row['initrd_free_s']!='',p
   mounted=re.search(r'EXT4-fs \(vdb\): mounted filesystem ([0-9a-f-]+) ro',target)
   if profile=='diskroot':assert mounted and mounted[1]==root_uuid,p
   else:assert not mounted,p
   row['root_fs_uuid']=mounted[1]if mounted else ''
   freed=re.search(r'Freeing initrd memory: (\d+)K',target);row['initrd_free_kib']=int(freed[1])if freed else ''
   if receiver=='linux':
    packed=b/('root/linux-init.cpio.gz'if profile=='diskroot'else'disk/linux-init.cpio.gz')
    assert freed and abs(int(freed[1])*1024-packed.stat().st_size)<=8192,p
   rows.append(row)
assert len(rows)==15
assert len({r['producer_image_sha256']for r in rows})==1
for emitted in (8,32):assert len({r['state_fnv']for r in rows if r['emitted']==emitted})==1
for receiver in ('linux','modelos'):assert len({r['target_image_sha256']for r in rows if r['receiver']==receiver})==1
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print('receiver emitted n pause_median_s min_s max_s kexec_median_s',file=sys.stderr)
for n in (8,32):
 med={}
 for receiver in ('linux','modelos'):
  rs=[r for r in rows if r['emitted']==n and r['profile']==receiver];xs=[r['pause_s']for r in rs];med[receiver]=statistics.median(xs)
  print(receiver,n,len(rs),f'{med[receiver]:.6f}',f'{min(xs):.6f}',f'{max(xs):.6f}',f'{statistics.median(r["kexec_s"]for r in rs):.6f}',file=sys.stderr)
 print('linux/modelos_median_pause_ratio',n,f'{med["linux"]/med["modelos"]:.6f}',file=sys.stderr)
xs=[r['pause_s']for r in rows if r['profile']=='diskroot'];reference=[r['pause_s']for r in rows if r['profile']=='modelos'and r['emitted']==8]
print('diskroot',8,len(xs),f'{statistics.median(xs):.6f}',f'{min(xs):.6f}',f'{max(xs):.6f}',file=sys.stderr)
print('diskroot/modelos_median_pause_ratio',8,f'{statistics.median(xs)/statistics.median(reference):.6f}',file=sys.stderr)
ps=list((b/'corrupt').glob('*/result.json'));assert len(ps)==1
p=ps[0];d=json.loads(p.read_text());target=(p.parent/'boot.log').read_text(errors='replace').split('KEXEC_EXEC_BEGIN')[-1]
assert d['request_rejected']and not d['pass']and d['qemu_exit']==0 and not d['needs_host_reboot']
assert 'reason=state-fnv'in target and 'REQUEST_CUDA cuInit'not in target and 'KEXEC_REQUEST_TOKEN'not in target
assert d['after']['0000:02:00.0']['vendor']=='0x10de'
print('LINUX_CORRUPTED_STATE_REJECTED_BEFORE_CUDA_INIT',file=sys.stderr)
