"""Validate live GSP queue allocation/PTEs against structural stock recordings.

The recorded addresses are evidence, never replay inputs. FNV1a covers the
actual 4-KiB initial page table, before the command queue header is created.
"""
import argparse,hashlib,json,re,runpy,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('variant');p.add_argument('--output',type=Path,required=True)
a=p.parse_args();assert re.fullmatch('[a-z0-9-]+',a.variant)
root=Path('/workspaces/traces/l2')
read=runpy.run_path(str(Path(__file__).with_name('control-evidence.py')))['read_tape']
def fnv(data):
 h=14695981039346656037
 for b in data:h=((h^b)*1099511628211)&((1<<64)-1)
 return h
stock=[]
for run in ('dma1','mapped8'):
 _,digest,_=read(run);snapshots=[]
 with (root/run/'tape.bin').open('rb') as f:
  while h:=f.read(32):
   serial,_,address,kind,n=struct.unpack('<QQQII',h);data=f.read(n)
   if kind==5:snapshots.append((serial,address,data))
 assert len(snapshots)==1
 serial,address,data=snapshots[0];assert len(data)==528384
 pt=list(struct.unpack('<129Q',data[:1032]))
 assert pt[0]==address and all(x%4096==0 for x in pt)
 assert not any(data[1032:4096])
 stock.append(dict(run=run,tape_sha256=digest,serial=serial,bytes=len(data),
   entries=len(pt),table_bytes=4096,command_bytes=262144,status_bytes=262144,
   dma_base=address,dma_pages=pt,contiguous=all(x==address+4096*i for i,x in enumerate(pt)),
   page_table_sha256=hashlib.sha256(data[:4096]).hexdigest(),
   command_header_first_32=data[4096:4128].hex(),snapshot_sha256=hashlib.sha256(data).hexdigest()))
r=root/'native'/a.variant;s=json.loads((r/'summary.json').read_text())
assert s['passed'] and s['counts']['overflow']==0
log=(r/'boot.log').read_text()
m=re.findall(r'L2_QUEUE_OWNER bytes=(\d+) entries=(\d+) prefix=(\d+) allocation_bytes=(\d+) cpu=([0-9a-f]+) dma=(0x[0-9a-f]+) phys=(0x[0-9a-f]+) phys_valid=(\d+) iommu=(\d+) all_zero=(\d+) rm_memdesc=(\d+)',log)
assert len(m)==1
x=m[0];n=dict(bytes=int(x[0]),entries=int(x[1]),prefix=int(x[2]),allocation_bytes=int(x[3]),cpu=int(x[4],16),dma=int(x[5],16),phys=int(x[6],16),phys_valid=int(x[7]),iommu=int(x[8]),all_zero=int(x[9]),rm_memdesc=int(x[10]))
assert n['bytes']==528384 and n['entries']==129 and n['allocation_bytes']==n['bytes']+n['prefix'] and n['prefix']%4096==0 and n['all_zero']==1 and n['rm_memdesc']==0
backing=None
b=re.findall(r'L2_QUEUE_BACKING allocation_cpu=([0-9a-f]+) allocation_dma=(0x[0-9a-f]+) prefix=(\d+) bytes=(\d+)',log)
if n['prefix']:
 assert len(b)==1,'displaced queue lacks original allocation witness'
if b:
 assert len(b)==1
 x=b[0];backing=dict(cpu=int(x[0],16),dma=int(x[1],16),prefix=int(x[2]),bytes=int(x[3]))
 assert backing['prefix']==n['prefix'] and backing['bytes']==n['allocation_bytes']
 assert backing['cpu']+n['prefix']==n['cpu'] and backing['dma']+n['prefix']==n['dma']
pages=[]
for i,dma,phys,valid in re.findall(r'L2_QUEUE_PAGE index=(\d+) dma=(0x[0-9a-f]+) phys=(0x[0-9a-f]+) phys_valid=(\d+)',log):
 assert int(i)==len(pages)
 row=dict(index=int(i),dma=int(dma,16),phys=int(phys,16),phys_valid=int(valid))
 assert row['dma']==n['dma']+4096*row['index']
 pages.append(row)
assert len(pages)==n['entries']
q=re.findall(r'L2_QUEUE_PUBLISH table_bytes=(\d+) cmd_bytes=(\d+) status_bytes=(\d+) entries=(\d+) first=(0x[0-9a-f]+) last=(0x[0-9a-f]+) fnv1a=(0x[0-9a-f]+) table_ok=(\d+) rest_zero=(\d+)',log)
assert len(q)==1
x=q[0];publish=dict(table_bytes=int(x[0]),command_bytes=int(x[1]),status_bytes=int(x[2]),entries=int(x[3]),first=int(x[4],16),last=int(x[5],16),fnv1a=int(x[6],16),table_ok=int(x[7]),rest_zero=int(x[8]))
assert (publish['table_bytes'],publish['command_bytes'],publish['status_bytes'],publish['entries'],publish['table_ok'],publish['rest_zero'])==(4096,262144,262144,129,1,1)
assert publish['first']==pages[0]['dma'] and publish['last']==pages[-1]['dma']
table=struct.pack('<129Q',*[x['dma'] for x in pages])+bytes(4096-1032)
assert fnv(table)==publish['fnv1a']
assert 'L1_RM_FREE status=0x00000000' in log and 'L1_RM_PROBE_FAIL' not in log
out=dict(variant=a.variant,driver=s['driver_commit'],kernel=s['kernel_commit'],boot_sha256=s['boot_sha256'],stock=stock,native=n,backing=backing,pages=pages,publish=publish,
 page_table_sha256=hashlib.sha256(table).hexdigest(),
 rpc_counts=s['rpc_counts'],register_set_sha256=s['register_set_sha256'],
 classification=dict(structural='129 self-inclusive 4-KiB PTEs; 4-KiB table plus two 256-KiB queues; remaining initial bytes zero. Stock command-header creation is retained.',
 dynamic='DMA API device address, CPU mapping and page table entries. CPU physical addresses are reported only where virt_addr_valid permits. No recorded address is copied.',
 bookkeeping='Linux owner record and PCI reference are CPU-only. They replace one RM shared-memory descriptor, mapping and allocation path, not all RM memory objects.'),
 limitations=['Guest has no emulated IOMMU; VFIO host mappings are not inferred from guest physical equality.','Firmware boot and queue transport/timeout/event handling still use built-in RM.','Workload/root teardown does not exercise PCI-remove/GSP-queue destruction.','No allocator-failure or GPU recovery qualification.'])
a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output)
