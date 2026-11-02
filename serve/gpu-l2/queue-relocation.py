"""Compare checked live queue allocations; addresses are not replay constants."""
import argparse,json,struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline');p.add_argument('candidates',nargs='+')
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path('/workspaces/traces/l2/native')
def read(tag):
 d=root/tag;s=json.loads((d/'summary.json').read_text());e=json.loads((d/'queue-evidence.json').read_text())
 assert s['passed'] and s['counts']['overflow']==0 and s['boot_sha256']==e['boot_sha256']
 assert s['driver_commit']==e['driver'] and s['kernel_commit']==e['kernel']
 assert len(e['pages'])==129 and e['publish']['table_ok']==e['publish']['rest_zero']==1
 return s,e
bs,be=read(a.baseline);assert be['native']['prefix']==0
rows=[]
for tag in a.candidates:
 s,e=read(tag);n=e['native'];b=e['backing'];assert n['prefix']==65536 and b
 assert n['dma']==b['dma']+65536 and n['cpu']==b['cpu']+65536
 assert n['bytes']==be['native']['bytes']==528384 and n['allocation_bytes']==593920
 assert s['rpc_counts']==bs['rpc_counts'] and s['register_set_sha256']==bs['register_set_sha256']
 for k in ('cpu_created','cpu_classes','gpu_alloc_ok','gpu_alloc_failed'):assert s[k]==bs[k],(tag,k)
 old=[x['dma'] for x in be['pages']];new=[x['dma'] for x in e['pages']]
 assert len(old)==len(new)==129 and all(x!=y for x,y in zip(old,new))
 assert all(x==n['dma']+4096*j for j,x in enumerate(new))
 assert e['page_table_sha256']!=be['page_table_sha256']
 x=struct.pack('<129Q',*old);y=struct.pack('<129Q',*new)
 rows.append(dict(variant=tag,driver=s['driver_commit'],boot_sha256=s['boot_sha256'],
    original_allocation_dma=b['dma'],queue_dma=n['dma'],prefix=65536,
    delta_from_baseline_queue=n['dma']-be['native']['dma'],changed_pte_slots=129,
    changed_pte_bytes=sum(x!=y for x,y in zip(x,y)),page_table_sha256=e['page_table_sha256'],
    rpc_requests=s['counts']['sends'],rpc_replies_events=s['counts']['replies'],
    cpu_creations=s['cpu_created'],cpu_classes=s['cpu_classes'],gsp_class_allocations=s['gpu_alloc_ok'],
    register_offsets=s['register_offsets'],register_set_sha256=s['register_set_sha256'],host_after=s['host_after']))
d=dict(baseline=a.baseline,baseline_queue_dma=be['native']['dma'],baseline_table_sha256=be['page_table_sha256'],
 candidates=rows,qualification='The GSP command/status queue and its self-inclusive page table work with deliberately displaced live DMA addresses for this fixed cubin workload.',
 retained='Firmware/WPR/FSP/GSP bootstrap, transport, GPU page tables and memory/context services still use built-in RM.',
 limitations=['No arbitrary scatter/gather queue layout or emulated IOMMU qualification.','No fault/recovery, queue destruction/PCI removal, physical power cycle, Qwen or throughput qualification.','Prefix RAM is an experiment overhead, not a production memory-footprint reduction.'])
a.output.write_text(json.dumps(d,indent=2)+'\n');print(a.output)
