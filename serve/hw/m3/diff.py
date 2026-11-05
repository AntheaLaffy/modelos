#!/usr/bin/env python3
"""Bounds-check a new fixed-RAM producer pair; never certify replay by equality."""
import argparse,collections,hashlib,json,struct
from pathlib import Path
HEADER=struct.Struct('<QQQII')
RANGES=[(0x40000000,512<<20),(0x400000000,2<<30)]
def owned(pa):return any(base<=pa<base+size for base,size in RANGES)
def load(path):
 counts=collections.Counter();alloc=[];rpc=[];mmio=[];markers=[];pages=[];snapshots=[];frames=[];resources=[];previous=0;cpu_write_bytes=0;input_snapshot_bytes=0;sha=hashlib.sha256()
 with path.open('rb')as f:
  while True:
   h=f.read(HEADER.size)
   if not h:break
   assert len(h)==HEADER.size
   seq,time,address,kind,size=HEADER.unpack(h);assert seq==previous+1 and size<=512<<20;(previous:=seq)
   data=f.read(size);assert len(data)==size;sha.update(h);sha.update(data);counts[kind]+=1
   if kind==13:
    assert size==32 and owned(address);alloc.append((address,*struct.unpack('<4Q',data)))
   elif kind==8:
    assert size==16;cpu,physical=struct.unpack('<QQ',data);pages.append(physical)
   elif kind in(1,2,9,10):rpc.append((kind,data))
   elif kind in(3,4):mmio.append((kind,address,data))
   elif kind==11:markers.append((seq,data.decode(errors='replace')))
   elif kind==15:snapshots.append(dict(serial=seq,physical=address,bytes=size,sha256=hashlib.sha256(data).hexdigest()))
   elif kind==16:frames.append((address,data))
   elif kind==18:resources.append(list(struct.unpack('<24Q',data)))
   elif kind==20:cpu_write_bytes+=size
   elif kind==22:input_snapshot_bytes+=size
 return dict(bytes=path.stat().st_size,sha256=sha.hexdigest(),records=previous,kinds=dict(counts),alloc=alloc,rpc=rpc,mmio=mmio,markers=markers,physical_pages=len(pages),outside_arena_pages=sorted(set(x for x in pages if not owned(x))),boot_ram_chunks=snapshots,frames=frames,resources=resources,cpu_write_bytes=cpu_write_bytes,input_snapshot_bytes=input_snapshot_bytes)
def main():
 p=argparse.ArgumentParser();p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();x,y=load(a.left),load(a.right)
 summary={};hidden={'alloc','rpc','mmio','boot_ram_chunks','frames'}
 for label,row in [('a',x),('b',y)]:summary[label]={k:v for k,v in row.items()if k not in hidden};summary[label]['boot_ram_snapshot_bytes']=sum(r['bytes']for r in row['boot_ram_chunks'])
 summary.update(replay_qualified=False,checkpoint_a=False,allocation_order_equal=x['alloc']==y['alloc'],allocation_count=[len(x['alloc']),len(y['alloc'])],allocation_common_prefix=0,rpc_order_equal=[(k,int.from_bytes(d[12:16],'little')if k in(1,2)else None,len(d))for k,d in x['rpc']]==[(k,int.from_bytes(d[12:16],'little')if k in(1,2)else None,len(d))for k,d in y['rpc']],same_rpc_bytes=0,changed_rpc=[],mmio_common_prefix=0)
 for left,right in zip(x['alloc'],y['alloc']):
  if left!=right:break
  summary['allocation_common_prefix']+=1
 for i,((k,left),(j,right))in enumerate(zip(x['rpc'],y['rpc'])):
  if k==j and left==right:summary['same_rpc_bytes']+=1
  else:summary['changed_rpc'].append(dict(index=i,kinds=[k,j],sizes=[len(left),len(right)],changed_word_offsets=[off for off in range(0,min(len(left),len(right)),4)if left[off:off+4]!=right[off:off+4]]))
 for left,right in zip(x['mmio'],y['mmio']):
  if left!=right:break
  summary['mmio_common_prefix']+=1
 summary['transport_pages']=[sum(len(d)//4096 for k,d in r['frames'])for r in (x,y)]
 summary['same_transport_frames']=sum(l==r for l,r in zip(x['frames'],y['frames']))
 summary['direct_resources_equal']=x['resources']==y['resources']
 summary['remaining']=['Compile ordered boot RAM/MMIO/poll/RPC plan, with reply-derived fields','Prove capture coverage beyond common RM macros','Build and run a consumer with nv-kernel.o absent','Then exact Qwen B1/B64 and same-boundary cold time/text bytes']
 a.output.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items()if k!='changed_rpc'},indent=2))
if __name__=='__main__':main()
