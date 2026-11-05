#!/usr/bin/env python3
"""Observe completion words of opaque production QMDv5 graphs, without edits."""
from pathlib import Path

def admit(stream,pre,post,packets,decoder):
 abi=Path('/workspaces/src/tinygrad-reference/nv_615.py').read_text()
 for line in ('NVCEC0_QMDV05_00_RELEASE_ENABLE = lambda i: ((288+(i)*16), (288+(i)*16))',
  'NVCEC0_QMDV05_00_DEPENDENT_QMD0_POINTER = (415, 384)',
  'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER = (511, 480)',
  'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE1_ADDR_LOWER = (799, 768)',
  'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE2_ADDR_LOWER = (927, 896)'):assert line in abi
 # Some production copies use transient dependent QMDs whose storage is
 # reused before the post-checkpoint. Resolve each descriptor at its own
 # publication from the original journal spans, never from a bank scan.
 identities={x['old_memory']:i for i,x in enumerate(pre.plan['allocations']) if x['old_memory']}
 pages={};seen=set();releases={};contracts={}
 for launch in stream['setups']+stream['launches']:
  for w in launch['writes']:
   allocation=identities[w['memory']]
   for page in range(w['offset']//4096,(w['offset']+w['bytes']-1)//4096+1):
    pages.setdefault((allocation,page),[]).append(w)
  if launch in stream['setups']:continue
  def descriptor(address):
   allocation,offset=pre.gpu_binding(address,384)
   data=bytearray(pre.read(allocation,offset,384));writes={}
   for page in range(offset//4096,(offset+383)//4096+1):
    for w in pages.get((allocation,page),[]):writes[w['source']]=w
   for w in sorted(writes.values(),key=lambda w:w['source']):
    lo=max(offset,w['offset']);hi=min(offset+384,w['offset']+w['bytes'])
    if lo<hi:
     source=w['source']+lo-w['offset'];data[lo-offset:hi-offset]=pre.raw[source:source+hi-lo]
   return bytes(data)
  todo=[];visited=set();inline={}
  for e in launch['entries']:
   data=bytes.fromhex(e['bytes']);todo.extend((value<<8,None) for sub,method,value in packets.method_packets(data) if method==0x2b4)
   for _,qmd,address in decoder.find_qmd(data,any_geometry=True):
    assert address not in inline or inline[address]==qmd,'inline QMD address overwritten within publication'
    inline[address]=qmd;todo.append((address,qmd))
  while todo:
   address,qmd=todo.pop()
   if address in visited:continue
   visited.add(address);assert len(visited)<=32768
   if qmd is None:qmd=inline[address] if address in inline else descriptor(address)
   seen.add((address,qmd))
   number=int.from_bytes(qmd,'little');bits=lambda hi,lo:(number>>lo)&((1<<(hi-lo+1))-1)
   assert bits(471,468)==5,('unobserved QMD at publication',hex(address),launch['seq'])
   for index,lo in enumerate((480,768,896)):
    if not bits(288+index*16,288+index*16):continue
    target=bits(lo+31,lo)|(bits(lo+56,lo+32)<<32);width=8 if bits(300+index*16,300+index*16) else 4
    initial=pre.gpu(target,width);final=post.gpu(target,width);releases[target]=width
    if initial!=final:contracts[target]=dict(va=target,width=width,before=int.from_bytes(initial,'little'),value=int.from_bytes(final,'little'))
   for index in (0,1):
    if bits(336+index*8,336+index*8):todo.append((bits(415+index*32,384+index*32)<<8,None))
 assert contracts,'no independently observed GPU graph completion'
 return seen,releases,contracts
