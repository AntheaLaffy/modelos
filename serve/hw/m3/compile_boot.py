#!/usr/bin/env python3
"""Compile the captured FSP boot prefix, stopping at the first live GSP event.

This is a diagnostic consumer stage, not M3(a). Firmware remains a local build
input. Consecutive read-only intervals become final-value polls, not timed
playback. Secure/system timer reads are typed and never compared to old time.
"""
import argparse,collections,hashlib,json,struct
from pathlib import Path
H=struct.Struct('<QQQII');O=struct.Struct('<IIQQ')
TIMERS={0x118f54,0x118f58,0x9400,0x9410}
def records(path):
 with path.open('rb')as f:
  serial=0
  while h:=f.read(H.size):
   s,t,a,k,n=H.unpack(h);assert s==serial+1;serial=s
   d=f.read(n);assert len(d)==n
   yield s,t,a,k,d
def compile(tape,out):
 out.parent.mkdir(parents=True,exist_ok=True);stats=collections.Counter();reads={};ops=0
 with out.open('wb')as f:
  def op(k,a=0,v=0,d=b''):
   nonlocal ops
   f.write(O.pack(k,len(d),a,v));f.write(d);stats[str(k)]+=1;ops+=1
  def flush():
   for a,(v,count)in reads.items():
    # Single reads often derive later literal writes rather than gate progress.
    # Queue/FSP ready loops are repeated. Do not wait for past time/counters.
    if count>1 and a not in TIMERS:op(2,a,v)
   reads.clear()
  for s,t,a,k,d in records(tape):
   if k==3:
    v,=struct.unpack('<I',d)
    # FSP EMEMD is an auto-incrementing read port. Each read consumes one
    # word; it must never be treated as a retryable status register.
    if a==0x8f2ac4:flush();op(7,a,v);continue
    old=reads.get(a,(0,0));reads[a]=(v,old[1]+1);continue
   if k in (4,5,15,9,2):flush()
   if k==4:
    v,=struct.unpack('<I',d)
    if a==0x118df8:op(6) # live wallclock minus secure GPU timer, both words
    elif a!=0x118df4:op(1,a,v)
   elif k in(5,15):op(3,a,0,d)
   elif k==9:op(4,a,0,d)
   elif k==2:
    op(5,a,0,d);break
  else:raise ValueError('No first GSP event')
  op(0)
 meta=dict(role='RM-free FSP/GSP first-event diagnostic; not cubin checkpoint',
           input_sha256=hashlib.sha256(tape.read_bytes()).hexdigest(),
           operations=ops,op_counts=stats,bytes=out.stat().st_size)
 out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n');return meta
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tape',type=Path);p.add_argument('output',type=Path);a=p.parse_args();print(json.dumps(compile(a.tape,a.output)))
