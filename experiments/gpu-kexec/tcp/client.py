#!/usr/bin/env python3
"""External MOS1 recovery client: retain sequence state, reconnect and deduplicate."""
import json,socket,struct,time
from pathlib import Path
MAGIC=0x31534f4d;HEADER=struct.Struct('<4I')
ROOT=Path(__file__).resolve().parents[3]
GOLD=json.loads((ROOT/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((ROOT/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][:1]
def run(host,port,output,zero_ns,stop):
 result={'events':[],'output_ids':[[]for _ in GOLD],'acks':[0]*6,'pass':False};deadline=time.monotonic()+300
 def event(kind,**kw):
  row=dict(kind=kind,t_ns=time.monotonic_ns()-zero_ns,**kw);result['events'].append(row);return row
 def exact(s,n):
  b=b''
  while len(b)<n:
   v=s.recv(n-len(b))
   if not v:raise EOFError('peer closed')
   b+=v
  return b
 def send(s,op,id,value,payload=b''):s.sendall(HEADER.pack(MAGIC,op,id,value)+payload)
 def receive(s):
  f=HEADER.unpack(exact(s,16));assert f[0]==MAGIC;return f[1:]
 def connect(phase):
  while not stop.is_set()and time.monotonic()<deadline:
   s=None;begin=time.monotonic_ns()
   try:
    s=socket.create_connection((host,port),timeout=.5);s.settimeout(.1);s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    send(s,5,0,0);assert receive(s)==(17,0,2);s.settimeout(3)
    event('connected',phase=phase,elapsed_ns=time.monotonic_ns()-begin);return s
   except (OSError,EOFError,AssertionError)as exc:
    if s:s.close()
    event('connect_retry',phase=phase,error=type(exc).__name__);time.sleep(.01)
  raise TimeoutError('recovery connect deadline or controller stopped')
 try:
  with connect('source')as s:
   for c,tc in enumerate(GOLD):
    id=c+1;send(s,1,id,len(tc['input_ids']),struct.pack('<I',len(tc['output_ids']))+struct.pack('<%dI'%len(tc['input_ids']),*tc['input_ids']))
    for seq in range(32):
     assert receive(s)==(20,id,seq);token=struct.unpack('<I',exact(s,4))[0];assert token==tc['output_ids'][seq]
     result['output_ids'][c].append(token);event('token',phase='source',id=id,seq=seq,token=token,duplicate=False)
    ack=31 if c==0 else 32;send(s,6,id,ack);result['acks'][c]=ack;event('ack',phase='source',id=id,value=ack)
   assert receive(s)==(21,0,1);event('handoff_received')
  # Same path in both successors; stale generation cannot submit to the GPU.
  with connect('stale_generation')as s:
   send(s,8,1,result['acks'][0],struct.pack('<I',2));assert receive(s)==(18,1,116);event('stale_generation_rejected')
  dropped=False
  for c,tc in enumerate(GOLD):
   id=c+1;complete=False
   while not complete:
    with connect('resume')as s:
     send(s,8,id,result['acks'][c],struct.pack('<I',1));event('resume_sent',id=id,ack=result['acks'][c])
     while True:
      op,reply,value=receive(s);assert reply==id
      if op==17:assert value==0;complete=True;event('done',id=id);break
      assert op==20;seq=value;token=struct.unpack('<I',exact(s,4))[0];seen=result['output_ids'][c]
      assert seq<=len(seen)and token==tc['output_ids'][seq]
      duplicate=seq<len(seen)
      if duplicate:assert seen[seq]==token
      else:seen.append(token)
      event('token',phase='receiver',id=id,seq=seq,token=token,duplicate=duplicate)
      if c==0 and seq==32 and not duplicate and not dropped:
       dropped=True;event('drop_before_ack',id=id,seq=seq);break
      send(s,6,id,seq+1);result['acks'][c]=seq+1;event('ack',phase='receiver',id=id,value=seq+1)
   assert result['output_ids'][c]==tc['output_ids']
  result['pass']=True
 except BaseException as e:result['error']=repr(e)
 finally:
  event('client_finished');Path(output).write_text(json.dumps(result,indent=2)+'\n')
 return result
