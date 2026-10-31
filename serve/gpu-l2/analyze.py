"""Validate tapes and compare the two cold boots; never treat equality as proof of replay."""
import collections,hashlib,json,struct
from pathlib import Path
HEADER=struct.Struct('<QQQII')
def load(path):
 data=path.read_bytes();off=0;counts=collections.Counter();rpc=[];mmio=[];sizes=[];seq=0
 while off<len(data):
  assert off+HEADER.size<=len(data),(path,off)
  serial,time,address,kind,n=HEADER.unpack_from(data,off);off+=HEADER.size
  assert serial==seq+1 and off+n<=len(data),(path,serial,seq,off,n)
  seq=serial;payload=data[off:off+n];off+=n;counts[kind]+=1
  if kind in (1,2):
   assert n>=32,(kind,n)
   words=struct.unpack_from('<8I',payload)
   rpc.append({'direction':kind,'function':words[3],'sequence':words[6],'status':words[4],
               'bytes':n,'sha256':hashlib.sha256(payload).hexdigest(),
               'payload_sha256':hashlib.sha256(payload[32:]).hexdigest()})
  elif kind in (3,4):mmio.append((kind,address,int.from_bytes(payload,'little')))
  elif kind==5:sizes.append({'physical':address,'bytes':n,'sha256':hashlib.sha256(payload).hexdigest()})
 return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),records=seq,counts=dict(counts),rpc=rpc,mmio=mmio,queues=sizes)
a,b=[load(Path('/workspaces/traces/l2')/r/'tape.bin') for r in ('run1','run2')]
result={'runs':[{k:v for k,v in x.items() if k not in ('rpc','mmio')} for x in (a,b)],
 'rpc_function_counts':[dict(collections.Counter((str(t['direction'])+':'+str(t['function'])) for t in x['rpc'])) for x in (a,b)],
 'same_rpc_order':[ (x['direction'],x['function']) for x in a['rpc']]==[(x['direction'],x['function']) for x in b['rpc']],
 'mmio_common_prefix_equal':0,'same_rpc_payloads_at_same_index':0,
 'capture_complete':False,'replay_qualified':False,
 'gaps':['GMCAPI replies not yet instrumented','direct MMIO macros can bypass osDev accessors','WPR/bootstrap metadata and general DMA allocation contents not captured','no explicit dropped-event footer in these initial tapes']}
for x,y in zip(a['mmio'],b['mmio']):
 if x!=y:break
 result['mmio_common_prefix_equal']+=1
for x,y in zip(a['rpc'],b['rpc']):
 if (x['direction'],x['function'],x['payload_sha256'])==(y['direction'],y['function'],y['payload_sha256']):result['same_rpc_payloads_at_same_index']+=1
out=Path('/workspaces/traces/l2/analysis.json');out.write_text(json.dumps(result,indent=2)+'\n')
for name,x in [('run1',a),('run2',b)]:
 (out.parent/name/'rpc-index.json').write_text(json.dumps(x['rpc'],indent=2)+'\n')
print(json.dumps(result,indent=2))
