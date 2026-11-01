"""Bounds-check tapes and classify observations; equality never certifies replay."""
import collections,hashlib,json,struct,sys,re
from pathlib import Path
HEADER=struct.Struct('<QQQII')
BASE=Path('/workspaces/traces/l2')
def load(run):
 path=BASE/run/'tape.bin';data=path.read_bytes();off=0;counts=collections.Counter();rpc=[];mmio=[];sizes=[];seq=0;marks=[];pages=[];snapshot=0
 while off<len(data):
  assert off+HEADER.size<=len(data),(path,off)
  serial,time,address,kind,n=HEADER.unpack_from(data,off);off+=HEADER.size
  assert serial==seq+1 and off+n<=len(data),(path,serial,seq,off,n)
  seq=serial;payload=data[off:off+n];off+=n;counts[kind]+=1
  if kind in (1,2):
   assert n>=32,(kind,n)
   words=struct.unpack_from('<8I',payload)
   rpc.append({'direction':kind,'function':words[3],'sequence':words[6],'status':words[4],
               'bytes':n,'payload_sha256':hashlib.sha256(payload[32:]).hexdigest(),'payload_hex':payload[32:].hex()})
  elif kind in (3,4):mmio.append((kind,address,int.from_bytes(payload,'little')))
  elif kind==5:sizes.append({'physical':address,'bytes':n,'sha256':hashlib.sha256(payload).hexdigest()})
  elif kind==7:snapshot+=n
  elif kind==8:pages.append(struct.unpack('<QQ',payload)[1])
  elif kind==11:marks.append({'serial':serial,'timestamp_ns':time,'label':payload.decode()})
 counters=BASE/run/'counters.txt'
 if counters.exists():
  c=dict(item.split('=') for item in counters.read_text().split())
  assert int(c['records'])==seq and int(c['bytes'])==len(data) and c['dropped']=='0' and c['frozen']=='1',c
 return dict(run=run,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),records=seq,counts=dict(counts),rpc=rpc,mmio=mmio,queues=sizes,
             markers=marks,system_memory_snapshot_bytes=snapshot,gpu_physical_page_count=len(pages),
             gpu_physical_page_min=min(pages) if pages else None,gpu_physical_page_max=max(pages) if pages else None)
def user_summary(run):
 p=BASE/run/'user.bin'
 if not p.exists():return None
 b=p.read_bytes();off=0;h=struct.Struct('<IIQQQQqII');counts=collections.Counter();errors=collections.Counter();labels=[];maps={};omitted=[]
 while off<len(b):
  magic,kind,seq,a,x,z,res,err,n=h.unpack_from(b,off);off+=h.size
  assert magic==0x31544c4d and off+n<=len(b)
  payload=b[off:off+n];off+=n;counts[kind]+=1
  if kind==5:maps[z]={'id':z,'bytes':x,'prot':struct.unpack_from('<i',payload)[0]}
  if kind==9:
   errors[(err,x)]+=1
   if z in maps:omitted.append(maps[z])
  if kind==7:labels.append([seq,payload.decode()])
 return {'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'counts':dict(counts),'checkpoints':labels,
         'omitted_mappings':omitted,'omissions':[{'error':e,'size_or_argument':n,'count':v} for (e,n),v in errors.items()]}
names=sys.argv[1:] or ['run1','run2'];assert len(names)==2
assert all(n and all(c.isalnum() or c in '_-' for c in n) for n in names)
a,b=[load(r) for r in names]
result={'runs':[{k:v for k,v in x.items() if k not in ('rpc','mmio')} for x in (a,b)],
 'rpc_function_counts':[dict(collections.Counter((str(t['direction'])+':'+str(t['function'])) for t in x['rpc'])) for x in (a,b)],
 'same_rpc_order':[(x['direction'],x['function']) for x in a['rpc']]==[(x['direction'],x['function']) for x in b['rpc']],
 'mmio_common_prefix_equal':0,'same_rpc_payloads_at_same_index':0,'capture_complete':False,'replay_qualified':False,
 'user_snapshots':[user_summary(n) for n in names],
 'unresolved':['per-store events for user mappings/doorbells','omitted mapped user buffers if present','GSP/FSP boot-state provenance and live DMA ownership barriers','typed address/reply dependency graph']}
for x,y in zip(a['mmio'],b['mmio']):
 if x!=y:break
 result['mmio_common_prefix_equal']+=1
for x,y in zip(a['rpc'],b['rpc']):
 if (x['direction'],x['function'],x['payload_sha256'])==(y['direction'],y['function'],y['payload_sha256']):result['same_rpc_payloads_at_same_index']+=1
schema=Path('/workspaces/l2/nvidia/src/nvidia/inc/kernel/vgpu/rpc_global_enums.h').read_text()
functions={int(n,0):name for _,name,n in re.findall(r'X\((\w+),\s*(\w+),\s*(0x[0-9a-fA-F]+|[0-9]+)\)',schema)}
result['changed_rpc_fields']=[]
for x,y in zip(a['rpc'],b['rpc']):
 if (x['direction'],x['function'])!=(y['direction'],y['function']):continue
 if x['payload_hex']==y['payload_hex']:continue
 left,right=bytes.fromhex(x['payload_hex']),bytes.fromhex(y['payload_hex'])
 result['changed_rpc_fields'].append({'direction':x['direction'],'function':x['function'],
  'name':functions.get(x['function'],'unresolved'),'lengths':[len(left),len(right)],
  'payload_byte_offsets':[i for i,(u,v) in enumerate(zip(left,right)) if u!=v]})
out=BASE/('analysis-'+'-'.join(names)+'.json');out.write_text(json.dumps(result,indent=2)+'\n')
for name,x in zip(names,(a,b)):
 (BASE/name/'rpc-index.json').write_text(json.dumps(x['rpc'],indent=2)+'\n')
print(out);print(json.dumps({k:v for k,v in result.items() if k!='rpc_function_counts'},indent=2))
