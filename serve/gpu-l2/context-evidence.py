"""Compare typed GPU_PROMOTE_CTX inputs, preserving addresses as dynamic witnesses."""
import hashlib,json,re,struct,sys
from pathlib import Path
base=Path('/workspaces/traces/l2')
def extract(name):
 assert re.fullmatch('[a-zA-Z0-9_-]+',name)
 promotions=[];clients=[];serial=0
 with (base/name/'tape.bin').open('rb') as f:
  while h:=f.read(32):
   assert len(h)==32
   seq,_,_,kind,n=struct.unpack('<QQQII',h);assert seq==serial+1;serial=seq
   b=f.read(n);assert len(b)==n
   if kind!=1 or n<64:continue
   fn=struct.unpack_from('<I',b,12)[0]
   if fn==103 and struct.unpack_from('<I',b,44)[0]==0xcec0:
    clients.append(struct.unpack_from('<I',b,32)[0])
   if fn==76 and n>=120 and struct.unpack_from('<I',b,40)[0]==0x2080012b:
    q=b[72:];head=struct.unpack_from('<6I2Q2I',q)
    assert head[8]<=16 and len(q)>=48+head[8]*32
    entries=[]
    for i in range(head[8]):
     pa,va,size,attr,id,init,nonmapped=struct.unpack_from('<QQQIHBB',q,48+i*32)
     entries.append(dict(buffer_id=id,bytes=size,phys_attr=attr,initialize=init,nonmapped=nonmapped,gpu_physical=pa,gpu_virtual=va))
    promotions.append(dict(serial=seq,engine=head[0],client=head[3],channel=head[4],entries=entries))
 assert clients
 chosen=clients[0];promotions=[p for p in promotions if p['client']==chosen]
 assert promotions
 normalized=[{'engine':p['engine'],'entries':[{k:v for k,v in e.items() if k not in ('gpu_physical','gpu_virtual')} for e in p['entries']]} for p in promotions]
 return dict(run=name,client=chosen,packets=promotions,candidate_static=normalized,candidate_static_sha256=hashlib.sha256(json.dumps(normalized,sort_keys=True).encode()).hexdigest())
if __name__=='__main__':
 names=sys.argv[1:] or ['joint2','mapped8'];assert len(names)==2
 runs=list(map(extract,names))
 result=dict(runs=runs,same_candidate_static=runs[0]['candidate_static']==runs[1]['candidate_static'],
 caveat='First recorded CEC0 client of this fixed reference; equal shapes are candidate constants for this full-stack workload, not a native no-UVM context layout. Addresses and handles remain live symbols.')
 out=base/('context-'+'-'.join(names)+'.json');out.write_text(json.dumps(result,indent=2)+'\n')
 print(out);print('SAME_CANDIDATE_STATIC',result['same_candidate_static'])
 for r in runs:print(r['run'],'packets',len(r['packets']),'sha256',r['candidate_static_sha256'])
