"""Decode loss-checked native GSP promotion witnesses; never replay raw addresses."""
import hashlib,json,re,struct,sys
from pathlib import Path
name=sys.argv[1];assert re.fullmatch('[a-z0-9-]+',name)
root=Path('/workspaces/traces/l2/native');log=root/f'l1-replay-{name}.log'
text=log.read_text();packets={};lengths={}
for n,size in re.findall(r'L2_PROMOTE_PACKET index=(\d+) bytes=(\d+)',text):lengths[int(n)]=int(size)
for n,off,h in re.findall(r'L2_PROMOTE_HEX index=(\d+) offset=(\d+) data=([0-9a-f]+)',text):
 b=packets.setdefault(int(n),bytearray());assert len(b)==int(off);b.extend(bytes.fromhex(h))
assert lengths and set(lengths)==set(packets)
parsed=[]
for n,b in sorted(packets.items()):
 assert len(b)==lengths[n]==632 and struct.unpack_from('<I',b,12)[0]==76
 assert struct.unpack_from('<I',b,40)[0]==0x2080012b
 q=b[72:];engine,client,chid,channel_client,channel,virtual,va,size,count,_=struct.unpack_from('<6I2Q2I',q)
 assert count<=16
 entries=[]
 for i in range(count):
  pa,gva,nbytes,attr,kind,init,nonmapped=struct.unpack_from('<QQQIHBB',q,48+i*32)
  entries.append(dict(id=kind,bytes=nbytes,phys_attr=attr,initialize=init,nonmapped=nonmapped,gpu_physical=pa,gpu_virtual=gva))
 parsed.append(dict(index=n,sha256=hashlib.sha256(b).hexdigest(),engine=engine,client=channel_client,channel=channel,entries=entries))
normalized=[dict(engine=p['engine'],entries=[{k:v for k,v in e.items() if k not in ('gpu_physical','gpu_virtual')} for e in p['entries']]) for p in parsed]
out=dict(run=name,log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),packets=parsed,candidate_static=normalized,
 caveat='Sent packets only. GPU acceptance requires the independent cubin and teardown gates; PA/VA/handles are current-boot witnesses.')
p=root/name/'context.json';assert p.parent.exists();p.write_text(json.dumps(out,indent=2)+'\n')
print(p)
for x in parsed:print('CONTEXT',x['index'],'client',hex(x['client']),'channel',hex(x['channel']),'entries',[(e['id'],e['bytes'],e['phys_attr'],e['initialize'],e['nonmapped']) for e in x['entries']])
