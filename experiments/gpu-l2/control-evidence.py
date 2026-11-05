"""Index/reassemble GSP controls using the pinned SDK; never qualify replay."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
BASE=Path('/workspaces/traces/l2')
def read_tape(run):
 assert re.fullmatch('[a-z0-9-]+',run)
 root=BASE/run;hasher=hashlib.sha256();serial=size=0;header=struct.Struct('<QQQII')
 items={1:[],2:[]};pending={};continuations=collections.Counter()
 with (root/'tape.bin').open('rb') as stream:
  while raw:=stream.read(header.size):
   assert len(raw)==header.size
   seq,_,_,kind,n=header.unpack(raw);assert seq==serial+1;serial=seq
   data=stream.read(n);assert len(data)==n
   hasher.update(raw);hasher.update(data);size+=header.size+n
   if kind not in (1,2):continue
   assert n>=32
   fn=struct.unpack_from('<I',data,12)[0];rpcseq=struct.unpack_from('<I',data,24)[0]
   if fn==76:
    assert kind not in pending and n>=72
    cmd,status,params=struct.unpack_from('<III',data,40)
    item=dict(cmd=cmd,status=status,params=params,header_status=struct.unpack_from('<I',data,16)[0],payload=bytearray(data[32:]),sequence=rpcseq)
    assert len(item['payload'])<=40+params
    items[kind].append(item)
    if len(item['payload'])<40+params:pending[kind]=item
   elif fn==71 and kind in pending:
    item=pending[kind];assert rpcseq==item['sequence']+1
    item['sequence']=rpcseq;item['payload'].extend(data[32:]);continuations[kind]+=1
    assert len(item['payload'])<=40+item['params']
    if len(item['payload'])==40+item['params']:del pending[kind]
 assert not pending,'missing control continuation'
 c=dict(x.split('=') for x in (root/'counters.txt').read_text().split());assert c['dropped']=='0' and c['frozen']=='1' and int(c['records'])==serial and int(c['bytes'])==size
 return items,hasher.hexdigest(),dict(continuations)
def main():
 p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--native',action='store_true');p.add_argument('--driver-tree',default='/workspaces/l2/reproduce/nvidia');a=p.parse_args();assert re.fullmatch('[a-z0-9-]+',a.run)
 names=collections.defaultdict(set)
 for h in (Path(a.driver_tree)/'src/common/sdk/nvidia/inc').rglob('*.h'):
  for name,value in re.findall(r'^#define\s+(\w+_CTRL_CMD_\w+)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\s*\)?\s*(?:/[^\n]*)?$',h.read_text(errors='replace'),re.M):names[int(value,16)].add(name)
 rows={};fragments={}
 if a.native:
  root=BASE/'native'/a.run;d=json.loads((root/'summary.json').read_text());assert d['passed'] and d['control_counts'],'this variant predates opcode instrumentation or failed'
  rows={c['cmd']:dict(c) for c in d['control_counts']};digest=d['boot_sha256']
  rpc=next(x for x in d['rpc_counts'] if 'id=76 ' in x);expected=re.search(r'sends=(\d+) replies=(\d+)',rpc)
  assert sum(c['sends'] for c in rows.values())==int(expected[1]);assert sum(c['replies'] for c in rows.values())==int(expected[2])
  source='accepted native boot log; opcode metadata only, not payload snapshots'
 else:
  root=BASE/a.run;items,digest,fragments=read_tape(a.run)
  for kind in (1,2):
   for item in items[kind]:
    cmd=item['cmd'];params=item['params'];c=rows.setdefault(cmd,dict(cmd=cmd,sends=0,replies=0,failed=0,params_min=params,params_max=params))
    c['params_min']=min(c['params_min'],params);c['params_max']=max(c['params_max'],params);c['sends' if kind==1 else 'replies']+=1
    if kind==2 and (item['status'] or item['header_status']):c['failed']+=1
  source='full-stack stock-guest tape; control continuation records reassembled'
 for cmd,c in rows.items():c['cmd_hex']=hex(cmd);c['sdk_names']=sorted(names[cmd])
 d=dict(run=a.run,source=source,source_sha256=digest,reassembled_continuations=fragments,opcodes=len(rows),sends=sum(c['sends'] for c in rows.values()),replies=sum(c['replies'] for c in rows.values()),controls=sorted(rows.values(),key=lambda c:(-c['sends'],c['cmd'])),caveat='Equal opcode/size is not equal payload semantics. Handles, addresses, replies and device state remain live dependencies; failed replies can be tolerated feature probes.')
 out=root/'controls.json';out.write_text(json.dumps(d,indent=2)+'\n');print(out)
 for c in d['controls']:print(c['cmd_hex'],c['sends'],c['replies'],c['failed'],c['params_min'],c['params_max'],','.join(c['sdk_names']) or 'unknown')
if __name__=='__main__':main()
