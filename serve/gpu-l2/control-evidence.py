"""Index GSP control opcodes using the pinned SDK; no payload is replay-qualified."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--native',action='store_true');p.add_argument('--driver-tree',default='/workspaces/l2/reproduce/nvidia');a=p.parse_args()
assert re.fullmatch('[a-z0-9-]+',a.run)
names=collections.defaultdict(set)
for h in (Path(a.driver_tree)/'src/common/sdk/nvidia/inc').rglob('*.h'):
 for name,value in re.findall(r'^#define\s+(\w+_CTRL_CMD_\w+)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\s*\)?\s*(?:/[^\n]*)?$',h.read_text(errors='replace'),re.M):names[int(value,16)].add(name)
base=Path('/workspaces/traces/l2');rows={};digest=None
if a.native:
 root=base/'native'/a.run;d=json.loads((root/'summary.json').read_text());assert d['passed']
 assert d['control_counts'],'this variant predates opcode instrumentation'
 rows={c['cmd']:dict(c) for c in d['control_counts']};digest=d['boot_sha256']
 counts=d['counts'];rpc=next(x for x in d['rpc_counts'] if 'id=76 ' in x)
 expected=re.search(r'sends=(\d+) replies=(\d+)',rpc);assert sum(c['sends'] for c in rows.values())==int(expected[1]);assert sum(c['replies'] for c in rows.values())==int(expected[2])
 source='accepted native boot log';out=root/'controls.json'
else:
 root=base/a.run;f=root/'tape.bin';hasher=hashlib.sha256();serial=0;size=0;header=struct.Struct('<QQQII')
 with f.open('rb') as stream:
  while raw:=stream.read(header.size):
   assert len(raw)==header.size
   seq,_,_,kind,n=header.unpack(raw);assert seq==serial+1;serial=seq
   data=stream.read(n);assert len(data)==n
   hasher.update(raw);hasher.update(data);size+=header.size+n
   if kind not in (1,2):continue
   assert n>=32
   fn=struct.unpack_from('<I',data,12)[0]
   if fn!=76:continue
   assert n>=72
   cmd,status,params=struct.unpack_from('<III',data,40)
   c=rows.setdefault(cmd,dict(cmd=cmd,sends=0,replies=0,failed=0,params_min=params,params_max=params))
   c['params_min']=min(c['params_min'],params);c['params_max']=max(c['params_max'],params)
   c['sends' if kind==1 else 'replies']+=1
   if kind==2 and (status or struct.unpack_from('<I',data,16)[0]):c['failed']+=1
 c=dict(item.split('=') for item in (root/'counters.txt').read_text().split());assert c['dropped']=='0' and c['frozen']=='1' and int(c['records'])==serial and int(c['bytes'])==size
 digest=hasher.hexdigest();source='full-stack stock-guest tape; not the native RM census';out=root/'controls.json'
for cmd,c in rows.items():c['cmd_hex']=hex(cmd);c['sdk_names']=sorted(names[cmd])
d=dict(run=a.run,source=source,source_sha256=digest,opcodes=len(rows),sends=sum(c['sends'] for c in rows.values()),replies=sum(c['replies'] for c in rows.values()),controls=sorted(rows.values(),key=lambda c:(-c['sends'],c['cmd'])),caveat='Equal opcode/size is not equal payload semantics. Handles, addresses, replies and device state remain live dependencies; failed replies can be tolerated feature probes.')
out.write_text(json.dumps(d,indent=2)+'\n');print(out)
for c in d['controls']:print(c['cmd_hex'],c['sends'],c['replies'],c['failed'],c['params_min'],c['params_max'],','.join(c['sdk_names']) or 'unknown')
