"""Observe byte stability across loss-checked tapes, never infer relocations."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('left');p.add_argument('right');a=p.parse_args()
base=Path('/workspaces/traces/l2');header=struct.Struct('<QQQII')
def load(name):
 assert re.fullmatch('[a-z0-9-]+',name)
 root=base/name;items={1:[],2:[]};digest=hashlib.sha256();serial=size=0
 with (root/'tape.bin').open('rb') as f:
  while raw:=f.read(header.size):
   assert len(raw)==header.size
   seq,_,_,kind,n=header.unpack(raw);data=f.read(n);assert len(data)==n and seq==serial+1
   serial=seq;size+=header.size+n;digest.update(raw);digest.update(data)
   if kind in (1,2) and struct.unpack_from('<I',data,12)[0]==76:
    assert n>=72;items[kind].append((struct.unpack_from('<I',data,40)[0],data[32:]))
 c=dict(x.split('=') for x in (root/'counters.txt').read_text().split());assert c['dropped']=='0' and c['frozen']=='1' and int(c['records'])==serial and int(c['bytes'])==size
 return items,digest.hexdigest()
left,lh=load(a.left);right,rh=load(a.right);result={}
for kind,label in ((1,'requests'),(2,'replies')):
 x,y=left[kind],right[kind]
 same_order=[i[0] for i in x]==[i[0] for i in y]
 if not same_order:result[label]=dict(same_command_order=False,left_count=len(x),right_count=len(y));continue
 cmds={};total=equal=whole=0
 for (cmd,b),(_,c) in zip(x,y):
  d=cmds.setdefault(cmd,dict(cmd=hex(cmd),records=0,left_bytes=0,right_bytes=0,equal_bytes=0,changed_positions=set(),length_changes=0,whole_equal=0))
  d['records']+=1;d['left_bytes']+=len(b);d['right_bytes']+=len(c);d['length_changes']+=len(b)!=len(c)
  d['changed_positions'].update(i for i,(u,v) in enumerate(zip(b,c)) if u!=v)
  n=sum(u==v for u,v in zip(b,c));d['equal_bytes']+=n;total+=max(len(b),len(c));equal+=n;d['whole_equal']+=b==c;whole+=b==c
 for d in cmds.values():d['changed_positions']=sorted(d['changed_positions'])
 result[label]=dict(same_command_order=True,records=len(x),compared_bytes=total,equal_bytes=equal,changed_or_unpaired_bytes=total-equal,whole_equal_records=whole,commands=list(cmds.values()))
out=dict(left=a.left,right=a.right,tape_sha256=[lh,rh],control_payload_offset=32,observations=result,
 semantic_classification=dict(always_live=['hClient/hObject at control-payload offsets0/4, even when equal','embedded PA/VA/handles require typed per-command decoding','sequence, replies and queue ownership are runtime state'],candidate_constants=['pinned opcode, params type/layout, firmware and cubin identities','same-byte observations are only candidates, never relocation masks']),
 caveat='Full-stack reference guests. Compares control bytes after the RPC header in exact per-direction opcode order; not semantic equivalence, native coverage, standalone replay or a fraction of RM code replaced.')
p=base/f'control-diff-{a.left}-{a.right}.json';p.write_text(json.dumps(out,indent=2)+'\n');print(p)
for k,d in result.items():print(k,{a:b for a,b in d.items() if a!='commands'})
