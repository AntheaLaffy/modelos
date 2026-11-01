"""Observe byte stability across loss-checked tapes, never infer relocations."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('left');p.add_argument('right');a=p.parse_args()
base=Path('/workspaces/traces/l2')
import runpy
reader=runpy.run_path(str(Path(__file__).with_name('control-evidence.py')))['read_tape']
def load(name):
 items,digest,fragments=reader(name)
 return {kind:[(i['cmd'],bytes(i['payload'])) for i in rows] for kind,rows in items.items()},digest,fragments
left,lh,lf=load(a.left);right,rh,rf=load(a.right);result={}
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
out=dict(left=a.left,right=a.right,tape_sha256=[lh,rh],reassembled_continuations=[lf,rf],control_payload_offset=32,observations=result,
 semantic_classification=dict(always_live=['hClient/hObject at control-payload offsets0/4, even when equal','embedded PA/VA/handles require typed per-command decoding','sequence, replies and queue ownership are runtime state'],candidate_constants=['pinned opcode, params type/layout, firmware and cubin identities','same-byte observations are only candidates, never relocation masks']),
 caveat='Full-stack reference guests. Reassembles function71 continuations by direction and consecutive sequence; compares control bytes after the RPC header in exact per-direction opcode order; not semantic equivalence, native coverage, standalone replay or a fraction of RM code replaced.')
p=base/f'control-diff-{a.left}-{a.right}.json';p.write_text(json.dumps(out,indent=2)+'\n');print(p)
for k,d in result.items():print(k,{a:b for a,b in d.items() if a!='commands'})
