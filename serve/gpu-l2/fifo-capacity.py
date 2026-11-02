"""Compare selector-dependent FIFO capacity replies before replaying them."""
import argparse,collections,hashlib,json,re,runpy,struct
from pathlib import Path
read_tape=runpy.run_path(str(Path(__file__).with_name('control-evidence.py')))['read_tape']
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path('/workspaces/traces/l2');cmd=0x20800a61;runs=[]
for run in ('joint2','mapped8'):
 items,digest,_=read_tape(run)
 pairs={k:[x for x in items[k] if x['cmd']==cmd] for k in (1,2)}
 assert len(pairs[1])==len(pairs[2]) and pairs[1]
 rows=[]
 for req,rep in zip(pairs[1],pairs[2]):
  assert req['params']==rep['params']==8 and req['status']==rep['status']==rep['header_status']==0
  selector,zero=struct.unpack('<II',req['payload'][40:]);returned,channels=struct.unpack('<II',rep['payload'][40:])
  assert zero==0 and selector==returned
  rows.append((selector,channels))
 runs.append(dict(run=run,tape_sha256=digest,queries=len(rows),selector_histogram=dict(sorted(collections.Counter(x[0] for x in rows).items())),replies=[list(x) for x in rows]))
assert runs[0]['replies']==runs[1]['replies']
native=root/'native'/a.native
summary=json.loads((native/'summary.json').read_text());assert summary['passed'] and summary['counts']['overflow']==0
log=(native/'boot.log').read_text();native_rows=[list(map(int,x)) for x in re.findall(r'L2_FIFO_CAPACITY_OBSERVED runlist=(\d+) channels=(\d+)',log)]
assert native_rows and {tuple(x) for x in native_rows}=={tuple(x) for x in runs[0]['replies']}, 'native replies differ or incomplete selectors'
control=next(x for x in summary['control_counts'] if x['cmd']==cmd)
assert control['failed']==0 and control['sends']==control['replies'] and len(native_rows)<=control['replies']
coverage=dict(wire_requests=control['sends'],wire_replies=control['replies'],api_observed=len(native_rows),unobserved_wire_replies=control['replies']-len(native_rows))
wire=[]
pat=r'L2_FIFO_WIRE index=(\d+) kind=(\d+) bytes=(\d+) seq=(\d+) params=(\d+) status=(0x[0-9a-f]+) header_status=(0x[0-9a-f]+) client=(0x[0-9a-f]+) object=(0x[0-9a-f]+) runlist=(\d+) channels=(\d+)'
for fields in re.findall(pat,log):
 wire.append(dict(zip(('index','kind','bytes','seq','params','status','header_status','client','object','runlist','channels'),[int(v,16) if v.startswith('0x') else int(v) for v in fields])))
if wire:
 assert [x['index'] for x in wire]==list(range(len(wire))) and len(wire)==control['sends']+control['replies']
 assert len(wire)%2==0
 wire_replies=[]
 for req,rep in zip(wire[::2],wire[1::2]):
  assert req['kind']==1 and rep['kind']==2 and req['seq']==rep['seq']
  assert req['bytes']==rep['bytes']==80 and req['params']==rep['params']==8
  assert req['status']==rep['status']==rep['header_status']==0
  assert req['client']==rep['client'] and req['object']==rep['object'] and req['runlist']==rep['runlist'] and req['channels']==0
  wire_replies.append([rep['runlist'],rep['channels']])
 assert wire_replies==runs[0]['replies'] and len(native_rows)==len(wire_replies)
 assert log.count('L2_FIFO_API_ENTER')==len(wire_replies)
 coverage['wire_payloads_complete']=True
else:coverage['wire_payloads_complete']=False
values={};
for selector,channels in native_rows:
 if selector in values:assert values[selector]==channels
 values[selector]=channels
out=dict(command=hex(cmd),layout='little-endian u32 runlistId (input), u32 numChannels (output); 8 bytes',recordings=runs,native=dict(variant=a.native,driver=summary['driver_commit'],boot_sha256=summary['boot_sha256'],queries=len(native_rows),coverage=coverage,replies=native_rows,wire_records=wire),qualified_pairs=[dict(runlist_id=k,num_channels=v) for k,v in sorted(values.items())],classification='Device/profile-specific selector lookup; input is not ignored. UUID and physical/non-MIG profile guards required. Handles, GSP bootstrap and channels remain live. The API observer does not account for every wire reply; wire-level observation remains required before deleting the complete RPC dependency. No general hardware-constant claim.')
if coverage['wire_payloads_complete']:
 out['classification']='Qualified selector lookup for this physical GPU UUID / firmware / non-MIG profile. All 21 wire request/reply pairs match both tapes exactly in their eight parameter bytes; API entries/completions also number 21. Handles, sequence and DMA state remain dynamic. Earlier 17-line API log is incomplete; reason for that logging discrepancy is not established.'
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output);print('API_OBSERVED',len(native_rows),'queries',len(values),'selectors; unobserved wire replies',coverage['unobserved_wire_replies'])
