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
values={};
for selector,channels in native_rows:
 if selector in values:assert values[selector]==channels
 values[selector]=channels
out=dict(command=hex(cmd),layout='little-endian u32 runlistId (input), u32 numChannels (output); 8 bytes',recordings=runs,native=dict(variant=a.native,driver=summary['driver_commit'],boot_sha256=summary['boot_sha256'],queries=len(native_rows),coverage=coverage,replies=native_rows),qualified_pairs=[dict(runlist_id=k,num_channels=v) for k,v in sorted(values.items())],classification='Device/profile-specific selector lookup; input is not ignored. UUID and physical/non-MIG profile guards required. Handles, GSP bootstrap and channels remain live. The API observer does not account for every wire reply; wire-level observation remains required before deleting the complete RPC dependency. No general hardware-constant claim.')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output);print('API_OBSERVED',len(native_rows),'queries',len(values),'selectors; unobserved wire replies',coverage['unobserved_wire_replies'])
