"""Qualify BIF static-info bytes at the wire boundary, not from opcode equality."""
import argparse,hashlib,json,re,runpy,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert re.fullmatch('[a-z0-9-]+',a.variant)
read=runpy.run_path(str(Path(__file__).with_name('control-evidence.py')))['read_tape'];runs=[];cmd=0x20800aac
for tag in ('dma1','mapped8'):
 items,sha,_=read(tag);pair=[[x for x in items[k] if x['cmd']==cmd] for k in (1,2)];assert len(pair[0])==len(pair[1])==1
 req,rep=pair[0][0],pair[1][0];assert req['params']==rep['params']==4 and rep['status']==rep['header_status']==0
 assert bytes(req['payload'][40:])==bytes(4) and bytes(rep['payload'][40:])==bytes.fromhex('01000000')
 runs.append(dict(run=tag,tape_sha256=sha,request='00000000',reply='01000000'))
r=Path('/workspaces/traces/l2/native')/a.variant;s=json.loads((r/'summary.json').read_text());assert s['passed'] and s['counts']['overflow']==0
log=(r/'boot.log').read_text();rows=[]
for index,kind,n,h in re.findall(r'L2_BIF_WIRE index=(\d+) kind=(\d+) bytes=(\d+) data=([0-9a-f]+)',log):
 b=bytes.fromhex(h);assert len(b)==int(n)==76 and struct.unpack_from('<I',b,12)[0]==76 and struct.unpack_from('<I',b,40)[0]==cmd
 rows.append(dict(index=int(index),kind=int(kind),sequence=struct.unpack_from('<I',b,24)[0],client=struct.unpack_from('<I',b,32)[0],object=struct.unpack_from('<I',b,36)[0],params=struct.unpack_from('<I',b,48)[0],status=struct.unpack_from('<I',b,44)[0],header_status=struct.unpack_from('<I',b,16)[0],payload=b[72:].hex()))
assert len(rows)==2 and [x['index'] for x in rows]==[0,1] and [x['kind'] for x in rows]==[1,2]
x,y=rows;assert x['sequence']==y['sequence'] and x['client']==y['client'] and x['object']==y['object'] and x['params']==y['params']==4 and x['payload']=='00000000' and y['payload']=='01000000' and x['status']==y['status']==y['header_status']==0
c=next(x for x in s['control_counts'] if x['cmd']==cmd);assert c['sends']==c['replies']==1 and c['failed']==0
out=dict(variant=a.variant,driver=s['driver_commit'],kernel=s['kernel_commit'],boot_sha256=s['boot_sha256'],command=hex(cmd),fields=['bPcieGen4Capable','bIsC2CLinkUp','bIsDeviceMultiFunction','bGcxPmuCfgSpaceRestore'],stock=runs,native=rows,scope='Four output-only NvBool fields, same recorded physical GPU/default firmware/profile; not a generic topology, power-management or other-device qualification.')
a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output)
