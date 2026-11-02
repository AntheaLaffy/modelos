"""Join UPDATE_BAR_PDE wire parameters with the current CPU/GSP root witness."""
import argparse,hashlib,json,re,runpy,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert re.fullmatch('[a-z0-9-]+',a.variant)
root=Path('/workspaces/traces/l2');read=runpy.run_path(str(Path(__file__).with_name('control-evidence.py')))['read_tape']
def pair(rows):
 assert len(rows)==2 and [k for k,b in rows]==[1,2]
 req,rep=rows[0][1],rows[1][1];assert len(req)==56 and len(rep) in (32,56)
 assert struct.unpack_from('<I',req,12)[0]==struct.unpack_from('<I',rep,12)[0]==70
 seq=struct.unpack_from('<I',req,24)[0];assert seq==struct.unpack_from('<I',rep,24)[0] and struct.unpack_from('<I',rep,16)[0]==0
 bar,entry,shift=struct.unpack('<I4xQQ',req[32:]);assert bar==1
 return dict(bar_type=bar,entry_value=entry,entry_level_shift=shift,sequence=seq,request=req.hex(),reply=rep.hex())
stock=[]
for run in ('dma1','mapped8'):
 _,digest,_=read(run);rows=[]
 with (root/run/'tape.bin').open('rb') as f:
  while h:=f.read(32):
   _,_,_,kind,n=struct.unpack('<QQQII',h);b=f.read(n)
   if kind in (1,2) and len(b)>=32 and struct.unpack_from('<I',b,12)[0]==70:rows.append((kind,b))
 stock.append(dict(run=run,tape_sha256=digest,**pair(rows)))
r=root/'native'/a.variant;s=json.loads((r/'summary.json').read_text());assert s['passed'] and s['counts']['overflow']==0
log=(r/'boot.log').read_text();rows=[]
for index,k,n,h in re.findall(r'L2_BAR2_WIRE index=(\d+) kind=(\d+) bytes=(\d+) data=([0-9a-f]+)',log):
 b=bytes.fromhex(h);assert int(index)==len(rows) and len(b)==int(n);rows.append((int(k),b))
native=pair(rows)
h=re.search(r'L2_BAR2_CONTEXT count=(\d+) entry=(0x[0-9a-f]+) shift=(\d+) cpu_root=(0x[0-9a-f]+) gsp_root=(0x[0-9a-f]+) window=(0x[0-9a-f]+)',log);assert h and int(h[1])==1
ctx=dict(entry=int(h[2],16),shift=int(h[3]),cpu_root=int(h[4],16),gsp_root=int(h[5],16),bar0_window_offset=int(h[6],16));assert native['entry_value']==ctx['entry'] and native['entry_level_shift']==ctx['shift'] and ctx['cpu_root'] and ctx['gsp_root'] and ctx['cpu_root']!=ctx['gsp_root']
x=re.search(r'L2_BAR2_DIRECT calls=(\d+) entry=(0x[0-9a-f]+) shift=(\d+) status=(0x[0-9a-f]+)',log);direct=None
if x:
 direct=dict(calls=int(x[1]),entry=int(x[2],16),shift=int(x[3]),status=int(x[4],16));assert direct==dict(calls=1,entry=ctx['entry'],shift=ctx['shift'],status=0)
assert 'L2_NATIVE_RPC id=70 sends=1 replies=1' in s['rpc_counts']
out=dict(variant=a.variant,driver=s['driver_commit'],kernel=s['kernel_commit'],boot_sha256=s['boot_sha256'],stock=stock,native=native,context=ctx,direct=direct,classification='BAR2 type/layout is structural. Entry is read from current CPU page tables; shift is taken from current MMU format. CPU/GSP root values name GPU FB memory, not VFIO host-RAM IOMMU mappings. Equality across samples does not qualify copying their addresses. Lower GSP queue/bootstrap and root ownership remain RM dependencies.')
a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output)
