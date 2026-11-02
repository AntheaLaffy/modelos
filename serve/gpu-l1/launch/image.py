#!/usr/bin/env python3
"""Lower a witnessed straight-line CUDA graph to typed SM120 QMD dependencies."""
import argparse,hashlib,json,re,struct,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decode import records
from normalize import find_qmd,bits

def sections(path):
 b=path.read_bytes();at=struct.unpack_from('<Q',b,40)[0];ent,n,strings=struct.unpack_from('<3H',b,58)
 s=[struct.unpack_from('<IIQQQQIIQQ',b,at+i*ent) for i in range(n)];names=b[s[strings][4]:s[strings][4]+s[strings][5]]
 result={}
 for i,x in enumerate(s):
  name=names[x[0]:].split(b'\0',1)[0].decode()
  result[name]=b[x[4]:x[4]+x[5]]
  if name.startswith('.text.'):
   assert not any(y[1] in (4,9) and y[7]==i and y[5] for y in s),'unresolved text relocation'
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('cubin',type=Path);p.add_argument('console',type=Path);p.add_argument('output',type=Path);p.add_argument('--header',type=Path);p.add_argument('--qwen',action='store_true');p.add_argument('--entries');p.add_argument('--phase',default='graph-uploaded');a=p.parse_args()
 phase='';qmds={};counts={};pages={};upload_pages=None;api=a.console.read_text();sec=sections(a.cubin)
 attrs={n:(int(reg),int(sm)) for n,reg,sm in re.findall(r'GRAPH_KERNEL name=(\w+) regs=(\d+) smem=(\d+)',api)}
 for r in records(a.raw):
  counts[r['kind']]=counts.get(r['kind'],0)+1
  if r['kind']==7:
   if phase==a.phase:upload_pages=pages.copy()
   phase=r['data'].decode()
  if r['kind']==8:pages[r['b'],r['c']]=r['data']
 assert upload_pages is not None
 for (mid,offset),page in upload_pages.items():
  data=page+upload_pages.get((mid,offset+4096),b'')[:395]
  for off,q,addr in find_qmd(data,any_geometry=True):qmds[addr]=q
 names=a.entries.split(",") if a.entries else (["qwen_embed","qwen_layers","qwen_head"] if a.qwen else ["graph_seed","graph_bias","graph_scale"])
 assert counts.get(9,0)==0
 if len(names)==1 and len(qmds)>1:
  qmds={addr:q for addr,q in qmds.items() if [bits(q,hi,lo) for hi,lo in ((1103,1088),(1119,1104),(1127,1120))]==[256,1,1]}
 assert len(qmds)==len(names),(len(qmds),len(names))
 children={addr:(bits(q,415,384)<<8 if bits(q,336,336) else None) for addr,q in qmds.items()}
 roots=set(qmds)-set(children.values());assert len(roots)==1
 chain=[];current=roots.pop()
 while current is not None:
  assert current in qmds and current not in chain;chain.append(current);current=children[current]
 assert len(chain)==len(names)
 names_unused=['qwen_embed','qwen_layers','qwen_head'] if a.qwen else ['graph_seed','graph_bias','graph_scale'];nodes=[];lines=['/* Captured CUDA graph, compiled to typed QMD node dependencies. */']
 for i,(addr,name) in enumerate(zip(chain,names)):
  q=qmds[addr];regs,smem=attrs[name]
  # Runtime rebuilds all address/dependency/constant ABI fields. Keep raw source
  # only in the trace, with explicit source offsets rather than blind patching.
  original_q=q;number=int.from_bytes(q,'little')
  fields=[(1055,1024),(1076,1056),(1919,1888),(1936,1920),(511,480),(536,512),(447,352),(703,640)]
  fields += [(1375+j*64,1344+j*64) for j in range(8)]+[(1394+j*64,1376+j*64) for j in range(8)]
  for hi,lo in fields:number &= ~(((1<<(hi-lo+1))-1)<<lo)
  q=number.to_bytes(384,'little')
  n={'id':i,'entry':name,'next':i+1 if i+1<len(chain) else -1,'registers':regs,'shared_bytes':smem,
     'grid':[bits(original_q,hi,lo) for hi,lo in ((1279,1248),(1295,1280),(1327,1312))],'block':[bits(original_q,hi,lo) for hi,lo in ((1103,1088),(1119,1104),(1127,1120))],'source_qmd_sha256':hashlib.sha256(original_q).hexdigest(),
     'code':sec['.text.'+name].hex(),'constant0':sec['.nv.constant0.'+name].hex(),
     'qmd_template':q.hex()};nodes.append(n)
  for field in ('code','constant0'):
   blob=bytes.fromhex(n[field]);lines.append(f'static const unsigned char graph_{i}_{field}[]={{'+','.join(map(str,blob))+'};')
 lines.append('static const struct l1_launch_node graph_nodes[]={')
 for i,n in enumerate(nodes):
  words=struct.unpack('<96I',bytes.fromhex(n['qmd_template']))
  lines.append('{.name="%s",.code=graph_%d_code,.constant=graph_%d_constant0,.code_bytes=sizeof(graph_%d_code),.constant_bytes=sizeof(graph_%d_constant0),.registers=%d,.shared_bytes=%d,.next=%d,.qmd={%s}},'%(n['entry'],i,i,i,i,n['registers'],n['shared_bytes'],n['next'],','.join(map(str,words))))
 lines.append('};')
 result={'format':'modelos-l1-launch','version':1,'kind':'captured CUDA Qwen decode graph' if a.qwen else 'captured CUDA optimization graph' if a.entries else 'captured CUDA straight-line graph','nodes':nodes,'edges':[[i,i+1] for i in range(len(nodes)-1)],
 'source_phase':a.phase,'source_trace_sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest(),'cubin_sha256':hashlib.sha256(a.cubin.read_bytes()).hexdigest(),
 'raw_graph_launches':api.count('GRAPH_CALL p_cuGraphLaunch(executable,stream) status=0'),'mapping_basis':'captured launch order and actual QMD dependency chain; checked output distinguishes node order',
 'typed_fields':['node list/edges','entry cubins/constant0','code/constant/queue/release addresses','QMD dependent pointer/action','grid/block/register/shared geometry'],
 'opaque_fields':['remaining captured QMD scalar policy bits; pinned to SM120/615.78.08'],
 'dropped_resources':['unused driver constant banks 1/5/7; explicitly disabled by native loader, subject to checked execution'],
 'graph_memory':'native QMD/constant/code pool in existing RM VRAM allocation; no graph malloc/free nodes'}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 if a.header:a.header.write_text('\n'.join(lines)+'\n')
 print('L1_GRAPH_NORMALIZED nodes='+str(len(nodes))+' recorded_launches='+str(result['raw_graph_launches']))
def from_manifest(manifest,output):
 data=json.loads(Path(manifest).read_text());assert data['format']=='modelos-l1-launch' and data['version']==1
 nodes=data['nodes'];assert 1<=len(nodes)<=512
 assert data.get('prefill_tile',16) in (16,64)
 lines=['/* Address-free CUDA graph lowered to typed nodes. */', '#define L1_LAUNCH_PREFILL_ROOT '+str(data.get('prefill_root',0)), '#define L1_LAUNCH_IS_ALPIN '+str(int('AlpinDale' in data['kind'])), '#define L1_LAUNCH_MAX_BATCH '+str(data.get('max_batch',1)), '#define L1_LAUNCH_PREFILL_TILE '+str(data.get('prefill_tile',16)), '#define L1_LAUNCH_FUSED_QKV '+str(int(data.get('fused_qkv',False))), '#define L1_LAUNCH_IS_QWEN '+str(int('Qwen' in data['kind'])), '#define L1_LAUNCH_IS_OPTIM '+str(int('optimization' in data['kind'])), '#define L1_LAUNCH_IS_PARALLEL '+str(int('parallel' in data['kind']))]
 for i,n in enumerate(nodes):
  assert n['next']==-1 or i<n['next']<len(nodes),'forward dependencies required'
  assert len(bytes.fromhex(n['qmd_template']))==384
  q=bytes.fromhex(n['qmd_template'])
  assert n['grid']==[bits(q,hi,lo) for hi,lo in ((1279,1248),(1295,1280),(1327,1312))], 'grid metadata/QMD mismatch'
  assert n['block']==[bits(q,hi,lo) for hi,lo in ((1103,1088),(1119,1104),(1127,1120))], 'block metadata/QMD mismatch'
  for field in ('code','constant0'):
   blob=bytes.fromhex(n[field]);assert len(blob)<=(0x100000 if field=='code' else 1024)
   lines.append(f'static const unsigned char graph_{i}_{field}[]={{'+','.join(map(str,blob))+'};')
 lines.append('static const struct l1_launch_node graph_nodes[]={')
 for i,n in enumerate(nodes):
  words=struct.unpack('<96I',bytes.fromhex(n['qmd_template']))
  assert all(bits(bytes.fromhex(n['qmd_template']),hi,lo)==0 for hi,lo in [(1055,1024),(1076,1056),(415,384),(447,416),(511,480),(536,512)])
  lines.append('{.name="%s",.code=graph_%d_code,.constant=graph_%d_constant0,.code_bytes=sizeof(graph_%d_code),.constant_bytes=sizeof(graph_%d_constant0),.registers=%d,.shared_bytes=%d,.next=%d,.qmd={%s}},'%(n['entry'],i,i,i,i,n['registers'],n['shared_bytes'],n['next'],','.join(map(str,words))))
 lines.append('};');Path(output).write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 if len(sys.argv)==4 and sys.argv[1]=='header':from_manifest(sys.argv[2],sys.argv[3])
 else:main()
