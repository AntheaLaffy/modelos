#!/usr/bin/env python3
"""Bind finite/resident wrappers of the SAME compiled arithmetic to graph ABI."""
import argparse,copy,hashlib,json,re,struct
from pathlib import Path
from image import sections

def field(q,hi,lo,value):
 n=int.from_bytes(q,'little');mask=((1<<(hi-lo+1))-1)<<lo
 return ((n&~mask)|(value<<lo)).to_bytes(384,'little')

def main():
 p=argparse.ArgumentParser();p.add_argument('graph',type=Path);p.add_argument('cubin',type=Path);p.add_argument('compiler',type=Path);p.add_argument('output',type=Path);p.add_argument('--smoke',type=Path);a=p.parse_args()
 g=json.loads(a.graph.read_text());blob=a.cubin.read_bytes();assert hashlib.sha256(blob).hexdigest()==g['cubin_sha256']
 report=json.loads(a.compiler.read_text())['report'];attrs={name:int(n) for name,n in re.findall(r"Compiling entry function '([^']+)'.*?Used (\d+) registers",report,re.S)}
 sec=sections(a.cubin)
 for name in ['qwen_finite','qwen_resident','qwen_graph_resident']:
  n=copy.deepcopy(g['nodes'][1]);n.update(id=len(g['nodes']),entry=name,next=-1,registers=attrs[name],code=sec['.text.'+name].hex(),constant0=sec['.nv.constant0.'+name].hex())
  # Ordinary ptxas ELF shared size includes the 1024-byte CUDA ABI reservation.
  b=blob;off=struct.unpack_from('<Q',b,40)[0];ent,count,strings=struct.unpack_from('<3H',b,58);ss=[struct.unpack_from('<IIQQQQIIQQ',b,off+i*ent) for i in range(count)];st=b[ss[strings][4]:ss[strings][4]+ss[strings][5]]
  shared=next((x[5] for x in ss if st[x[0]:].split(b'\0',1)[0].decode()=='.nv.shared.'+name),1024)
  n['shared_bytes']=shared
  q=bytes.fromhex(n['qmd_template']);q=field(q,1136,1128,n['registers']);q=field(q,1162,1152,(shared+127)//128)
  n['qmd_template']=q.hex();g['nodes'].append(n)
 g['kind']='Qwen matched launch mechanisms';g['execution_variants']={'graph':0,'finite':3,'persistent':4,'graph_persistent':5}
 if a.smoke:
  for original in json.loads(a.smoke.read_text())['nodes']:
   n=copy.deepcopy(original);n['id']+=6
   if n['next']>=0:n['next']+=6
   g['nodes'].append(n)
 a.output.write_text(json.dumps(g,indent=2)+'\n');print('MATCHED_ARITHMETIC_VARIANTS',g['execution_variants'])
if __name__=='__main__':main()
