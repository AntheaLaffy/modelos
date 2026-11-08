#!/usr/bin/env python3
"""One real IQ3_S mixed-format expert for the ring-0 component milestone.

Fetch only its existing gate/up/down ranges; keep original quantized bytes.
This is not a complete model, serving result, or quantizer.
"""
import fcntl,json,math,os,random,struct,subprocess,sys,urllib.request,zlib
from pathlib import Path
state=Path('/workspaces/build/core-strata');repo=Path(__file__).resolve().parents[2]
out=state/'cpu-production';source=Path('/workspaces/modelos/baselines/strata')
sys.path.insert(0,str(source/'tools'))
from gguf_reader import GGUFFile
url=('https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/'
 'resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/'
 'IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf?download=true')
def read_range(offset,size):
 request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{offset+size-1}'})
 with urllib.request.urlopen(request,timeout=120) as r:
  assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {offset}-{offset+size-1}/')
  data=r.read(size+1);assert len(data)==size
  return data
header=state/'quant-headers/IQ3_S.header'
if not header.exists():
 header.parent.mkdir(exist_ok=True);header.write_bytes(read_range(0,32<<20))
g=GGUFFile(header)
tensors={role:next(t for t in g.tensors if t.name==f'blk.0.ffn_{role}_exps.weight') for role in ('gate','up','down')}
assert tensors['gate'].type_id==tensors['up'].type_id==18 and tensors['down'].type_id==20
h,ff,experts=tensors['gate'].shape
assert tensors['down'].shape==[ff,h,experts] and (h,ff,experts)==(2560,640,512)
parts=[]
for role in ('gate','up','down'):
 t=tensors[role];parts.append(read_range(g.data_start+t.offset,t.expected_bytes()//experts))
# All math runs on a dedicated pinned kernel thread; allocations and disk
# access finish before kernel_fpu_begin. The Linux control links the same object.
with (state/'cpu-build.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 disk=out/'probe-iq.raw';blob=b''.join(parts);disk.write_bytes(blob)
 gu=len(parts[0])//ff;down=len(parts[2])//h
 fields=[h,ff,18,20,gu,down,len(parts[0]),len(parts[0])+len(parts[1]),0,len(blob),h//256*292,ff//32*34,0,0]
 rng=random.Random(20261104)
 raw=struct.pack('<'+str(h)+'f',*(rng.gauss(0,.1) for _ in range(h)))
 bits=struct.unpack('<'+str(h)+'I',raw)
 text='#define MOS_PROBE_SECTOR 0ULL\n'
 text+='static const struct mos_strata_expert_format mos_probe_format={'+','.join(map(str,fields))+'};\n'
 text+='static const mos_u32 mos_probe_input[] __attribute__((aligned(64)))={'+','.join(hex(x) for x in bits)+'};\n'
 text+='#ifdef __KERNEL__\n#include "strata-image.h"\n'
 text+='static const struct mos_strata_extent mos_probe_extents[]={{0,0,'+str(len(blob))+'ULL}};\n'
 text+='static const struct mos_strata_file mos_probe_file={'+str(len(blob))+'ULL,mos_probe_extents,1};\n#endif\n'
 path=out/'cpu-probe-data.h';path.write_text(text)
 subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(repo/'serve/core'),'-I'+str(out),
  str(repo/'serve/core/strata-cpu-control.cpp'),str(out/'production.o'),'-o',str(out/'control')],check=True)
 subprocess.run([str(out/'control'),str(disk),str(out/'reference-output.bin')],check=True)
 result=(out/'reference-output.bin').read_bytes()
 assert len(result)==h*4 and all(math.isfinite(x) for x in struct.unpack('<'+str(h)+'f',result))
 crc=zlib.crc32(result);path.write_text(text+'#define MOS_PROBE_OUTPUT_CRC '+hex(crc)+'U\n')
 (out/'component.json').write_text(json.dumps(dict(format=fields,expected_crc=crc,
  boundary='same production Strata/ggml object on Linux host, IQ3_XXS GU + IQ4_NL down; one real expert, synthetic activation; no GPU/TCP/token gate'))+'\n')
 print('STRATA_IQ_COMPONENT_READY',hex(crc),flush=True)
