#!/usr/bin/env python3
"""One component milestone for every expert-format pair in the accepted pack.

Reuse existing model extents and unchanged production CPU code. One real expert
per pair, synthetic activations at widths 1/8; no GPU, TCP or LLM token gate.
"""
import argparse,fcntl,json,math,os,random,struct,subprocess,sys,zlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pool',action='store_true',help='run the pinned epoch-pool integration milestone')
p.add_argument('--run',type=Path,required=True)
p.add_argument('--end-marker',type=Path,required=True)
a=p.parse_args();state=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent
assert a.run.resolve().is_relative_to(state/'runs') and a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
ok=False;error=None
try:
 out=state/'cpu-production';source=state/'source'
 sys.path.insert(0,str(source/'tools'))
 from gguf_reader import GGUFFile
 subprocess.run(['python3',str(code/'strata-cpu-build.py')],check=True)
 with (state/'cpu-build.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  catalog=json.loads((a.run/'capture/file-extents.json').read_text())
  disk=Path(catalog['disk']);assert disk==Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw') and disk.with_name('READY').exists()
  name='/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
  file=catalog['files'][name];g=GGUFFile(state/'quant-headers/IQ3_S.header');ts={t.name:t for t in g.tensors}
  # Query production structure size; no duplicated ActQ layout in Python.
  sizing=out/'actq-size.cpp';sizing.write_text('#include "strata/kernels/cpu/expert.hpp"\n#include <cstdio>\nint main(){std::printf("%zu",sizeof(strata::kernels::cpu::ActQ));}\n')
  subprocess.run(['g++','-std=c++20','-I'+str(source/'include'),str(sizing),'-o',str(out/'actq-size')],check=True)
  actq=int(subprocess.check_output([str(out/'actq-size')],text=True));assert actq%64==0
  cases=[];seen=set()
  for layer in range(48):
   tensors=[ts[f'blk.{layer}.ffn_{role}_exps.weight'] for role in ('gate','up','down')]
   gate,up,down=tensors;pair=(gate.type_id,down.type_id)
   if pair in seen:continue
   seen.add(pair);h,ff,experts=gate.shape
   assert up.type_id==gate.type_id and up.shape==gate.shape and down.shape==[ff,h,experts] and (h,ff,experts)==(2560,640,512)
   sizes=[t.expected_bytes()//experts for t in tensors]
   fields=[h,ff,*pair,sizes[0]//ff,sizes[2]//h,sizes[0],sizes[0]+sizes[1],0,sum(sizes),h//256*292,actq if down.type_id==42 else ff//32*34,0,0]
   segments=[];pos=0
   for t,n in zip(tensors,sizes):segments.append((g.data_start+t.offset,pos,n));pos+=n
   cases.append(dict(layer=layer,format=fields,segments=segments,expected=[0,0]))
  assert sum(1 for l in range(48) if ts[f'blk.{l}.ffn_down_exps.weight'].type_id==42)==9
  rng=random.Random(20261104);bits=struct.unpack('<'+str(8*h)+'I',struct.pack('<'+str(8*h)+'f',*(rng.gauss(0,.1) for _ in range(8*h))))
  header=out/'cpu-probe-data.h'
  if not (out/'first-cpu-probe-data.h').exists():(out/'first-cpu-probe-data.h').write_bytes(header.read_bytes())
  def render():
   text='#define MOS_PROBE_SECTOR 0ULL\n#define MOS_PROBE_CASES '+str(len(cases))+'\n'
   text+='static const struct mos_strata_expert_format mos_probe_formats[]={\n'+''.join('{'+','.join(map(str,c['format']))+'},\n' for c in cases)+'};\n'
   text+='static const mos_u32 mos_probe_input[] __attribute__((aligned(64)))={'+','.join(hex(x) for x in bits)+'};\n'
   text+='static const mos_u32 mos_probe_expected[][2]={'+','.join('{'+','.join(hex(v)+'U' for v in c['expected'])+'}' for c in cases)+'};\n'
   text+='#ifdef __KERNEL__\n#include "strata-image.h"\nstruct mos_probe_segment { u64 file_offset,blob_offset,bytes; };\n'
   text+='static const struct mos_probe_segment mos_probe_segments[][3]={'+','.join('{'+','.join('{'+','.join(str(x)+'ULL' for x in seg)+'}' for seg in c['segments'])+'}' for c in cases)+'};\n'
   text+='static const struct mos_strata_extent mos_mixed_extents[]={'+','.join('{'+','.join(str(e[k])+'ULL' for k in ('offset','sector','bytes'))+'}' for e in file['extents'])+'};\n'
   text+='static const struct mos_strata_file mos_mixed_file={'+str(file['bytes'])+'ULL,mos_mixed_extents,'+str(len(file['extents']))+'};\n#endif\n'
   header.write_text(text)
  render()
  subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),'-I'+str(out),str(code/'strata-cpu-control.cpp'),str(out/'production.o'),'-o',str(out/'mixed-control')],check=True)
  # Read only the representative expert ranges from the existing disk image.
  # Temporary component bytes are removed immediately; no second model/fixture.
  def read_range(fd,offset,n):
   result=bytearray()
   for e in file['extents']:
    lo=max(offset,e['offset']);hi=min(offset+n,e['offset']+e['bytes'])
    if hi<=lo:continue
    assert e['sector']!=(1<<64)-1
    data=os.pread(fd,hi-lo,e['sector']*512+lo-e['offset']);assert len(data)==hi-lo
    result.extend(data)
   assert len(result)==n
   return result
  temporary=out/'mixed-expert.bin';output=out/'mixed-output.bin'
  try:
   with disk.open('rb',buffering=0) as stream:
    for ci,c in enumerate(cases):
     temporary.write_bytes(b''.join(read_range(stream.fileno(),offset,n) for offset,_,n in c['segments']))
     for wi,nt in enumerate((1,8)):
      subprocess.run([str(out/'mixed-control'),str(temporary),str(output),str(ci),str(nt)],check=True)
      data=output.read_bytes();assert len(data)==nt*h*4
      values=struct.unpack('<'+str(nt*h)+'f',data)
      assert all(math.isfinite(x) for x in values) and any(x!=0 for x in values)
      c['expected'][wi]=zlib.crc32(data)
  finally:
   temporary.unlink(missing_ok=True);output.unlink(missing_ok=True)
  render();(out/'mixed-component.json').write_text(json.dumps(dict(cases=cases,boundary='same production object, one real expert per format pair, synthetic activations 1/8; no GPU/TCP/LLM token gate'))+'\n')
 subprocess.run(['bash',str(code/'strata-storage-build.sh')],check=True)
 subprocess.run(['python3',str(code/'strata-storage-probe.py'),'--cpu','--mixed','--disk',str(disk)]+(['--pool'] if a.pool else []),check=True)
 ok=True
except BaseException as exc:
 error=repr(exc);raise
finally:
 tmp=a.end_marker.with_suffix('.new');tmp.write_text(json.dumps(dict(returncode=0 if ok else 1,error=error))+'\n');tmp.replace(a.end_marker)
