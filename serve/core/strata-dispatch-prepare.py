#!/usr/bin/env python3
"""Prepare a real captured routing window for the production coordinator port.

Linux and native use identical dispatch/math objects. GPU-plan submission is
not included; resident GPU rows are zero CPU contributions, not LLM outputs.
"""
import argparse,importlib.util,json,math,struct,subprocess,zlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
code=Path(__file__).resolve().parent;base=Path('/workspaces/build/core-strata');out=args.out
assert out.resolve().is_relative_to(base);out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('image_reader',code/'strata-image-reader.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with m.ImageReader(args.run) as image:
 d=image.last_dispatch();n=d['tokens'];h=d['width'];ids=list(struct.unpack('<'+str(n*10)+'i',image.cpu(d['ids'],n*40)))
 assert all(0<=e<512 for e in ids)
 activation=image.cpu(d['input'],n*h*4);bits=struct.unpack('<'+str(n*h)+'I',activation)
 layer=image.plan['tier_map'][d['layer']];needed=sorted({e for e in ids if layer['experts'][e]['slot']<0})
 assert needed,'component would not exercise CPU experts'
 spans=[];fixture=out/'dispatch-experts.bin';output=out/'dispatch-output.bin'
 try:
  with fixture.open('wb') as stream:
   for e in needed:
    binding=layer['experts'][e]['ram'];assert binding
    size=layer['shape'][11];data=image.read(binding['allocation'],binding['offset'],size)
    spans.append(dict(allocation=binding['allocation'],offset=binding['offset'],bytes=size,fixture_offset=stream.tell(),expert=e))
    stream.write(data)
  text=f'#define MOS_DISPATCH_LAYER {d["layer"]}\n#define MOS_DISPATCH_TOKENS {n}\n#define MOS_DISPATCH_OUTPUT_BYTES {n*10*h*4}ULL\n#define MOS_DISPATCH_FIXTURE_BYTES {fixture.stat().st_size}ULL\n'
  text+='static const mos_u32 mos_dispatch_input[]={'+','.join(hex(x)+'U' for x in bits)+'};\n'
  text+='static const int mos_dispatch_ids[]={'+','.join(map(str,ids))+'};\n'
  text+='struct mos_dispatch_fixture_span {mos_u32 allocation;mos_u64 offset,bytes,fixture_offset;};\nstatic const struct mos_dispatch_fixture_span mos_dispatch_fixture_spans[]={'+','.join('{'+','.join(str(s[k])+'ULL' for k in ('allocation','offset','bytes','fixture_offset'))+'}' for s in spans)+'};\n'
  for role,address,size in [('INPUT',d['input'],len(activation)),('IDS',d['ids'],n*40)]:
   allocation,offset=image.binding(address,size);text+=f'#define MOS_DISPATCH_{role}_ALLOCATION {allocation}\n#define MOS_DISPATCH_{role}_OFFSET {offset}ULL\n'
  header=out/'strata-dispatch-data.h';header.write_text(text)
  subprocess.run(['gcc','-O2','-fno-pie','-mcmodel=kernel','-mno-red-zone','-I'+str(code),'-c',str(code/'strata-tier.c'),'-o',str(out/'tier-control.o')],check=True)
  subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),'-I'+str(out),str(code/'strata-dispatch-control.cpp'),str(base/'cpu-dispatch/dispatch.o'),str(base/'cpu-production/production.o'),str(out/'tier-control.o'),'-o',str(out/'dispatch-control')],check=True)
  subprocess.run([str(out/'dispatch-control'),str(fixture),str(output)],check=True)
  data=output.read_bytes();values=struct.unpack('<'+str(len(data)//4)+'f',data)
  assert len(data)==n*10*h*4 and all(math.isfinite(x) for x in values) and any(x!=0 for x in values)
  crc=zlib.crc32(data);header.write_text(text+f'#define MOS_DISPATCH_OUTPUT_CRC {crc}U\n')
  (out/'dispatch-component.json').write_text(json.dumps(dict(dispatch=d,ram_experts=needed,crc=crc,
    boundary='same production dispatch/math objects on Linux; captured routing window, GPU-plan submission disabled, resident GPU rows zero; no GPU/TCP/LLM token gate'))+'\n')
  print('STRATA_DISPATCH_CONTROL',hex(crc),n,'token rows,',len(needed),'RAM experts; no GPU/LLM token gate',flush=True)
 finally:fixture.unlink(missing_ok=True);output.unlink(missing_ok=True)
