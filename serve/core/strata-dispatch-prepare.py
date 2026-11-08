#!/usr/bin/env python3
"""Prepare a real captured routing window for the production coordinator port.

Linux and native use identical dispatch/math objects. GPU-plan submission is
not included; resident GPU rows are zero CPU contributions, not LLM outputs.
"""
import argparse,importlib.util,json,math,struct,subprocess,zlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--plan',action='store_true');p.add_argument('--keep-fixture',action='store_true',help='Retain the bounded component inputs/output for a native role Image build');args=p.parse_args()
code=Path(__file__).resolve().parent;base=Path('/workspaces/build/core-strata');out=args.out
assert out.resolve().is_relative_to(base);out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('image_reader',code/'strata-image-reader.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with m.ImageReader(args.run) as image:
 if args.plan:
  state=json.loads((args.run/'capture/image.json').read_text());window=next(w for w in state['windows'] if w['phase']==1 and w['checkpoint']==image.plan['checkpoint'])
  assert image.plan['checkpoint']==window['checkpoint']
  binding=next(b for b in reversed(state['plan_bindings']) if b['seq']<window['seq']);v=binding['info'];assert binding['layer']==47 and binding['step']==47 and window['info'][2]==1
  d=dict(seq=binding['seq'],layer=binding['layer'],tokens=binding['tokens'],top=binding['top'],input=v[0],ids=v[1],output=v[2],width=v[3])
 else:d=image.last_dispatch()
 n=d['tokens'];h=d['width'];ids=list(struct.unpack('<'+str(n*10)+'i',image.cpu(d['ids'],n*40)))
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
  text+=f'#define MOS_DISPATCH_HAS_PLAN {int(args.plan)}\n'
  if args.plan:
   info=window['info'];origin=info[13];size=info[20]*4
   assert v[4]==origin and v[14]>=n*10 and v[15] in (1,2)
   counts=struct.unpack('<3i',image.cpu(v[4],12));groups,entries,fetches=counts
   assert 0<=groups<=v[14] and 0<=entries<=n*10 and 0<=fetches<=v[13]
   specs=[(4,3,4),(5,groups+1,4),(6,entries,4),(7,entries,4),(8,groups,8),(9,fetches,8),(10,fetches+1,4)]
   expected=bytearray();spans=[]
   for field,count,width in specs:
    off=v[field]-origin;length=count*width;assert 0<=off<=size and length<=size-off
    spans.append((off,length,len(expected)));expected.extend(image.cpu(v[field],length))
   text+=f'#define MOS_DISPATCH_PLAN_BYTES {size}ULL\n#define MOS_DISPATCH_PLAN_GROUPS {groups}\n#define MOS_DISPATCH_PLAN_FETCHES {fetches}\n'
   text+='static const unsigned char mos_dispatch_plan_expected[]={'+','.join(map(str,expected))+'};\n'
   text+='static const unsigned mos_dispatch_plan_spans[][3]={'+','.join('{'+','.join(map(str,s))+'}' for s in spans)+'};\n'
   text+='static int mos_dispatch_plan_matches(const void *base){for(unsigned i=0;i<sizeof(mos_dispatch_plan_spans)/sizeof(mos_dispatch_plan_spans[0]);i++){const unsigned *s=mos_dispatch_plan_spans[i];if(memcmp((const char *)base+s[0],mos_dispatch_plan_expected+s[2],s[1]))return 0;}return 1;}\n'
   text+='static void mos_dispatch_plan_bind(struct mos_strata_dispatch_plan *p,void *base){\n'
   for field,index,ctype in [('counts',4,'int'),('start',5,'int'),('dst',6,'int'),('tok',7,'int'),('ptr',8,'mos_u64'),('ptr2',9,'mos_u64'),('start2',10,'int'),('dst2',11,'mos_u64')]:
    off=v[index]-origin;assert 0<=off<size
    text+=f'p->{field}=({ctype} *)((char *)base+{off});\n'
   for field,index in [('staging',12),('staging_cap',13),('cap',14),('pcie_mode',15),('cache_base',17),('cache_blob',18),('pcie_num',19)]:text+=f'p->{field}={v[index]}ULL;\n'
   text+='}\n'
   for role,address,length in [('PLAN',origin,size),('FLAG_A',info[8],4),('FLAG_B',info[9],4)]:
    allocation,off=image.binding(address,length);text+=f'#define MOS_DISPATCH_{role}_ALLOCATION {allocation}\n#define MOS_DISPATCH_{role}_OFFSET {off}ULL\n'
  header=out/'strata-dispatch-data.h';header.write_text(text)
  subprocess.run(['gcc','-O2','-fno-pie','-mcmodel=kernel','-mno-red-zone','-I'+str(code),'-c',str(code/'strata-tier.c'),'-o',str(out/'tier-control.o')],check=True)
  subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),'-I'+str(out),str(code/'strata-dispatch-control.cpp'),str(paths['offload_build']/'cpu-dispatch/dispatch.o'),str(paths['offload_build']/'cpu-production/production.o'),str(out/'tier-control.o'),'-o',str(out/'dispatch-control')],check=True)
  subprocess.run([str(out/'dispatch-control'),str(fixture),str(output)],check=True)
  row_output=output.with_suffix('.rows.bin')
  try:
   subprocess.run([str(out/'dispatch-control'),str(fixture),str(row_output),'rows'],check=True)
   assert row_output.read_bytes()==output.read_bytes(),'production row phases differ from whole-expert production calls'
  finally:row_output.unlink(missing_ok=True)
  data=output.read_bytes();values=struct.unpack('<'+str(len(data)//4)+'f',data)
  assert len(data)==n*10*h*4 and all(math.isfinite(x) for x in values) and any(x!=0 for x in values)
  crc=zlib.crc32(data);header.write_text(text+f'#define MOS_DISPATCH_OUTPUT_CRC {crc}U\n')
  (out/'dispatch-component.json').write_text(json.dumps(dict(dispatch=d,ram_experts=needed,crc=crc,
    plan=args.plan,row_phase_exact=True,boundary='same production dispatch/math objects on Linux; captured routing inputs; optional GPU-plan bytes compared to source capture, no GPU submission/TCP/LLM token gate'))+'\n')
  print('STRATA_DISPATCH_CONTROL',hex(crc),n,'token rows,',len(needed),'RAM experts; no GPU/LLM token gate',flush=True)
 finally:
  if not args.keep_fixture:fixture.unlink(missing_ok=True);output.unlink(missing_ok=True)
