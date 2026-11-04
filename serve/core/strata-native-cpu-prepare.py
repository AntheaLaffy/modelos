#!/usr/bin/env python3
"""Bind production CPU jobs to restored Image RAM, without a weight copy.

Admit one RAM-resident expert for each actual format pair. Reconstruct only
these bounded spans for the same-object Linux CRC control; native jobs use
live RM mappings and the Image's captured activation, not generated inputs.
"""
import argparse,bisect,json,math,mmap,os,struct,subprocess,sys,zlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
base=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent
assert a.run.resolve().is_relative_to(base/'runs') and a.out.resolve().is_relative_to(base)
plan=json.loads((a.run/'capture/native-plan.json').read_text());catalog=json.loads(Path(plan['file_extents']).read_text())
disk=Path(catalog['disk']);assert disk==Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw') and disk.with_name('READY').exists()
sys.path.insert(0,str(base/'source/tools'));from gguf_reader import GGUFFile
g=GGUFFile(base/'quant-headers/IQ3_S.header');tensors={t.name:t for t in g.tensors}
# Reuse the already admitted CPU ABI sizes and exact representative layer set.
component=json.loads((base/'cpu-production/mixed-component.json').read_text());cases=[]
for c in component['cases']:
 layer=c['layer'];ts=[tensors[f'blk.{layer}.ffn_{r}_exps.weight'] for r in ('gate','up','down')]
 sizes=[t.expected_bytes()//512 for t in ts];starts=[g.data_start+t.offset for t in ts]
 cases.append(dict(layer=layer,format=c['format'],starts=starts,sizes=sizes))
assert len(cases)==7
file_id=next(int(k) for k,v in plan['files'].items() if v['path'].endswith('IQ3_S-00001-of-00002.gguf'))
registry={int(k):catalog['files']['/'+v['path'][len('/model/'):]] for k,v in plan['files'].items()}
a.out.mkdir(parents=True,exist_ok=True)
indices={};streams=[]
try:
 raw_file=Path(plan['raw']).open('rb');streams.append(raw_file);raw=mmap.mmap(raw_file.fileno(),0,access=mmap.ACCESS_READ);streams.append(raw)
 disk_file=disk.open('rb',buffering=0);streams.append(disk_file)
 def index(ai):
  if ai not in indices:
   f=Path(plan['allocations'][ai]['index']).open('rb');streams.append(f);m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ);streams.append(m);indices[ai]=m
  return indices[ai]
 def file_read(fid,off,n):
  result=bytearray()
  for e in registry[fid]['extents']:
   lo=max(off,e['offset']);hi=min(off+n,e['offset']+e['bytes'])
   if hi<=lo:continue
   assert e['sector']!=(1<<64)-1
   b=os.pread(disk_file.fileno(),hi-lo,e['sector']*512+lo-e['offset']);assert len(b)==hi-lo;result.extend(b)
  assert len(result)==n
  return bytes(result)
 def reference(pos):
  at=pos&((1<<63)-1);fid=struct.unpack_from('<Q',raw,at-16)[0];off=struct.unpack_from('<Q',raw,at)[0]
  assert fid in registry
  return fid,off
 def restored(ai,off,n):
  item=plan['allocations'][ai];assert 0<=off<=item['size'] and n<=item['size']-off
  result=bytearray();pages=index(ai)
  while n:
   page,within=divmod(off,4096);part=min(n,4096-within);pos=struct.unpack_from('<Q',pages,page*8)[0]
   assert pos!=(1<<64)-1
   if pos>>63:
    fid,fo=reference(pos);data=file_read(fid,fo+within,part)
   elif pos:data=raw[pos+within:pos+within+part]
   else:data=bytes(part)
   assert len(data)==part;result.extend(data);off+=part;n-=part
  return bytes(result)
 # Search immutable-reference metadata only, not the multi-GiB host bank.
 ordered=sorted((c['starts'][0],i) for i,c in enumerate(cases));starts=[s for s,_ in ordered];selected={};tried=set()
 for ai,item in enumerate(plan['allocations']):
  if item['cls']!=0x3e or item['size']<1<<28:continue
  for page,(pos,) in enumerate(struct.iter_unpack('<Q',index(ai))):
   if not(pos>>63) or pos==(1<<64)-1:continue
   fid,off=reference(pos)
   if fid!=file_id:continue
   at=bisect.bisect_right(starts,off)-1
   if at<0:continue
   ci=ordered[at][1];c=cases[ci];gu=c['sizes'][0]
   if ci in selected or off>=c['starts'][0]+512*gu:continue
   eid=(off-c['starts'][0])//gu
   if (ci,eid) in tried:continue
   tried.add((ci,eid));bank_offset=page*4096-(off-c['starts'][0]-eid*gu)
   if bank_offset<0 or bank_offset+sum(c['sizes'])>item['size']:continue
   expected=b''.join(file_read(fid,start+eid*n,n) for start,n in zip(c['starts'],c['sizes']))
   if restored(ai,bank_offset,len(expected))!=expected:continue
   selected[ci]=dict(allocation=ai,offset=bank_offset,expert=eid)
   if len(selected)==len(cases):break
  if len(selected)==len(cases):break
 assert len(selected)==len(cases),('missing contiguous resident format pair',sorted(set(range(len(cases)))-selected.keys()))
 role=next(r for r in plan['host_roles'] if r['name']=='src/core/verify.cpp:h_x_')
 candidates=[(i,v) for i,v in enumerate(plan['allocations']) if v['cls']==0x3e and v['cpu']<=role['cpu'] and role['cpu']+role['bytes']<=v['cpu']+v['size']]
 assert len(candidates)==1 and role['bytes']==8*2560*4
 ai,item=candidates[0];input_binding=dict(allocation=ai,offset=role['cpu']-item['cpu'],bytes=role['bytes'])
 activation=restored(ai,input_binding['offset'],role['bytes']);values=struct.unpack('<20480f',activation)
 assert all(math.isfinite(x) for x in values) and any(x!=0 for x in values)
 control=a.out/'cpu-control';control.mkdir(exist_ok=True)
 text='#define MOS_PROBE_CASES 7\n#define MOS_PROBE_SECTOR 0ULL\n'
 text+='static const struct mos_strata_expert_format mos_probe_formats[]={'+','.join('{'+','.join(map(str,c['format']))+'}' for c in cases)+'};\n'
 text+='static const mos_u32 mos_probe_input[]={'+','.join(hex(x) for x in struct.unpack('<20480I',activation))+'};\n'
 (control/'cpu-probe-data.h').write_text(text)
 subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),'-I'+str(control),str(code/'strata-cpu-control.cpp'),str(base/'cpu-production/production.o'),'-o',str(control/'control')],check=True)
 temporary=control/'expert.bin';output=control/'output.bin'
 try:
  for ci,c in enumerate(cases):
   c.update(selected[ci]);c['expected']=[]
   temporary.write_bytes(restored(c['allocation'],c['offset'],c['format'][9]))
   for nt in (1,8):
    subprocess.run([str(control/'control'),str(temporary),str(output),str(ci),str(nt)],check=True)
    data=output.read_bytes();values=struct.unpack('<'+str(len(data)//4)+'f',data)
    assert len(data)==nt*2560*4 and all(math.isfinite(x) for x in values) and any(x!=0 for x in values)
    c['expected'].append(zlib.crc32(data))
 finally:temporary.unlink(missing_ok=True);output.unlink(missing_ok=True)
 lines=['struct strata_cpu_binding {struct mos_strata_expert_format format;u32 allocation;u64 offset;u32 expected[2];};',
 'static const struct strata_cpu_binding strata_cpu_bindings[]={']
 for c in cases:lines.append('{{%s},%d,%dULL,{%dU,%dU}},'%(','.join(map(str,c['format'])),c['allocation'],c['offset'],*c['expected']))
 lines+=['};',f'#define STRATA_ACTIVATION_ALLOCATION {input_binding["allocation"]}',f'#define STRATA_ACTIVATION_OFFSET {input_binding["offset"]}ULL',f'#define STRATA_ACTIVATION_BYTES {input_binding["bytes"]}ULL']
 (a.out/'strata-native-cpu-data.h').write_text('\n'.join(lines)+'\n')
 (a.out/'native-cpu.json').write_text(json.dumps(dict(cases=cases,activation=input_binding,boundary='Image RAM expert and captured activation bindings, same-production-object Linux CRC; no native GPU submission/TCP/LLM tokens'))+'\n')
 print('STRATA_NATIVE_CPU_BINDINGS',len(cases),'RAM experts and captured verify activation; no model copy',flush=True)
finally:
 for stream in reversed(streams):stream.close()
