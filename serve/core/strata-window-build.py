#!/usr/bin/env python3
"""Bind an existing closed graph and its production CPU protocol to an Image.

Commands/QMDs are copied, never rebuilt. Only command-referenced QMD links and
release metadata are read; there is no model-bank scan or byte shadow.
"""
import argparse,importlib.util,json,struct,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--ple-disk',action='store_true');p.add_argument('--decode-loop',action='store_true');p.add_argument('--full-prompt',action='store_true');p.add_argument('--tcp',action='store_true');a=p.parse_args();assert not a.tcp or a.full_prompt;assert not a.full_prompt or a.decode_loop
code=Path(__file__).resolve().parent;root=code.parents[1]
assert a.out.resolve().is_relative_to('/workspaces/build/core-strata')
subprocess.run(['python3',str(code/'strata-stream.py'),'--run',str(a.run)],check=True)
capture=a.run/'capture';image=json.loads((capture/'image.json').read_text());stream=json.loads((capture/'strata-stream.json').read_text())
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
reader=module('reader',code/'strata-image-reader.py');packets=module('packets',root/'serve/kernels/image-stream.py')
sys.path.insert(0,str(root/'serve/gpu-l1'));decoder=module('decoder',root/'serve/gpu-l1/normalize.py')
# Pin the metadata ABI against the existing NVIDIA-generated QMDv5 definitions.
abi=Path('/workspaces/src/tinygrad-reference/nv_615.py').read_text()
for line in ('NVCEC0_QMDV05_00_RELEASE_ENABLE = lambda i: ((288+(i)*16), (288+(i)*16))',
 'NVCEC0_QMDV05_00_DEPENDENT_QMD0_POINTER = (415, 384)',
 'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER = (511, 480)',
 'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE1_ADDR_LOWER = (799, 768)',
 'NVCEC0_QMDV05_00_RELEASE_SEMAPHORE2_ADDR_LOWER = (927, 896)'):assert line in abi
assert stream['channels'] and len(stream['launches'])==1 and stream['setups'] and not any(s['work'] for s in stream['setups'])
selected=next((i for i,w in enumerate(image['windows']) if w['phase']==0 and w['info'][1]==1),0)
window,window_after=image['windows'][selected:selected+2];info=window['info'];bindings=[b for b in image['plan_bindings'] if window['seq']<b['seq']<window_after['seq']];count=info[1];assert count in (1,8) and info[2:5]==[1,0,48]
assert len(bindings)==48 and all(b['layer']==i and b['step']==i and b['tokens']==count and b['top']==10 for i,b in enumerate(bindings))
v=bindings[0]['info'];assert all(b['info'][:19]==v[:19] for b in bindings) and v[15]==2
with reader.ImageReader(a.run,stream['before']) as pre,reader.ImageReader(a.run,stream['after']) as post:
 plan=pre.plan;identities={x['old_memory']:i for i,x in enumerate(plan['allocations']) if x['old_memory']}
 todo=[];seen=set();releases={};contracts={}
 for e in stream['launches'][0]['entries']:
  data=bytes.fromhex(e['bytes']);todo.extend((value<<8,None) for sub,method,value in packets.method_packets(data) if method==0x2b4)
  todo.extend((address,qmd) for _,qmd,address in decoder.find_qmd(data,any_geometry=True))
 while todo:
  address,qmd=todo.pop()
  if address in seen:continue
  seen.add(address);assert len(seen)<=32768
  if qmd is None:qmd=post.gpu(address,384)
  number=int.from_bytes(qmd,'little');bits=lambda hi,lo:(number>>lo)&((1<<(hi-lo+1))-1)
  assert bits(471,468)==5
  for index,lo in enumerate((480,768,896)):
   if not bits(288+index*16,288+index*16):continue
   target=bits(lo+31,lo)|(bits(lo+56,lo+32)<<32);width=8 if bits(300+index*16,300+index*16) else 4
   initial=pre.gpu(target,width);final=post.gpu(target,width);releases[target]=width
   if initial!=final:contracts[target]=dict(va=target,width=width,before=int.from_bytes(initial,'little'),value=int.from_bytes(final,'little'))
  for index in (0,1):
   if bits(336+index*8,336+index*8):todo.append((bits(415+index*32,384+index*32)<<8,None))
 assert contracts,'no independently observed GPU graph completion'
 # The CPU/GPU protocol starts before its first ring. Inputs include fixed PLE
 # rows; the native loop never restores recorded routing or expert outputs.
 for address in info[6:10]:assert pre.cpu(address,4)==bytes(4)
 expected=post.cpu(info[14],count*4)
 lines=['/* Generated outside Git from admitted opaque production bytes. */',f'#define STATE_HAS_PLE {int(a.ple_disk)}',f'#define STATE_HAS_DECODE {int(a.decode_loop)}',f'#define STATE_HAS_FULL_PROMPT {int(a.full_prompt)}',f'#define STATE_HAS_TCP {int(a.tcp)}']
 def array(name,data):
  lines.append('static const unsigned char '+name+'[]={'+','.join(map(str,data))+'};')
 array('strata_window_expected',expected)
 for name,address,size in [('seq',info[6],4),('flag',info[7],4),('flag_a',info[8],4),('flag_b',info[9],4),('input',info[10],count*2560*4),('ids',info[11],count*10*4),('output',info[12],count*10*2560*4),('plan',info[13],info[20]*4),('tokens',info[14],count*4)]:
  allocation,offset=pre.binding(address,size)
  lines+=['#define STRATA_WINDOW_'+name.upper()+'_ALLOCATION '+str(allocation), '#define STRATA_WINDOW_'+name.upper()+'_OFFSET '+str(offset)+'ULL']
 lines+=[f'#define STRATA_WINDOW_ROWS {count}',f'#define STRATA_WINDOW_TOKEN_BYTES {count*4}','#define STRATA_WINDOW_PLAN_BYTES '+str(info[20]*4)]
 if a.decode_loop:
  contexts=[c for c in image.get('window_contexts',[]) if c['owner']==window['owner'] and c['info'][15]==info[5]]
  assert a.ple_disk and count==1 and len(contexts)==1 and contexts[0]['info'][3]==1,'one-token self-commit is required'
  context=contexts[0]['info'];shape=context[4:13];reference=json.loads((a.run/'warmup.json').read_text())
  prompt=reference['input_ids'];outputs=reference['output_ids'];position=info[5];max_t=info[19]
  assert 0<position<len(prompt) and len(outputs)==16 and position+len(prompt)-position+len(outputs)-1<context[13]
  assert pre.cpu(info[16],4)==struct.pack('<i',prompt[position])
  assert [x&0xffffffff for x in context[1:3]]==prompt[position-2:position]
  for name,address,size in [('STAGE_TOKENS',info[16],max_t*4),('STAGE_STEPS',info[17],max_t*4*4),('STAGE_POSITIONS',info[18],max_t*sum((shape[0],shape[1],shape[4]))*4)]:
   allocation,offset=pre.binding(address,size);lines+=[f'#define STRATA_{name}_ALLOCATION {allocation}',f'#define STRATA_{name}_OFFSET {offset}ULL']
  lines +=[f'#define STRATA_DECODE_IMPORTED_PREFIX {0 if a.full_prompt else position}',f'#define STRATA_DECODE_MAX_T {max_t}',f'#define STRATA_DECODE_PROMPT_TOKENS {len(prompt)}',f'#define STRATA_DECODE_OUTPUTS {len(outputs)}',
   'static const mos_u64 strata_decode_shape[]={'+','.join(str(x)+'ULL' for x in shape)+'};',
   'static const int strata_decode_prompt[]={'+','.join(map(str,prompt))+'};',
   'static const int strata_decode_reference[]={'+','.join(map(str,outputs))+'};']
 lines.append('static void strata_window_plan_bind(struct mos_strata_dispatch_plan *p,void *base,unsigned layer){')
 for field,index,ctype in [('counts',4,'int'),('start',5,'int'),('dst',6,'int'),('tok',7,'int'),('ptr',8,'mos_u64'),('ptr2',9,'mos_u64'),('start2',10,'int'),('dst2',11,'mos_u64')]:
  off=v[index]-info[13];assert 0<=off<info[20]*4
  lines.append(f'p->{field}=({ctype} *)((char *)base+{off});')
 for field,index in [('staging',12),('staging_cap',13),('cap',14),('pcie_mode',15),('cache_base',17),('cache_blob',18)]:lines.append(f'p->{field}={v[index]}ULL;')
 lines+=['static const unsigned pcie[]={'+','.join(str(b['info'][19]) for b in bindings)+'};','p->pcie_num=pcie[layer];','}']
 channel_ids={c['handle']:n for n,c in enumerate(stream['channels'])};channel_rows=[]
 for channel in stream['channels']:
  fa,fo=pre.gpu_binding(channel['fifo'],channel['entries']*8);ua=identities[channel['userd_memory']]
  channel_rows.append((channel['handle'],fa,fo,ua,channel['userd_offset'],channel['entries']))
 lines+=['struct strata_window_channel {unsigned handle,fifo_allocation;u64 fifo_offset;unsigned userd_allocation;u64 userd_offset;unsigned entries;};',
  'static const struct strata_window_channel strata_window_channels[]={'+','.join('{'+','.join(str(x)+'ULL' for x in row)+'}' for row in channel_rows)+'};']
 counters=[]
 for c in contracts.values():
  allocation,offset=pre.gpu_binding(c['va'],c['width']);counters.append((allocation,offset,c['width'],c['before'],c['value']))
 lines+=['struct strata_window_counter {unsigned allocation;u64 offset;unsigned width;u64 before,value;};','static const struct strata_window_counter strata_window_counters[]={'+','.join('{'+','.join(str(x)+'ULL' for x in c)+'}' for c in counters)+'};']
 masks=[]
 for address,width in releases.items():masks.append((*pre.gpu_binding(address,width),width))
 for s in stream['setups']+stream['launches']:masks.append((*pre.gpu_binding(s['completion']['va'],16),16))
 lines+=['struct strata_window_mask {unsigned allocation;u64 offset,bytes;};','static const struct strata_window_mask strata_window_masks[]={'+','.join('{'+','.join(str(x)+'ULL' for x in row)+'}' for row in sorted(set(masks)))+'};']
 # Refer to the original driver journals; command blobs are tiny generated
 # build artifacts, not a second model payload. No recorded CPU model writes.
 chunks=[];rows=[]
 for n,s in enumerate(stream['setups']+stream['launches']):
  assert s['channel'] in channel_ids and len(s['entries'])==1 and 'completion' in s
  e=s['entries'][0];push=bytes.fromhex(e['bytes']);entry=bytes.fromhex(e['entry'])
  array('strata_window_push_'+str(n),push);array('strata_window_entry_'+str(n),entry)
  array('strata_window_before_'+str(n),bytes.fromhex(s['completion']['before']))
  ca,co=pre.gpu_binding(s['completion']['va'],16);pa,po=pre.gpu_binding(e['address'],len(push));first=len(chunks)
  for w in s['writes']:chunks.append((identities[w['memory']],w['offset'],w['source'],w['bytes']))
  rows.append(f'{{{channel_ids[s["channel"]]},{pa},{po}ULL,sizeof(strata_window_push_{n}),strata_window_push_{n},strata_window_entry_{n},{ca},{co}ULL,{s["completion"]["expected"]}U,strata_window_before_{n},{first},{len(chunks)-first},{int(n<len(stream["setups"]))}}}')
 lines+=['static const struct state_chunk strata_window_chunks[]={'+','.join('{'+','.join(str(x)+'ULL' for x in c)+'}' for c in chunks)+'};',
 'struct strata_window_submission {unsigned channel,allocation;u64 offset,bytes;const unsigned char *push,*entry;unsigned completion_allocation;u64 completion_offset;u32 expected;const unsigned char *before;unsigned first,chunks,setup;};',
 'static const struct strata_window_submission strata_window_submissions[]={'+','.join(rows)+'};']
 (a.out/'strata-window-data.h').write_text('\n'.join(lines)+'\n')
 (a.out/'window-component.json').write_text(json.dumps(dict(before=stream['before'],after=stream['after'],qmds=len(seen),contracts=list(contracts.values()),boundary='native replay admission only; fixed PLE and captured graph inputs, live CPU/GPU routing required; no native token result yet'))+'\n')
 print('STRATA_WINDOW_ADMITTED',len(seen),'referenced QMDs;',len(contracts),'observed completion contracts; no native GPU result',flush=True)
