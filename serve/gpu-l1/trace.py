#!/usr/bin/env python3
"""Compile the versioned L1 resource trace into a bounded kernel interpreter table."""
import argparse,json,re
from pathlib import Path

def ref(name,field='value',add=0):return {'symbol':name,'field':field,'add':add}
def patch(offset,width,value):return {'offset':offset,'width':width,'value':value}
def make(image,output):
 d=json.loads(Path(image).read_text());origin=d['allocation_calls'];classes=d['resource_classes']
 symbols=['client','device','sub','gpu_bias','weights_phys','model_bytes','state_bytes','host_bytes','va','virt','group','ctx','local','host','error','usermode','doorbell','channel','compute','token','weights','state']
 ops=[]
 def alloc(name,parent,cls,template,patches=(),source=None):ops.append(dict(op='alloc',out=name,parent=ref(parent),cls=cls,template=template,patches=list(patches),source_call=source))
 alloc('va','device',classes['vaspace'],'vaspace',[patch(4,4,0),patch(8,8,(1<<47)-4096)],origin['vaspace'])
 alloc('virt','device',0x70,'virtual',[patch(0,8,4096),patch(8,8,(1<<47)-1),patch(16,4,ref('va'))])
 alloc('group','device',classes['group'],'group',source=origin['group'])
 alloc('ctx','group',classes['ctxshare'],'ctxshare',[patch(0,4,ref('va'))],origin['ctxshare'])
 def memory(name,template,cls,size,gpu,cache,source=None):ops.append(dict(op='memory',out=name,template=template,cls=cls,size=size,gpu=ref('gpu_bias',add=gpu),cache=cache,source_call=source))
 memory('local','local_memory',d['classes']['memory'],0x200000,0x2000000,2,origin['local_memory'])
 memory('host','system_memory',d['classes']['system'],ref('host_bytes'),0x1000000,0,origin['system_memory'])
 memory('error','error_memory',d['classes']['error'],0x1000,0x1100000,1,origin['error_memory'])
 alloc('usermode','sub',classes['usermode'],'doorbell',source=origin['usermode'])
 ops.append(dict(op='map_cpu',out='doorbell',object=ref('usermode'),size=0x10000,flags=2))
 alloc('channel','group',classes['fifo'],'fifo',[patch(0,4,ref('error')),patch(4,4,ref('local')),patch(8,8,ref('local','gpu')),patch(24,4,ref('ctx')),patch(36,4,ref('local')),patch(72,8,0x2000)],origin['fifo'])
 alloc('compute','channel',classes['compute'],'empty',source=origin['compute'])
 ops.append(dict(op='control',out='group',object=ref('group'),command=0xa06c0101,template='schedule',capture=False))
 ops.append(dict(op='control',out='token',object=ref('channel'),command=0xc36f0108,template='work_token',capture=True))
 memory('weights','local_memory',d['classes']['memory'],(1192235008+8191)&~8191,0x10000000,2,origin['local_memory'])
 memory('state','local_memory',d['classes']['memory'],ref('state_bytes'),0x60000000,2,origin['local_memory'])
 for op in ops:
  if op['out'] in ('weights','state'):op['qwen_only']=1
 plan={'format':'modelos-l1-rm','version':1,'driver':'615.78.08','gpu_class':'SM120','source_raw_sha256':d['raw_sha256'],
       'external_symbols':['client','device','sub'],'symbols':symbols,
       'defaults':{'gpu_bias':0,'weights_phys':0x100000000,'model_bytes':1192235008,'state_bytes':0x4000000,'host_bytes':0x10000},
       'templates':{'virtual':'00'*24,'empty':'','schedule':d['control_calls']['0xa06c0101']['params'],'work_token':d['control_calls']['0xc36f0108']['params'],'doorbell':d['payloads']['doorbell']},
       'operations':ops,
       'adaptations':['Kernel bootstrap supplies a fresh privileged RM client/device/subdevice.',
          'RM-owned VASpace clears recorded external/UVM flags; class 0x70 is the kernel virtual allocation adapter.',
          'Memory macro expands RM alloc, fixed GPU map and kernel CPU map, with matching allocation/map coherence.',
          'Weights/state use the recorded VRAM allocation schema with model-specific sizes.',
          'Mapped USERMODE is a hardware doorbell, never a Linux user mapping.']}
 Path(output).write_text(json.dumps(plan,indent=2)+'\n')

def validate(p,d):
 assert p['format']=='modelos-l1-rm' and p['version']==1,'unsupported trace format'
 assert p['driver']=='615.78.08' and p['gpu_class']=='SM120','unsupported backend ABI'
 assert p['source_raw_sha256']==d['raw_sha256'],'trace/image provenance mismatch'
 symbols=p['symbols'];assert 1<=len(symbols)<=64 and len(set(symbols))==len(symbols),'symbol table size/duplicates'
 assert all(re.fullmatch('[a-z][a-z0-9_]{0,31}',x) for x in symbols),'invalid symbol name'
 ready=set(p['external_symbols'])|set(p['defaults']);assert ready<=set(symbols),'unknown input symbol'
 assert {'client','device','sub','virt','local','host','weights','state','token','doorbell','weights_phys','model_bytes','gpu_bias'}<=set(symbols),'missing role'
 templates={**d['payloads'],**p['templates']}
 def expression(x):
  if isinstance(x,int):assert 0<=x<(1<<64),'literal overflow';return
  assert set(x)<=set(('symbol','field','add')) and x['symbol'] in ready,'unbound/forward symbol'
  assert x.get('field','value') in ('value','gpu','cpu','bytes'),'invalid symbol field'
  assert isinstance(x.get('add',0),int) and 0<=x.get('add',0)<(1<<64),'addend overflow'
 for x in p['defaults'].values():expression(x)
 assert 1<=len(p['operations'])<=128,'operation table size'
 for op in p['operations']:
  assert op['op'] in ('alloc','memory','map_cpu','control') and op['out'] in symbols,'unsupported operation/output'
  blob=bytes.fromhex(templates[op['template']]) if 'template' in op else b''
  assert len(blob)<=512,'parameter buffer too large'
  for key in ('parent','object','gpu','size'):
   if key in op:expression(op[key])
  for key in ('cls','command','flags','cache'):
   if key in op:assert isinstance(op[key],int) and 0<=op[key]<(1<<32),'invalid scalar'
  for a in op.get('patches',[]):
   assert a['width'] in (4,8) and a['offset']>=0 and a['offset']+a['width']<=len(blob),'relocation outside buffer'
   expression(a['value'])
  if op['op']=='memory':assert 'virt' in ready and len(blob)==128,'memory schema/address-space dependency'
  if op.get('capture'):assert op['op']=='control' and len(blob)>=4,'invalid scalar capture'
  ready.add(op['out'])
 return True

def header(plan,image,output):
 p=json.loads(Path(plan).read_text());d=json.loads(Path(image).read_text());validate(p,d)
 syms=p['symbols'];assert len(set(syms))==len(syms) and len(syms)<=64
 templates={**d['payloads'],**p['templates']}
 lines=['/* Generated from modelos-l1-rm v1. No raw handle or CPU address. */']
 for i,name in enumerate(syms):lines.append(f'#define L1_{name.upper()} {i}')
 lines.append(f'#define L1_RESOURCE_COUNT {len(syms)}')
 lines.append('static const NvU64 l1_defaults[L1_RESOURCE_COUNT] = {')
 for name,value in p['defaults'].items():lines.append(f'[L1_{name.upper()}]={value}ULL,')
 lines.append('};')
 def expr(x):
  if isinstance(x,int):return '{.slot=-1,.add=%dULL}'%x
  assert x['symbol'] in syms and x.get('field','value') in ('value','gpu','cpu','bytes')
  return '{.slot=L1_%s,.field=%s,.add=%dULL}'%(x['symbol'].upper(),{'value':0,'gpu':1,'cpu':2,'bytes':3}[x.get('field','value')],x.get('add',0))
 for name in set(op.get('template') for op in p['operations'])- {None}:
  assert re.fullmatch('[a-z0-9_]+',name)
  b=bytes.fromhex(templates[name]);lines.append('static const unsigned char l1_plan_%s[] = {%s};'%(name,','.join(map(str,b)) if b else '0'))
 lines.append('static const struct l1_operation l1_operations[] = {')
 for op in p['operations']:
  fields=[f'.kind=L1_OP_{op["op"].upper()}',f'.out=L1_{op["out"].upper()}',f'.name="{op["out"]}"']
  if 'template' in op:
   name=op['template'];fields += [f'.params=l1_plan_{name}',f'.params_size={len(bytes.fromhex(templates[name]))}']
  for key in ('parent','object','gpu','size'):
   if key in op:fields.append(f'.{key}='+expr(op[key]))
  for key in ('cls','command','cache','flags','capture','qwen_only'):
   if key in op:fields.append(f'.{key}={int(op[key])}U')
  patches=op.get('patches',[])
  if patches:
   for a in patches:assert a['width'] in (4,8) and a['offset']+a['width']<=len(bytes.fromhex(templates[op['template']]))
   fields += ['.patches=(const struct l1_relocation[]){'+','.join('{.offset=%d,.width=%d,.value=%s}'%(a['offset'],a['width'],expr(a['value'])) for a in patches)+'}',f'.patch_count={len(patches)}']
  lines.append('{'+','.join(fields)+'},')
 lines.append('};')
 Path(output).write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 a=argparse.ArgumentParser();sub=a.add_subparsers(dest='command',required=True)
 p=sub.add_parser('extract');p.add_argument('image');p.add_argument('output')
 p=sub.add_parser('header');p.add_argument('plan');p.add_argument('image');p.add_argument('output')
 x=a.parse_args()
 if x.command=='extract':make(x.image,x.output)
 else:header(x.plan,x.image,x.output)