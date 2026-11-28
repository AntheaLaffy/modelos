# SPDX-License-Identifier: MIT
"""Lower serialized export metadata guards through their original host ATen op.

Metadata guards read no tensor values. Separate original CPU cast fixtures
validate typed boundaries; no model arithmetic or device execution is evaluated.
Neither category establishes native arithmetic, uploads or runtime dispatch.
"""
import argparse,json,math,os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(1)
p=argparse.ArgumentParser(description=__doc__)
for name in ('plan','manifest','native-frames','compounds','output'):p.add_argument('--'+name,required=True,type=Path)
args=p.parse_args()
plan=json.loads(args.plan.read_text());manifest=json.loads(args.manifest.read_text());frames=json.loads(args.native_frames.read_text());compound=json.loads(args.compounds.read_text())
covered={i for g in compound['groups'] if g['error'] is None for i in g['source_instances']}
native_weight_bytes={(x['layer'],x['source_weight_role'][1]):x['weight_source']['bytes'] for x in frames['bindings']}
values={};bindings=[];casts=[];cast_fixtures={};type_only_guard=False
def remember(outputs,meta,call):
 if isinstance(outputs,list):
  for o,m in zip(outputs,meta):remember(o,m,call)
 elif isinstance(outputs,dict) and 'operand' in outputs:
  kind,address,capacity=call['operands'][outputs['operand']]
  if kind==0:values[address]=meta if isinstance(meta,dict) and 'dtype' in meta else None
def resolve(value,call,stage):
 if isinstance(value,list):return [resolve(v,call,stage) for v in value]
 if not isinstance(value,dict):return value
 if 'operand' in value:
  index=value['operand'];kind,address,capacity=call['operands'][index];operand_kind,role=stage['operands'][index]
  if kind==0:meta=values.get(address);origin='source producer metadata and production buffer extent'
  elif kind==1:
   meta=manifest['roles']['weights'][role]['meta'];origin='export parameter metadata and original native norm range'
   capacity=native_weight_bytes.get((call['layer'],role))
   if capacity is None:raise ValueError('external weight has no actual native range receipt')
  elif kind==3:
   meta=manifest['roles']['live'][role]['meta'];origin='original source user-input metadata; external Places capacity is symbolic, not native readiness'
  else:raise ValueError('guard has an unresolved non-buffer/non-weight input')
  if not meta or 'dtype' not in meta:raise ValueError('guard input has no current source tensor metadata')
  dtype=getattr(torch,meta['dtype'].split('.')[-1]);proxy=False
  try:
   shape=tuple(int(v) for v in meta['shape']);strides=tuple(int(v) for v in meta['strides'])
  except ValueError:
   if not type_only_guard:raise
   # The ORIGINAL guard has sizes=None and strides=None: it checks dtype,
   # layout and device only. Do not invent values for captured QSA symbols.
   shape=tuple(meta['shape']);strides=tuple(meta['strides']);proxy=True
  tensor=torch.empty((),dtype=dtype,device='meta') if proxy else torch.empty_strided(shape,strides,dtype=dtype,device='meta')
  logical_bytes=None if proxy else tensor.element_size()*math.prod(shape)
  if logical_bytes is not None and logical_bytes>capacity:raise ValueError('logical guard input exceeds its actual range')
  inputs.append(dict(kind=kind,address=address,role=role,shape=shape,strides=strides,dtype=str(dtype),logical_bytes=logical_bytes,capacity=capacity,origin=origin,shape_unchecked_metadata_proxy=proxy))
  return tensor
 if 'torch_literal' in value:
  text=value['torch_literal']
  return getattr(torch,text[6:]) if text.startswith('torch.') else torch.device(text)
 return {k:resolve(v,call,stage) for k,v in value.items()}
for index,(stage,call) in enumerate(zip(plan['graph']['stages'],plan['calls'])):
 d=json.loads(call['op'])
 if d['target']=='aten._assert_tensor_metadata.default' and index not in covered:
  inputs=[];error=None
  type_only_guard=len(d['args'])>=3 and d['args'][1] is None and d['args'][2] is None and d['kwargs'].get('sizes') is None and d['kwargs'].get('strides') is None
  try:
   torch.ops.aten._assert_tensor_metadata.default(*resolve(d['args'],call,stage),**resolve(d['kwargs'],call,stage))
  except Exception as exception:error=type(exception).__name__+': '+str(exception)
  bindings.append(dict(instance=index,layer=call['layer'],source=d['source'],builder='original torch.ops.aten._assert_tensor_metadata.default',inputs=inputs,error=error,native_kernel_frames=0,scope='host metadata only, no tensor values/device execution'))
 if d['target']=='aten._to_copy.default' and index not in covered:
  inputs=[];error=None;output=None;type_only_guard=False;fixture=None
  try:
   source,=resolve(d['args'],call,stage);kwargs=resolve(d['kwargs'],call,stage)
   # A library CPU fixture validates the typed boundary, not native arithmetic
   # or physical uploads. Keep it separate from bound/native-frame counts.
   if 'device' in kwargs and torch.device(kwargs['device']).type not in ('cpu','meta'):
    raise ValueError('source cast requests a non-CPU device')
   kwargs={**kwargs,'device':torch.device('cpu')}
   key=json.dumps([inputs,d['output_meta'],kwargs],sort_keys=True,default=str)
   if key not in cast_fixtures:
    value=torch.empty_strided(tuple(source.shape),tuple(source.stride()),dtype=source.dtype,device='cpu').zero_()
    result=torch.ops.aten._to_copy.default(value,**kwargs)
    output=dict(shape=list(result.shape),strides=list(result.stride()),dtype=str(result.dtype),device=str(result.device))
    expected=d['output_meta']
    differences={}
    for name in ('shape','strides'):
     if list(map(str,expected[name]))!=list(map(str,output[name])):differences[name]=dict(expected=expected[name],actual=output[name])
    if expected['dtype']!=output['dtype']:differences['dtype']=dict(expected=expected['dtype'],actual=output['dtype'])
    cast_fixtures[key]=dict(fixture=len(cast_fixtures),output=output,metadata_differences=differences)
   fixture=cast_fixtures[key]
  except Exception as exception:error=type(exception).__name__+': '+str(exception)
  casts.append(dict(instance=index,layer=call['layer'],source=d['source'],builder='original torch.ops.aten._to_copy.default',inputs=inputs,output=fixture,error=error,
   source_cut_bound=False,native_kernel_frames=0,scope='original CPU library cast fixture/typed boundary only; actual values, native uploads and runtime dispatch unverified'))
 remember(d['outputs'],d['output_meta'],call)
report=dict(scope=__doc__,bindings=bindings,source_operations=len(plan['calls']),host_metadata_bound=sum(x['error'] is None for x in bindings),refused=sum(x['error'] is not None for x in bindings),casts=casts,host_cast_references=sum(x['error'] is None for x in casts),cast_refusals=sum(x['error'] is not None for x in casts),cast_fixtures=len(cast_fixtures))
args.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('bindings','casts','scope')}))
