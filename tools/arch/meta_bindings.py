# SPDX-License-Identifier: MIT
"""Lower serialized export metadata guards through their original host ATen op.

No tensor values or device arithmetic are evaluated. This is a host metadata
binding, distinct from native call frames or numerical kernel equivalence.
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
values={};bindings=[]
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
  else:raise ValueError('guard has an unresolved non-buffer/non-weight input')
  if not meta or 'dtype' not in meta:raise ValueError('guard input has no current source tensor metadata')
  shape=tuple(int(v) for v in meta['shape']);strides=tuple(int(v) for v in meta['strides']);dtype=getattr(torch,meta['dtype'].split('.')[-1])
  tensor=torch.empty_strided(shape,strides,dtype=dtype,device='meta')
  logical_bytes=tensor.element_size()*math.prod(shape)
  if logical_bytes>capacity:raise ValueError('logical guard input exceeds its actual range')
  inputs.append(dict(kind=kind,address=address,role=role,shape=shape,strides=strides,dtype=str(dtype),logical_bytes=logical_bytes,capacity=capacity,origin=origin))
  return tensor
 if 'torch_literal' in value:
  text=value['torch_literal']
  return getattr(torch,text[6:]) if text.startswith('torch.') else torch.device(text)
 return {k:resolve(v,call,stage) for k,v in value.items()}
for index,(stage,call) in enumerate(zip(plan['graph']['stages'],plan['calls'])):
 d=json.loads(call['op'])
 if d['target']=='aten._assert_tensor_metadata.default' and index not in covered:
  inputs=[];error=None
  try:
   torch.ops.aten._assert_tensor_metadata.default(*resolve(d['args'],call,stage),**resolve(d['kwargs'],call,stage))
  except Exception as exception:error=type(exception).__name__+': '+str(exception)
  bindings.append(dict(instance=index,layer=call['layer'],source=d['source'],builder='original torch.ops.aten._assert_tensor_metadata.default',inputs=inputs,error=error,native_kernel_frames=0,scope='host metadata only, no tensor values/device execution'))
 remember(d['outputs'],d['output_meta'],call)
report=dict(scope=__doc__,bindings=bindings,source_operations=len(plan['calls']),host_metadata_bound=sum(x['error'] is None for x in bindings),refused=sum(x['error'] is not None for x in bindings))
args.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('bindings','scope')}))
