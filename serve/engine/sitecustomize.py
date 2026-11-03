"""Opt-in experiment: existing Inductor/Triton GEMM for B16 BF16 linears."""
import os
if os.environ.get('ENGINE_MM') in ('triton-b16','triton-b16-kv2','triton-autotune','triton-b16-exhaustive','triton-b16-exhaustive-kv8'):
 try:
  import torch
  import torch.nn.functional as F
  from sglang.srt.layers.quantization import unquant as u
  def linear(x,w,b=None):
   return F.linear(x,w,b)
  compiled=torch.compile(linear,fullgraph=True,dynamic=False,options={
   'max_autotune':True,'max_autotune_gemm_search_space':('EXHAUSTIVE' if os.environ['ENGINE_MM'].startswith('triton-b16-exhaustive') else 'DEFAULT'),'max_autotune_gemm_backends':('ATEN,TRITON' if os.environ['ENGINE_MM']=='triton-autotune' else 'TRITON'),'triton.cudagraphs':False})
  original=u.UnquantizedLinearMethod.apply
  def apply(self,layer,x,bias=None):
   if x.is_cuda and x.ndim==2 and x.shape[0] in ((4,16) if os.environ['ENGINE_MM']=='triton-autotune' else (16,)) and x.dtype==torch.bfloat16 and layer.weight.dtype==torch.bfloat16:
    return compiled(x,layer.weight,bias)
   return original(self,layer,x,bias)
  u.UnquantizedLinearMethod.apply=apply
  print('ENGINE_MM=triton-b16',flush=True)
 
 except BaseException:
  import traceback
  traceback.print_exc()
  os._exit(86)
if os.environ.get('ENGINE_PREFILL_GATE')=='1':
 try:
  import torch
  import torch.nn.functional as F
  from sglang.srt.layers.quantization import unquant as u
  def prefill_linear(x,w,b=None):
   torch._dynamo.mark_static(x,1)
   torch._dynamo.mark_static(w,0)
   torch._dynamo.mark_static(w,1)
   return F.linear(x,w,b)
  compiled_prefill=torch.compile(prefill_linear,fullgraph=True,dynamic=True,options={
   'max_autotune':True,'max_autotune_gemm_backends':'ATEN,TRITON',
   'triton.enable_persistent_tma_matmul':False,'triton.cudagraphs':False})
  original_prefill=u.UnquantizedLinearMethod.apply
  def apply_prefill(self,layer,x,bias=None):
   if x.is_cuda and x.ndim==2 and x.shape[0]>=128 and x.dtype==torch.bfloat16 and layer.weight.dtype==torch.bfloat16 and layer.weight.shape[0]==6*layer.weight.shape[1]:
    return compiled_prefill(x,layer.weight,bias)
   return original_prefill(self,layer,x,bias)
  u.UnquantizedLinearMethod.apply=apply_prefill
 except BaseException:
  import traceback
  traceback.print_exc()
  os._exit(86)
if os.environ.get('ENGINE_ROW_WARP')=='1':
 try:
  import torch
  from sglang.srt.layers.quantization import unquant as u
  original_warp=u.UnquantizedLinearMethod.apply
  warp_kernel=None
  warp_tactics={}
  def apply_warp(self,layer,x,bias=None):
   global warp_kernel
   if x.is_cuda and x.ndim==2 and (x.shape[0]==16 or (x.shape[0]==4 and os.environ.get('ENGINE_WARP_B4')=='o' and layer.weight.shape[1]==2048)) and x.dtype==torch.bfloat16 and layer.weight.dtype==torch.bfloat16 and x.stride()==(x.shape[1],1) and layer.weight.shape[0]<layer.weight.shape[1]:
    if warp_kernel is None:
     assert not torch.cuda.is_current_stream_capturing()
     assert torch.cuda.get_device_capability()==(12,0)
     from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as kernel
     kernel._COMPUTE_WARPS=1
     props=torch.cuda.get_device_properties(x.device)
     kernel._SMEM_CAPACITY=props.shared_memory_per_block_optin
     kernel._SM_SMEM_BYTES=props.shared_memory_per_multiprocessor
     warp_kernel=kernel
    m,k=x.shape;n=layer.weight.shape[0]
    key=(m,n,k)
    if key not in warp_tactics:
     warp_tactics[key]=warp_kernel.default_tactic(m,n,k)
     print('ENGINE_WARP_TACTIC',key,warp_tactics[key],'threads',(2+warp_tactics[key].b_loader_warps+1)*32,'smem',warp_kernel._smem_bytes(warp_tactics[key]),flush=True)
    out=torch.empty((m,n),dtype=x.dtype,device=x.device)
    return warp_kernel.run_warp_splitk_dense(x,layer.weight.T,out,False,warp_tactics[key],bias=bias)
   return original_warp(self,layer,x,bias)
  u.UnquantizedLinearMethod.apply=apply_warp
 except BaseException:
  import traceback
  traceback.print_exc()
  os._exit(86)
