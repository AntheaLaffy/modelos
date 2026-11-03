"""Opt-in experiment: existing Inductor/Triton GEMM for B16 BF16 linears."""
import os
if os.environ.get('ENGINE_MM')=='triton-b16':
 try:
  import torch
  import torch.nn.functional as F
  from sglang.srt.layers.quantization import unquant as u
  def linear(x,w,b=None):
   return F.linear(x,w,b)
  compiled=torch.compile(linear,fullgraph=True,dynamic=False,options={
   'max_autotune':True,'max_autotune_gemm_backends':'TRITON','triton.cudagraphs':False})
  original=u.UnquantizedLinearMethod.apply
  def apply(self,layer,x,bias=None):
   if x.is_cuda and x.ndim==2 and x.shape[0]==16 and x.dtype==torch.bfloat16 and layer.weight.dtype==torch.bfloat16:
    return compiled(x,layer.weight,bias)
   return original(self,layer,x,bias)
  u.UnquantizedLinearMethod.apply=apply
  print('ENGINE_MM=triton-b16',flush=True)
 
 except BaseException:
  import traceback
  traceback.print_exc()
  os._exit(86)