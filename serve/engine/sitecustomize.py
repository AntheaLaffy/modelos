"""Opt-in SGLang BF16 kernel selection with the stock path available."""
import os
if os.environ.get('ENGINE_CERTIFIED_HEAD') == '1':
 import head_hook
 head_hook.install()
if os.environ.get('ENGINE_MM') in ('triton-b16','triton-b16-kv2','triton-autotune','triton-b16-exhaustive','triton-b16-exhaustive-kv8','triton-high-exhaustive'):
 try:
  import torch
  import torch.nn.functional as F
  from sglang.srt.layers.quantization import unquant as u
  def linear(x,w,b=None):
   return F.linear(x,w,b)
  compiled=torch.compile(linear,fullgraph=True,dynamic=False,options={
   'max_autotune':True,'max_autotune_gemm_search_space':('EXHAUSTIVE' if 'exhaustive' in os.environ['ENGINE_MM'] else 'DEFAULT'),'max_autotune_gemm_backends':('ATEN,TRITON' if os.environ['ENGINE_MM'] in ('triton-autotune','triton-high-exhaustive') else 'TRITON'),'triton.cudagraphs':False,**({'triton.enable_persistent_tma_matmul':False}if os.environ['ENGINE_MM']=='triton-high-exhaustive'else{})})
  original=u.UnquantizedLinearMethod.apply
  def apply(self,layer,x,bias=None):
   if x.is_cuda and x.ndim==2 and x.shape[0] in ((32,64) if os.environ['ENGINE_MM']=='triton-high-exhaustive' else (4,16) if os.environ['ENGINE_MM']=='triton-autotune' else (16,)) and x.dtype==torch.bfloat16 and layer.weight.dtype==torch.bfloat16:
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
   if (
    x.is_cuda and x.ndim==2 and x.dtype==torch.bfloat16
    and layer.weight.dtype==torch.bfloat16 and x.stride()==(x.shape[1],1)
    and (
     (x.shape[0]==16 and layer.weight.shape[0]<layer.weight.shape[1])
     or (x.shape[0]==4 and (
      (os.environ.get('ENGINE_WARP_B4')=='o' and layer.weight.shape[1]==2048
       and layer.weight.shape[0]<layer.weight.shape[1])
      or (os.environ.get('ENGINE_QKV_WARP')=='1'
          and layer.weight.shape[0]==4*layer.weight.shape[1])
     ))
    )
   ):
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

if os.environ.get('ENGINE_QK_STOCK_FMA')=='1':
 try:
  import torch
  from sglang.srt.models.qwen3 import Qwen3Attention
  from sglang.srt.layers.rotary_embedding import RotaryEmbedding
  from sglang.kernels.ops.diffusion.rope import qknorm_rope_jit as qkr
  if os.environ.get('ENGINE_QK_STOCK_FMA')=='1':
   original_qkr_load=qkr.load_jit
   def stock_fma_load(name,*args,**kwargs):
    assert kwargs['cuda_files']==['diffusion/qknorm_rope.cuh']
    kwargs['cuda_files']=[os.environ['ENGINE_QK_HEADER']]
    return original_qkr_load('engine_stock_fma_'+name,*args,**kwargs)
   qkr.load_jit=stock_fma_load

  original_prepare=Qwen3Attention.forward_prepare_native
  def prepare_stock_fma(self,positions,hidden_states):
   if hidden_states.shape[0] not in tuple(map(int,os.environ.get('ENGINE_QK_BATCHES','1,4,16').split(','))) or type(self.rotary_emb)is not RotaryEmbedding:
    return original_prepare(self,positions,hidden_states)
   qkv,_=self.qkv_proj(hidden_states)
   q,k,v=qkv.split([self.q_size,self.kv_size,self.kv_size],dim=-1)
   qo=torch.empty_like(q);ko=torch.empty_like(k)
   qkr.fused_qknorm_rope_out_of_place(
    q.view(-1,self.num_heads,self.head_dim),k.view(-1,self.num_kv_heads,self.head_dim),
    qo.view(-1,self.num_heads,self.head_dim),ko.view(-1,self.num_kv_heads,self.head_dim),
    self.q_norm.weight,self.k_norm.weight,self.rotary_emb.cos_sin_cache,positions,
    is_neox=self.rotary_emb.is_neox_style,eps=self.q_norm.variance_epsilon,
    head_dim=self.head_dim,rope_dim=self.rotary_emb.rotary_dim,round_norm_before_rope=True)
   return qo,ko,v
  Qwen3Attention.forward_prepare_native=prepare_stock_fma
 except BaseException:
  import traceback
  traceback.print_exc()
  os._exit(86)
