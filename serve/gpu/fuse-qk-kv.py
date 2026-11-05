"""Fuse SGLang's existing QK/RoPE + KV-pack source into the paged-cache path.

No new kernel definition: adapt the upstream PackKV kernel's destination to
existing token-pool indices. Keep its reduction, RoPE and vector-copy code.
Generated CUDA source stays private; preserve the source file/license text.
"""
import argparse
from pathlib import Path
import re

def prepare(source,output):
    text=source.read_text()
    needle='struct QKNormRopePackKVParams : QKNormRopeParams {\n'
    assert text.count(needle)==1
    text=text.replace(needle,needle+'  const int64_t* __restrict__ cache_locations_ptr;\n')
    patterns=[
        r'const uint32_t packed_token_id =\s*batch_id \* \(params.prefix_tokens \+ params.suffix_tokens\) \+\s*\(copy_prefix \? sequence_id : params.prefix_tokens \+ sequence_id\);',
        r'const uint32_t packed_token_id =\s*batch_id \* \(params.prefix_tokens \+ params.suffix_tokens\) \+ params.prefix_tokens \+ sequence_id;']
    for pattern in patterns:
        text,count=re.subn(pattern,'const uint32_t packed_token_id = static_cast<uint32_t>(params.cache_locations_ptr[token_id]);',text)
        assert count==1,(pattern,count)
    before,pack=text.split('struct QKNormRopePackKVKernel {',1)
    needle='      const tvm::ffi::TensorView positions,\n'
    assert pack.count(needle)==1
    pack=pack.replace(needle,needle+'      const tvm::ffi::TensorView cache_locations,\n')
    needle='    TensorMatcher({B, T, K, D}).with_dtype<DType>().with_device(device).verify(packed_k).verify(packed_v);'
    assert pack.count(needle)==1
    pack=pack.replace(needle,'    TensorMatcher({-1, K, D}).with_dtype<DType>().with_device(device).verify(packed_k).verify(packed_v);\n    TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(cache_locations);\n    RuntimeCheck(prefix_tokens == 0 && suffix_tokens == 1, "Paged fusion is decode-only");')
    needle='    params.suffix_tokens = static_cast<uint32_t>(suffix_tokens);'
    assert pack.count(needle)==1
    pack=pack.replace(needle,needle+'\n    params.cache_locations_ptr = static_cast<const int64_t*>(cache_locations.data_ptr());')
    output.write_text(before+'struct QKNormRopePackKVKernel {'+pack)

def install():
    import os
    import torch
    from sglang.srt.models.qwen3 import Qwen3Attention
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    from sglang.kernels.ops.diffusion.rope import qknorm_rope_jit as qkr
    from sglang.kernels.jit.utils import load_jit,make_cpp_args,is_arch_support_pdl
    modules={};original_init=Qwen3Attention.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        # Reuse the production model's existing fused-KV call/skip-store branch.
        self.use_fused_qk_norm_rope=True
    def fused(self,positions,hidden_states,forward_batch,k_cache,v_cache):
        eligible=tuple(map(int,os.environ.get('GPU_FUSE_BATCHES','1,4,16').split(',')))
        if hidden_states.shape[0]not in eligible:
            q,k,v=self.forward_prepare_native(positions,hidden_states)
            get_token_to_kv_pool().set_kv_buffer(self.attn,forward_batch.out_cache_loc,k,v)
            return q,None,None
        assert hidden_states.dtype==torch.bfloat16 and self.head_dim==128
        assert k_cache.ndim==v_cache.ndim==3 and k_cache.dtype==v_cache.dtype==torch.bfloat16
        assert k_cache.is_contiguous()and v_cache.is_contiguous()
        assert forward_batch.out_cache_loc.dtype==torch.int64
        assert self.q_norm.variance_epsilon==self.k_norm.variance_epsilon
        qkv,_=self.qkv_proj(hidden_states)
        q,k,v=qkv.split([self.q_size,self.kv_size,self.kv_size],dim=-1)
        q=q.view(-1,self.num_heads,self.head_dim);k=k.view(-1,self.num_kv_heads,self.head_dim);v=v.view_as(k)
        key=(self.head_dim,self.rotary_emb.rotary_dim,self.rotary_emb.is_neox_style,q.dtype,self.rotary_emb.cos_sin_cache.dtype)
        if key not in modules:
            args=make_cpp_args(key[0],key[1],key[2],is_arch_support_pdl(),key[3],key[4],True,False)
            modules[key]=load_jit('gpu_qknorm_rope_paged_kv',*args,cuda_files=[os.environ['GPU_FUSED_QK_HEADER']],cuda_wrappers=[('qknorm_rope_pack_kv',f'QKNormRopePackKVKernel<{args}>::run')])
        modules[key].qknorm_rope_pack_kv(q,k,v,k[:0],v[:0],k_cache,v_cache,self.q_norm.weight,self.k_norm.weight,self.rotary_emb.cos_sin_cache,positions,forward_batch.out_cache_loc,q.shape[0],0,1,self.q_norm.variance_epsilon)
        return q.reshape(q.shape[0],-1),None,None
    Qwen3Attention.__init__=init
    Qwen3Attention.forward_prepare_aiter_fused=fused

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();prepare(a.source,a.output)
