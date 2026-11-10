"""Compile model-shaped native Programs without a CUDA context.

The library linears/elementwise Programs are shared inputs. Source norm and
QKV kernels receive model dimensions; upstream SGLang attention receives the
same dimensions as compiler constants. Thin wrappers retain the native
provider's by-value ABI, not an engine launch graph.
"""
import argparse
import ctypes as c
import importlib.util
import json
from pathlib import Path
import sys

from serve.image.native_programs import pack

def cuda(source, output, configuration):
    import torch
    toolkit=Path(torch.__file__).resolve().parent.parent/'nvidia/cu13'
    rtc=c.CDLL(str(toolkit/'lib/libnvrtc.so.13'))
    rtc.nvrtcCreateProgram.argtypes=[c.POINTER(c.c_void_p),c.c_char_p,c.c_char_p,c.c_int,c.c_void_p,c.c_void_p]
    rtc.nvrtcCompileProgram.argtypes=[c.c_void_p,c.c_int,c.POINTER(c.c_char_p)]
    program=c.c_void_p()
    status=rtc.nvrtcCreateProgram(c.byref(program),source.read_bytes(),source.name.encode(),0,None,None)
    if status:raise RuntimeError(f'nvrtcCreateProgram {source}: {status}')
    try:
        defines=dict(MODEL_HIDDEN=configuration['hidden_size'],MODEL_QUERY_HEADS=configuration['num_attention_heads'],
            MODEL_KV_HEADS=configuration['num_key_value_heads'],MODEL_HEAD_DIM=configuration['head_dim'],
            MODEL_POSITIONS=configuration['max_position_embeddings'])
        options=['--std=c++17','--gpu-architecture=sm_120','--fmad=true','--include-path='+str(toolkit/'include')]
        options += ['-D'+key+'='+str(value) for key,value in defines.items()]
        argv=(c.c_char_p*len(options))(*(v.encode() for v in options))
        status=rtc.nvrtcCompileProgram(program,len(options),argv)
        size=c.c_size_t();rtc.nvrtcGetProgramLogSize(program,c.byref(size))
        log=c.create_string_buffer(size.value);rtc.nvrtcGetProgramLog(program,log)
        output.with_suffix('.log').write_bytes(log.value)
        if status:raise RuntimeError(f'NVRTC {source}: {status}: {log.value.decode()}')
        rtc.nvrtcGetCUBINSize(program,c.byref(size));binary=c.create_string_buffer(size.value)
        status=rtc.nvrtcGetCUBIN(program,binary)
        if status:raise RuntimeError(f'nvrtcGetCUBIN {source}: {status}')
        output.write_bytes(binary.raw)
    finally:rtc.nvrtcDestroyProgram(c.byref(program))
    return output

def attention(directory, config):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    q,kv,d=(config[k] for k in ('num_attention_heads','num_key_value_heads','head_dim'))
    # These adapters only reorder/default optional upstream arguments. The
    # upstream kernels own softmax, causality and partial/reduction math.
    source="""import triton
from sglang.kernels.ops.attention.decode_attention import _fwd_grouped_kernel_stage1 as decode1, _fwd_kernel_stage2 as decode2
from sglang.kernels.ops.attention.extend_attention import _fwd_kernel as extend

@triton.jit
def image_decode1(Q,K,V,scale,indptr,indices,mid,lse,splits,sq,sh,sk,skh,sv,svh,skp,skt,svp,svt,smb,smh,sms,at,ah,alen,forced,uneven,unused0,unused1):
    decode1(Q,K,V,scale,indptr,indices,mid,lse,splits,sq,sh,sk,skh,sv,svh,skp,skt,svp,svt,smb,smh,sms,
        kv_group_num=GROUP,q_head_num=QUERY,BLOCK_DMODEL=DIM,BLOCK_DPE=0,BLOCK_DV=DIM,BLOCK_N=32,BLOCK_H=16,
        MIN_BLOCK_KV=32,logit_cap=0.0,xai_temperature_len=-1,Lk=DIM,Lv=DIM,
        HAS_MLA=False,USE_PDL=False,PAGE_SIZE=1,SCORE_MOD=None,Aux0=None,
        aux0_stride_t=at,aux0_stride_h=ah,aux0_len=alen,forced_kv_splits=forced,
        USE_FORCED=False,uneven_batch=uneven,ROTATE_BATCH=False)

@triton.jit
def image_decode2(mid,lse,out,scale,indptr,splits,smb,smh,sms,so,sh,unused0,unused1):
    decode2(mid,lse,out,scale,indptr,splits,None,smb,smh,sms,so,sh,
        MAX_KV_SPLITS=8,MIN_BLOCK_KV=32,BLOCK_DV=DIM,Lv=DIM,HAS_SINK=False,USE_PDL=False)

@triton.jit
def image_extend(Q,K,V,O,KB,VB,qo,indptr,indices,scale,kscale,vscale,group,sq,sh,sk,skh,sv,svh,so,soh,sl,slh,skb,skbh,svb,svbh,skp,skt,svp,svt,batch,at,ah,alen,unused0,unused1):
    extend(Q,K,V,O,None,KB,VB,qo,indptr,indices,None,None,None,None,
        scale,kscale,vscale,group,sq,sh,sk,skh,sv,svh,so,soh,sl,slh,skb,skbh,svb,svbh,skp,skt,svp,svt,batch,
        SLIDING_WINDOW_SIZE=-1,logit_cap=0.0,xai_temperature_len=-1,Lq=DIM,Lv=DIM,
        BLOCK_DMODEL=DIM,BLOCK_DPE=0,BLOCK_DV=DIM,BLOCK_M=64,BLOCK_N=128,BLOCK_N_PREFIX=128,
        USE_CUSTOM_MASK=False,IS_CAUSAL=True,SKIP_PREFIX_CUSTOM_MASK=True,STORE_LSE=False,
        SKIP_PREFIX=False,SKIP_EXTEND=False,STORE_TRANSPOSE=False,HAS_SINK=False,USE_COMPACT_TILE_GRID=False,
        USE_EXP2=True,USE_FP8_PREFIX=False,USE_FP8_EXTEND=False,FP8_MAX=0.0,PAGE_SIZE=1,
        SCORE_MOD=None,Aux0=None,aux0_stride_t=at,aux0_stride_h=ah,aux0_len=alen)
"""
    source='import triton.language as tl\nGROUP=tl.constexpr('+str(q//kv)+')\nQUERY=tl.constexpr('+str(q)+')\nDIM=tl.constexpr('+str(d)+')\n'+source
    path=directory/'attention_abi.py';path.write_text(source)
    spec=importlib.util.spec_from_file_location('modelos_image_attention',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    specs=[
      ('attention1',module.image_decode1,
       ['*bf16']*3+['fp32']+['*i32','*i64','*fp32','*fp32','*i32']+['i32']*17+['*i32','*i8','*i8'],4,1),
      ('attention2',module.image_decode2,
       ['*fp32','*fp32','*bf16','fp32','*i32','*i32']+['i32']*5+['*i8']*2,4,2),
      ('prefill_attention',module.image_extend,
       ['*bf16']*6+['*i64','*i32','*i64']+['fp32']*3+['i32']*23+['*i8']*2,8,1)]
    entries=[]
    for role,fn,types,warps,stages in specs:
        signature=dict(zip(fn.arg_names,types,strict=True))
        kernel=triton.compile(ASTSource(fn,signature=signature),target=GPUTarget('cuda',120,32),
            options=dict(num_warps=warps,num_stages=stages))
        binary=directory/(role+'.cubin');binary.write_bytes(kernel.asm['cubin'])
        entries.append(dict(role=role,path=binary,entry=kernel.metadata.name,dynamic_shared=kernel.metadata.shared,
            provenance=dict(source=str(path),compiler='upstream SGLang/Triton',configuration=config)))
    return entries

def prepare(model, base_image, output):
    model,base_image,output=map(Path,(model,base_image,output))
    config=json.loads(model.read_text())['configuration']
    image=json.loads((base_image/'image.json').read_text())
    work=output.with_name(output.name+'-compiler');work.mkdir(parents=True,exist_ok=True)
    new=attention(work,config)
    root=Path(__file__).resolve().parents[1]/'gpu-native'
    helpers=cuda(root/'image_helpers.cu',work/'helpers.cubin',config)
    fused=cuda(root/'qkv_fusion.cu',work/'qkv.cubin',config)
    new += [dict(role=role,path=helpers,entry=entry,provenance=dict(source=str(root/'image_helpers.cu'),configuration=config))
        for role,entry in [('rms_norm','image_rms_norm'),('add_rms_norm','image_add_rms_norm')]]
    new.append(dict(role='qkv_norm_rope_store',path=fused,entry='qkv_norm_rope_store',
        provenance=dict(source=str(root/'qkv_fusion.cu'),configuration=config)))
    replace={r['role']:r for r in new};entries=[];modules={}
    with (base_image/image['payload']['file']).open('rb') as source:
        for row in image['layout']['programs']:
            role=row['role']
            if role in replace:entries.append(replace.pop(role));continue
            key=(row['offset'],row['bytes'])
            if key not in modules:
                path=work/('library-'+str(len(modules))+'.cubin')
                source.seek(row['offset']);left=row['bytes']
                with path.open('wb') as target:
                    while left:
                        data=source.read(min(left,1<<20))
                        if not data:raise EOFError('Truncated base Image Program')
                        target.write(data);left-=len(data)
                modules[key]=path
            entries.append(dict(row,path=modules[key],provenance=dict(source_image=str(base_image))))
    entries+=list(replace.values())
    result=pack(entries,output)
    (output/'compiler.json').write_text(json.dumps(dict(configuration=config,programs=[
        {k:str(v) if isinstance(v,Path) else v for k,v in row.items()} for row in new],
        boundary='offline compilation only; no GPU context or inference qualification'),indent=2)+'\n')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path);parser.add_argument('base_image',type=Path);parser.add_argument('output',type=Path)
    a=parser.parse_args();prepare(a.model,a.base_image,a.output)
