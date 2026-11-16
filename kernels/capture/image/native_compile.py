"""Compile model-shaped native Programs without a CUDA context.

The library linears/elementwise Programs are shared inputs. Attention and the
norm/QK/rope/KV helpers are the vendored upstream SGLang sources compiled
unchanged with the Image's own dimensions as compiler constants. Thin wrapper
lines only instantiate upstream templates; they add no arithmetic.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

from kernels.capture.image.native_programs import pack
from tools.paths import paths


def cuda(sources, output, defines=()):
    """Compile vendored upstream sources with nvcc, as the upstream JIT does."""
    toolkit = paths['cuda']
    site = paths['venvs'] / 'perf-sglang/lib/python3.12/site-packages'
    includes = [site,
                site / 'sglang/kernels/jit/include', site / 'tvm_ffi/include',
                site / 'torch/include']
    command = [str(toolkit / 'bin/nvcc'), '-std=c++20', '-O3', '-arch=sm_120',
               '-cubin', '--expt-relaxed-constexpr', '-DSGL_CUDA_ARCH=1200',
               '-o', str(output), *map(str, sources)]
    command += ['-I' + str(path) for path in includes]
    command += [f'-D{key}={value}' for key, value in defines]
    result = subprocess.run(command, capture_output=True, text=True)
    output.with_suffix('.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f'nvcc {output}: {result.stdout}{result.stderr}')
    return output


def text_entries(binary):
    """Every .text.<entry> name in a cubin: the kernel entries it defines."""
    blob = Path(binary).read_bytes()
    shoff, = struct.unpack_from('<Q', blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', blob, 0x3a)
    rows = [struct.unpack_from('<IIQQQQIIQQ', blob, shoff + index * shentsize)
            for index in range(shnum)]
    names = rows[shstrndx][4]
    found = set()
    for row in rows:
        start = names + row[0]
        name = blob[start:blob.index(b'\0', start)].decode()
        if name.startswith('.text.'):
            found.add(name[len('.text.'):])
    return found


def upstream_entries(config):
    """Upstream's own mangled entry for each instantiation at these dimensions."""
    hidden, head = config['hidden_size'], config['head_dim']
    kv = config['num_key_value_heads'] * head * 2
    return {
        'rms_norm': f'_ZN6sglang11rmsnorm_ctaILl{hidden}ELb0E13__nv_bfloat16EEvNS_13RMSNormParamsE',
        'add_rms_norm': '_ZN6sglang28fused_add_rmsnorm_reg_kernelILb0E13__nv_bfloat16Li32EEEvPT0_S3_PKS2_if',
        'qk_norm': '_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE',
        'rope': f'_ZN6sglang17fused_rope_kernelILb1ELl{head}ELb1E13__nv_bfloat16S1_lLj16EEEvNS_15FusedRopeParamsE',
        'kv_store': f'_ZN6sglang20store_kvcache_kernelILl{kv}ELl{kv}ELj128ELb1ElEEvNS_18StoreKVCacheParamsE',
    }


def upstream(directory, config):
    """The vendored SGLang elementwise sources, instantiated at Image dimensions."""
    hidden, head = config['hidden_size'], config['head_dim']
    kv = config['num_key_value_heads'] * head * 2
    source = directory / 'upstream.cu'
    source.write_text(
        '#include "sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh"\n'
        '#include "sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh"\n'
        '#include "sglang/kernels/jit/csrc/elementwise/qknorm.cuh"\n'
        '#include "sglang/kernels/jit/csrc/elementwise/rope.cuh"\n'
        '#include "sglang/kernels/jit/csrc/elementwise/kvcache.cuh"\n'
        f'template struct sglang::RMSNormKernel<{hidden},false,sglang::bf16_t>;\n'
        'template struct sglang::FusedAddRMSNormKernel<false,sglang::bf16_t>;\n'
        f'template struct sglang::QKNormKernelWarp<{head},true,sglang::bf16_t,true>;\n'
        f'template struct sglang::FusedRopeKernel<true,{head},true,sglang::bf16_t,sglang::bf16_t>;\n'
        f'template struct sglang::StoreKVCacheKernel<{kv},{kv},128,true>;\n')
    binary = cuda([source], directory / 'upstream.cubin')
    entries = upstream_entries(config)
    compiled = text_entries(binary)
    missing = [role for role, entry in entries.items() if entry not in compiled]
    if missing:
        raise ValueError('Compiled upstream kernel entries missing: ' + ', '.join(missing))
    provenance = dict(source=str(source), compiler='upstream SGLang sources; nvcc cubin',
                      configuration=config)
    return [dict(role=role, path=binary, entry=entry, dynamic_shared=0, provenance=provenance)
            for role, entry in entries.items()]


def attention(directory, config):
    """The base Image's Triton attention Programs, recompiled from upstream.

    Kept for images that carry no attention Programs of their own; prepare()
    uses the base Image's binaries so a build only replaces what it changes.
    """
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
def image_decode1(Q,K,V,scale,indptr,indices,mid,lse,splits,sq,sh,sk,skh,sv,svh,skp,skt,svp,svt,smb,smh,sms,at,ah,alen,forced,uneven):
    decode1(Q,K,V,scale,indptr,indices,mid,lse,splits,sq,sh,sk,skh,sv,svh,skp,skt,svp,svt,smb,smh,sms,
        kv_group_num=GROUP,q_head_num=QUERY,BLOCK_DMODEL=DIM,BLOCK_DPE=0,BLOCK_DV=DIM,BLOCK_N=32,BLOCK_H=16,
        MIN_BLOCK_KV=32,logit_cap=0.0,xai_temperature_len=-1,Lk=DIM,Lv=DIM,
        HAS_MLA=False,USE_PDL=False,PAGE_SIZE=1,SCORE_MOD=None,Aux0=None,
        aux0_stride_t=at,aux0_stride_h=ah,aux0_len=alen,forced_kv_splits=forced,
        USE_FORCED=False,uneven_batch=uneven,ROTATE_BATCH=False)

@triton.jit
def image_decode2(mid,lse,out,scale,indptr,splits,smb,smh,sms,so,sh):
    decode2(mid,lse,out,scale,indptr,splits,None,smb,smh,sms,so,sh,
        MAX_KV_SPLITS=8,MIN_BLOCK_KV=32,BLOCK_DV=DIM,Lv=DIM,HAS_SINK=False,USE_PDL=False)

@triton.jit
def image_extend(Q,K,V,O,KB,VB,qo,indptr,indices,scale,kscale,vscale,group,sq,sh,sk,skh,sv,svh,so,soh,sl,slh,skb,skbh,svb,svbh,skp,skt,svp,svt,batch,at,ah,alen):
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
       ['*bf16']*3+['fp32']+['*i32','*i64','*fp32','*fp32','*i32']+['i32']*17+['*i32'],4,1),
      ('attention2',module.image_decode2,
       ['*fp32','*fp32','*bf16','fp32','*i32','*i32']+['i32']*5,4,2),
      ('prefill_attention',module.image_extend,
       ['*bf16']*6+['*i64','*i32','*i64']+['fp32']*3+['i32']*23,8,1)]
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
    # Template constants belong to the Image, not to the model used to supply
    # shared library entries. Reuse attention bytes only at the same compiled
    # Q/KV/head geometry. Instantiate the unchanged upstream source otherwise.
    new=upstream(work,config)
    attention_shape = ('num_attention_heads', 'num_key_value_heads', 'head_dim')
    if any(config[k] != image['configuration'][k] for k in attention_shape):
        new += attention(work,config)
    replace={r['role']:r for r in new};entries=[];modules={}
    # A base Image that fused QK norm, rope and KV store has one program where
    # this build has three; the three upstream launches supersede it. The base
    # Image's assertion module is not rebuilt and stays as it is.
    superseded={'qkv_norm_rope_store'} if all(r in replace for r in ('qk_norm','rope','kv_store')) else set()
    with (base_image/image['payload']['file']).open('rb') as source:
        for row in image['layout']['programs']:
            role=row['role']
            if role in superseded:continue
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
    parser.add_argument('--dry-run',action='store_true')
    a=parser.parse_args()
    if a.dry_run:
        config=json.loads(a.model.read_text())['configuration']
        base=json.loads((a.base_image/'image.json').read_text())['configuration']
        shape=('num_attention_heads','num_key_value_heads','head_dim')
        print(json.dumps(dict(model=str(a.model),base_image=str(a.base_image),output=str(a.output),
            compile_upstream_elements=True,compile_upstream_attention=any(config[k]!=base[k] for k in shape),
            configuration=config,boundary='offline original Program instantiation only; no Image publication, GPU or kernel build'),indent=2))
    else:
        prepare(a.model,a.base_image,a.output)