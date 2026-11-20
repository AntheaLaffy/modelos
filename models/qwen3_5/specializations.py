# SPDX-License-Identifier: MIT
"""Address-free original specialization facts for the hybrid Image producer.

This HOST observer decodes existing captures. The seven launch words are a
witness, not a runtime policy for other shapes. Nine following words carry
explicit per-operation constexpr/scalar facts; no raw parameter block, pointer,
CUDA function handle, context or source tensor address enters the bank.
"""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import fp8_context,source_graphs,packed,gemv_specialization
from models.qwen3_5.image import programs
from models.qwen3_5.norm import threads_per_row
from models.qwen3_5.attention import signature
from models.qwen3_5.blockscaled import arguments
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from models.qwen3_5.prefill import STAGES as PREFILL_STAGES,facts as prefill_facts
from models.qwen3_5.prefill_qkv import NAME as QKV_PREPARE,facts as qkv_facts

HEADER=struct.Struct('<8sII')
RECORD=struct.Struct('<18I')
OPS=('Convolution','Recurrence','GatedNorm','Fp8Quant','Fp8Gemv','Fp4Gemm','Fp4Quant','Fp4SiluQuant',
     'PagedAttention','AttentionMerge','Fp8Gemm','KvStore','GateVector','GateMatrix','GateReduction',
     'QkRopeGate','SigmoidGate','RmsNorm','ResidualNorm','KvDivide','KvFloat8','LogitsFloat32','SiluMul',
     'Embedding','ArgMax','ReferenceCacheTrack','PrefillConvolution','PrefillGating','PrefillL2','PrefillCumsum',
     'PrefillKkt','PrefillRecompute','PrefillState','PrefillOutput','PrefillNorm','PrefillQkv','Fp8Nvjet','Fp4QuantTma','GateTensor','PrefillAttention','MtpInput','MtpRope','MtpVector','MtpMatrix','MtpTensor','MtpReduction','MtpGdn')
def bits(value):return struct.unpack('<I',struct.pack('<f',value))[0]
def u32(p,at):return struct.unpack_from('<I',p,at)[0]

def facts(node,logical,tensors):
    name=node['name'];p=packed(node['parameters']);a=logical or {}
    words=lambda *keys:[a[k] for k in keys]
    if name==QKV_PREPARE:return 'PrefillQkv',qkv_facts(a)
    for stage,entry,_ in PREFILL_STAGES:
        if name==entry and (stage!='Norm' or a.get('Z_IS_3D')):
            return 'Prefill'+stage,prefill_facts(stage,a)
    if name=='_fused_qkvzba_causal_conv1d_update_contiguous_kernel':
        return 'Convolution',words('BLOCK_SIZE','NUM_STATE_SLOTS','KERNEL_WIDTH','QKV_DIM','V_DIM','NUM_V_HEADS')+[int(a['SILU_ACTIVATION']),int(a['HAS_BIAS'])]
    if name=='fused_recurrent_gated_delta_rule_packed_decode_kernel':
        return 'Recurrence',words('BV','BK')+[bits(a['scale'])]+words('H','HV','K','V')+[bits(a['SOFTPLUS_THRESHOLD']),int(a['USE_QK_L2NORM_IN_KERNEL'])]
    if name=='_layer_norm_fwd_1pass_kernel':
        flags=sum(int(a[k])<<i for i,k in enumerate(['HAS_BIAS','HAS_Z','Z_IS_3D','NORM_BEFORE_GATE','IS_RMS_NORM','QUANT']))
        return 'GatedNorm',words('BLOCK_N','ROWS_PER_BLOCK')+[bits(a['eps'])]+words('N','Z_HEADS')+[flags]
    if name=='_static_quant_fp8':
        return 'Fp8Quant',[a['BLOCK'],bits(a['fp8_min']),bits(a['fp8_max']),int(a['REPEAT_SCALE']),int(a['USE_PDL'])]
    if 'sm120_fp8_gemv_kernel' in name:
        n,k,rows,unroll,warps=gemv_specialization(name);return 'Fp8Gemv',[n,k,rows*warps,unroll,warps]
    if name.startswith('_ZN7cutlass13device_kernel'):return 'Fp4Gemm',[] # Shape templates own all descriptors.
    if 'quantize_with_block_size_tma' in name:return 'Fp4QuantTma',[u32(p,48)]
    if 'quantize_with_block_size' in name:return 'Fp4Quant',[u32(p,48)]
    if 'cvt_fp16_to_fp4_expert' in name:return 'Fp4SiluQuant',[p[48],u32(p,52)]
    if 'BatchPrefillWithPagedKVCacheKernel' in name:
        fields=arguments(signature(name),'flashinfer::KernelTraits');dims=[int(fields[i].removesuffix('u'))*16 for i in (4,5)]
        mask=int(fields[0].rsplit(')',1)[-1]);tile=int(fields[1].removesuffix('u'))
        # Each Op is the original typed factory: the decode16 noncausal entry
        # and the prefill64 causal entry must never share an identity.
        if (mask,tile)==(0,16):op='PagedAttention'
        elif (mask,tile)==(1,64):op='PrefillAttention'
        else:raise ValueError('Unsupported original attention mask/tile factory')
        return op,dims+list(struct.unpack_from('<6I',p,232))+[u32(p,300)]
    if 'PersistentVariableLengthMergeStatesKernel' in name:
        t=arguments(signature(name),'flashinfer::PersistentVariableLengthMergeStatesKernel');n=lambda i:int(t[i].removesuffix('u'))
        return 'AttentionMerge',[n(0),n(1),n(2),n(3)]
    if name.startswith('nvjet_sm120_qqtst_'):return 'Fp8Nvjet',[] # Exact shape templates retain TMA descriptors.
    if name.startswith('sm89_xmma_gemm_e4m3'):return 'Fp8Gemm',[] # Shape templates own all descriptors.
    if 'store_kvcache_kernel' in name:
        t=arguments(signature(name),'sglang::store_kvcache_kernel');return 'KvStore',[int(v.rstrip('lu')) for v in t[:3]]+[int(t[3]=='true'),8 if t[4]=='long' else 4]
    if 'gemvx' in name:return 'GateVector',[u32(p,68),u32(p,64),node['block'][0]]
    for variant, entry in enumerate(('cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8',
                                     'cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8')):
        if entry in name:
            return 'GateMatrix',[u32(p,4),u32(p,8),u32(p,32),u32(p,20),u32(p,0),variant]
    if 'cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8' in name:
        return 'GateTensor',[u32(p,4),u32(p,8),u32(p,32),u32(p,20),u32(p,0),0]
    if 'splitKreduce_kernel' in name:return 'GateReduction',[]
    if name=='_fused_qk_rmsnorm_rope_gate_kernel':
        return 'QkRopeGate',words('NUM_Q_HEADS','NUM_KV_HEADS','HEAD_DIM','ROTARY_DIM')+[bits(a['EPS']),bits(a['WEIGHT_SHIFT'])]+words('HEAD_BLOCK','ROT_HALF_BLOCK')+[sum(int(a[k])<<i for i,k in enumerate(['FP16','HAS_PASS','HAS_GATE','MROPE','ENABLE_PDL','EXPLICIT_ROPE_FMA']))]
    if name=='_fused_sigmoid_mul_kernel':return 'SigmoidGate',words('hidden_dim','HEAD_DIM','BLOCK_H')+[int(a['QUANT'])]
    if 'flashinfernormkernelsrmsnormRMSNormKernel' in name or 'flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel' in name:
        fused='FusedAddRMSNormKernel' in name;weight=struct.unpack_from('<Q',p,32 if fused else 16)[0]
        t=next(t for t in tensors if t['address']==weight and t['dtype']=='torch.bfloat16' and len(t['shape'])==1);n=t['shape'][0]
        return ('ResidualNorm' if fused else 'RmsNorm'),[n,node['block'][0]//threads_per_row(n),u32(p,48)]
    if 'DivFunctor' in name:return 'KvDivide',[128,4]
    if 'ConvertToFloat8E4M3fnOp' in name:return 'KvFloat8',[4,128,8]
    if name=='softcap_inplace_logits_kernel':return 'LogitsFloat32',[a['BLOCK_SIZE'],int(a['CAST_TO_FP32']),int(a['APPLY_SOFTCAP'])]
    if 'act_and_mul_kernel' in name:return 'SiluMul',[]
    if 'indexSelectSmallIndex' in name:return 'Embedding',[2,2,0xfffffffe,2,8]
    if 'ArgMaxOpsIf' in name:return 'ArgMax',[512,1,4,4] # Source ReduceOp vector/block geometry, not runtime SM properties.
    if name=='track_mamba_state_if_needed_kernel':
        # Retain its identity explicitly. This is SGLang prefix-cache policy,
        # not a decoder arithmetic stage or an implicit native no-op.
        return 'ReferenceCacheTrack',words('CONV_CHUNK','SSM_CHUNK','NUM_CONV_CHUNKS','NUM_SSM_CHUNKS','BS_POW2','BLOCK_SIZE')+[int(a['check_freed_slots'])]
    raise ValueError('Unknown original specialization: '+name)

def pack_record(program,op,launch,extra):
    if op not in OPS or len(extra)>9:raise ValueError('Unknown/oversized specialization facts')
    values=[OPS.index(op),program,*launch,*extra,*([0]*(9-len(extra)))]
    if len(launch)!=7 or any(type(v) not in (int,bool) or not 0<=v<=0xffffffff for v in values):raise ValueError('Invalid source scalar fact')
    return RECORD.pack(*values)

def decode(manifest,module_plan,serving,inventories,functions):
    manifest=json.loads(Path(manifest).read_text());modules,selected,lookup,_=programs(module_plan,serving,functions)
    published=manifest['layout']['programs'];code_at=manifest['layout']['programs_offset']
    if selected!=[dict(row,offset=row['offset']-code_at) for row in published]:raise ValueError('Original program order differs from the published Image')
    witnesses={}
    for inventory,linear in inventories:
        data,tensors,events=fp8_context(inventory,linear_variants=linear)
        nodes=[(graph['pid'],graph['phase'],n) for graph in source_graphs(events,linear_variants=linear) for n in graph['nodes'] if n['type']==0]
        nodes += [(n['pid'],n['phase'],n) for n in data['launches'] if 'ArgMaxOpsIf' in n['name'] and n['parameters'] and n['phase'].startswith('production-')]
        prefill_names={entry for _,entry,_ in PREFILL_STAGES}
        nodes += [(n['pid'],n['phase'],n) for n in data['launches'] if n['name'] in prefill_names and n['parameters'] and n['phase'].startswith('production-')]
        nodes += [(n['pid'],n['phase'],n) for n in data['launches'] if n['name']==QKV_PREPARE and n['parameters'] and n['phase'].startswith('prefill-QKV-')]
        launches={(n['pid'],n['function'],n['name']):n for n in data['launches'] if n.get('module_paths')}
        triton={(n['pid'],n['function'],n['name']):n['arguments'] for n in data['triton']}
        for pid,phase,node in nodes:
            key=(pid,node['function'],node['name']);source=launches[key];module=str(Path(source['module_paths'][0]).resolve());program=lookup.get((module,node['name']))
            if program is None or program in witnesses:continue
            abi=[(p['index'],p['offset'],p['size']) for p in node['parameters']]
            if parameter_layout(elf_sections(Path(module))[0],node['name'])!=abi:raise ValueError('Original specialization ELF ABI differs: '+node['name'])
            op,extra=facts(node,triton.get(key),tensors['tensors']);launch=[*node['grid'],*node['block'],node['dynamic_shared']]
            raw=pack_record(program,op,launch,extra)
            witnesses[program]=dict(program=program,op=op,entry=node['name'],module=module,inventory=str(inventory),phase=phase,
                launch_witness=launch,constants=extra,parameter_bytes=len(packed(node['parameters'])),abi=abi,raw=raw)
    expected=[i for i,p in enumerate(published) if not p.get('function_only',False)]
    missing=[i for i in expected if i not in witnesses]
    if missing:raise ValueError('Missing original specialization witnesses: '+','.join(map(str,missing)))
    rows=[witnesses[i] for i in expected];bank=HEADER.pack(b'MOSSPC01',1,len(rows))+b''.join(r.pop('raw') for r in rows)
    return bank,dict(format='modelos-qwen35-specializations-v1',programs=len(published),records=rows,bytes=len(bank),
        boundary='HOST original ELF/graph/Triton constexpr and explicit scalar facts only; launch witnesses are not a runtime policy; no captured addresses/parameters, Image mutation, Mapping/upload/GPU/inference')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--module-plan',type=Path,required=True)
    p.add_argument('--serving',type=Path,required=True);p.add_argument('--linears',type=Path,action='append',default=[]);p.add_argument('--functions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    bank,report=decode(a.manifest,a.module_plan,a.serving,[(a.serving,False)]+[(v,True) for v in a.linears],a.functions)
    with a.output.open('xb') as f:f.write(bank)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(records=len(report['records']),bytes=len(bank),boundary=report['boundary'])))

if __name__=='__main__':main()
