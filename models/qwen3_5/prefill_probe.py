# SPDX-License-Identifier: MIT
"""Observe installed original prefill helpers and loaded large-row linears.

Offline post-load extraction only. CUDA, all kernels and tensor arithmetic
belong to the original Torch/SGLang/FlashInfer implementations.
"""
import json
from pathlib import Path
from models.qwen3_5 import probe

PREFIXES=(
    'model.layers.0.linear_attn.in_proj_qkvz',
    'model.layers.0.linear_attn.in_proj_ba',
    'model.layers.0.linear_attn.out_proj',
    'model.layers.3.qkv_proj',
    'model.layers.0.mlp.gate_up_proj',
    'model.layers.0.mlp.down_proj',
)

def geometry(model):
    source=dict(model.named_modules()).get('model.layers.0.linear_attn')
    if source is None:raise ValueError('Missing original loaded GDN module')
    result=tuple(getattr(source,key) for key in ('num_k_heads','num_v_heads','head_k_dim','head_v_dim'))
    if any(type(n) is not int or n<=0 for n in result) or result[2]!=result[3] or result[2]>512:
        raise ValueError('Unsupported original GDN QKV helper geometry')
    return result

def split(packed,shape):
    kh,vh,kd,vd=shape;rows=packed.shape[0]
    if packed.ndim!=2 or packed.shape[1]!=2*kh*kd+vh*vd:raise ValueError('Original convolved QKV sample extent differs')
    q,k,v=packed.split((kh*kd,kh*kd,vh*vd),dim=-1)
    return q.view(rows,kh,kd),k.view(rows,kh,kd),v.view(rows,vh,vd)

def capture(model,root,*,rows):
    import torch
    from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd,l2norm_fwd
    if not rows or len(set(rows))!=len(rows) or any(type(n) is not int or n<=1 for n in rows):raise ValueError('Invalid original prefill sample row counts')
    root=Path(root);root.mkdir(parents=True,exist_ok=False);phase=root.parent/'phase';previous=phase.read_text()
    shape=geometry(model);kh,vh,kd,vd=shape;device=next(model.parameters()).device
    report=dict(format='modelos-original-prefill-variants-v1',complete=False,rows=rows,geometry=list(shape),qkv=[],linears=[],
        boundary='Diagnostic original strided-QKV helper and loaded quant_method.apply graphs, synthetic inputs and original two-replay spread only; no HTTP timing, weight copy, native inference or complete prefill recipe')
    linears=dict(format='modelos-original-linear-variants-v2',complete=False,row_counts=rows,cases=[],boundary=report['boundary'])
    manifest=root/'prefill.json'
    def save():
        manifest.write_text(json.dumps(report,indent=2)+'\n')
        (root/'linears.json').write_text(json.dumps(linears,indent=2)+'\n')
    save()
    try:
        with torch.inference_mode():
            for count in rows:
                generator=torch.Generator(device=device);generator.manual_seed(271828)
                packed=torch.randn((count,2*kh*kd+vh*vd),dtype=torch.bfloat16,device=device,generator=generator)
                q,k,v=split(packed,shape);tag=f'prefill-QKV-M{count}'
                phase.write_text(tag+'-warmup');stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):result=gdn_prefill_qkv_prepare_fwd(q,k,v)
                torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();del result
                graph=torch.cuda.CUDAGraph();phase.write_text(tag+'-template')
                with torch.cuda.graph(graph,stream=stream):result=gdn_prefill_qkv_prepare_fwd(q,k,v)
                case=dict(rows=count,template_phase=tag+'-template',packed=probe.tensor_view('convolved',packed),
                    inputs=[probe.tensor_view(n,t) for n,t in zip(('q','k','v'),(q,k,v))],
                    outputs=[probe.tensor_view(n,t) for n,t in zip(('normalized_q','normalized_k','dense_v'),result)],samples=[])
                probe.payload(root/(tag+'-input.bin'),packed);samples=[]
                for repeat in range(2):
                    phase.write_text(tag+f'-R{repeat}');graph.replay();torch.cuda.synchronize();cpu=[];files=[]
                    for name,tensor in zip(('q','k','v'),result):
                        filename=tag+f'-{name}-R{repeat}.bin';cpu.append(probe.payload(root/filename,tensor));files.append(filename)
                    samples.append(cpu);case['samples'].append(files)
                phase.write_text(tag+'-original-dense-reference')
                reference=(l2norm_fwd(q.contiguous()),l2norm_fwd(k.contiguous()),v.contiguous());torch.cuda.synchronize()
                reference=[probe.payload(root/(tag+f'-{name}-reference.bin'),tensor) for name,tensor in zip(('q','k','v'),reference)]
                case['repeat_mismatches']=[int(torch.count_nonzero(a!=b).item()) for a,b in zip(*samples)]
                case['original_dense_mismatches']=[int(torch.count_nonzero(a!=b).item()) for a,b in zip(samples[0],reference)]
                case['output_elements']=[t.numel() for t in samples[0]]
                case['nonfinite']=[[int(torch.count_nonzero(~torch.isfinite(t)).item()) for t in sample] for sample in samples]
                report['qkv'].append(case);save()
                del graph,result,packed,q,k,v,samples,reference,stream,cpu
                directory='linears-m%d'%count
                linear=probe.capture(model,root/directory,rows=count,prefixes=PREFIXES,phase_file=phase)
                for item in linear['cases']:
                    item=dict(item,rows=count,samples=[directory+'/'+name for name in item['samples']]);linears['cases'].append(item)
                report['linears'].append(dict(rows=count,directory=directory,complete=linear['complete'],cases=len(linear['cases'])));save()
        report['complete']=True;linears['complete']=True;save();print('MODELOS_PREFILL_CAPTURE complete rows='+str(rows),flush=True);return report
    except Exception as error:
        report['error']=repr(error);save();raise
    finally:phase.write_text(previous)
