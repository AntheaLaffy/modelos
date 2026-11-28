#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One fixed CPU arithmetic case per actual geometry; differences are numbers."""
import argparse
import json
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from adapters import TraceAdapters


def difference(a, b):
    x, y = a.detach().float(), b.detach().float()
    error = x-y
    return dict(elements=x.numel(), mismatches=int(torch.count_nonzero(error)),
        max_abs=float(error.abs().max()), rms=float(error.square().mean().sqrt()),
        finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()))


@torch.no_grad()
def validate(dataset):
    from types import SimpleNamespace
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNorm,eager_attention_forward,l2norm,torch_chunk_gated_delta_rule)
    torch.set_num_threads(1)
    torch.manual_seed(20261128)
    adapter = TraceAdapters(dataset)
    report = dict(scope="CPU synthetic arithmetic, fixed128-token prompt; no performance or GPU test",
                  adapters=adapter.description(),results={})
    hidden = torch.randn(1,128,5120,dtype=torch.bfloat16)
    norm = Qwen3_5RMSNorm(5120,eps=1e-6).to(torch.bfloat16)
    norm.weight.copy_(torch.randn_like(norm.weight)*0.1)
    expected = norm(hidden)
    output = adapter.qwen_offset_rmsnorm(hidden,norm.weight)
    naive = adapter.reference(adapter.RMS,hidden.reshape(-1,5120),
        torch.add(norm.weight.float(),1).to(torch.bfloat16)).reshape(hidden.shape)
    report["results"]["rmsnorm"] = dict(
        source=difference(output,expected),bf16_effective_weight=difference(naive,expected))
    cfg=AutoConfig.from_pretrained("/local-nvme/models/qwen3.8-27b-nvfp4",local_files_only=True).text_config
    cfg._attn_implementation="eager"
    mask=create_causal_mask(config=cfg,inputs_embeds=hidden,attention_mask=None,past_key_values=None)
    ptr=torch.tensor([0,128],dtype=torch.int32)
    for kv_heads in [4,2]:  # the two actual model geometries, not a parameter sweep
        q=torch.randn(128,24,256,dtype=torch.bfloat16)
        k=torch.randn(128,kv_heads,256,dtype=torch.bfloat16)
        v=torch.randn_like(k)
        before=adapter.calls.copy()
        output,lse=adapter.grouped_causal_attention(q,k,v,ptr,ptr,256**-0.5)
        source,_=eager_attention_forward(SimpleNamespace(num_key_value_groups=24//kv_heads,training=False),
            q.permute(1,0,2).unsqueeze(0),k.permute(1,0,2).unsqueeze(0),
            v.permute(1,0,2).unsqueeze(0),mask,256**-0.5,dropout=0.0)
        report["results"][f"gqa24_kv{kv_heads}_d256"]=dict(
            source=difference(output,source.squeeze(0)),shape=list(output.shape),
            lse_shape=list(lse.shape),stock_calls=dict(adapter.calls-before))
    q=l2norm(torch.randn(128,16,128,dtype=torch.bfloat16).float(),dim=-1,eps=1e-6)
    k=l2norm(torch.randn(128,16,128,dtype=torch.bfloat16).float(),dim=-1,eps=1e-6)
    v=torch.randn(128,48,128,dtype=torch.bfloat16)
    initial=torch.randn(2,48,128,128)*0.01
    A_log=torch.randn(48)*0.1
    a=torch.randn(128,48,dtype=torch.bfloat16)
    b=torch.randn_like(a);dt_bias=torch.randn(48)*0.1
    cu=torch.tensor([0,64,128],dtype=torch.int64)
    before=adapter.calls.copy()
    output,state=adapter.gdn_gva48(q,k,v,initial,A_log,a,dt_bias,b,cu,128**-0.5)
    decay=-torch.exp(A_log.float())*torch.nn.functional.softplus(a.float()+dt_bias.float())
    variants={}
    for precision,beta in [("fp32",torch.sigmoid(b.float())),("bf16",torch.sigmoid(b).float())]:
        values=[];states=[]
        for seq,(start,end) in enumerate([(0,64),(64,128)]):
            value,new_state=torch_chunk_gated_delta_rule(
                q[start:end].repeat_interleave(3,dim=1).unsqueeze(0),
                k[start:end].repeat_interleave(3,dim=1).unsqueeze(0),v[start:end].unsqueeze(0),
                decay[start:end].unsqueeze(0),beta[start:end].unsqueeze(0),
                initial_state=initial[seq].transpose(-1,-2).unsqueeze(0),
                output_final_state=True,use_qk_l2norm_in_kernel=False)
            values.append(value.squeeze(0).to(torch.bfloat16))
            states.append(new_state.squeeze(0).transpose(-1,-2))
        variants[precision]=dict(output=difference(output,torch.cat(values,dim=0)),
            state=difference(state,torch.stack(states,dim=0)))
    report["results"]["gdn16_v48_d128"]=dict(source_gate_precision=variants,
        output_shape=list(output.shape),state_shape=list(state.shape),
        stock_calls=dict(adapter.calls-before))
    report["calls"]=dict(adapter.calls)
    report["interpretation"]="Reported arithmetic differences are not acceptance gates. Source rounding and chunked/sequential accumulation remain explicit."
    return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--definitions",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();report=validate(a.definitions)
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["results"]))
if __name__=="__main__":main()
