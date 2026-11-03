#!/usr/bin/env python3
"""One warmed eager decode step for real DRAM counters; separate from serving."""
import torch
from transformers import AutoModelForCausalLM

torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained('/workspaces/models/qwen3-0.6b/hf',
    torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
with torch.inference_mode():
    x=torch.arange(1000,1128,device='cuda').reshape(1,-1)
    first=model(input_ids=x,use_cache=True,logits_to_keep=1)
    ids=first.logits[:,-1].argmax(-1,keepdim=True)
    warm=model(input_ids=ids,past_key_values=first.past_key_values,use_cache=True,logits_to_keep=1)
    ids=warm.logits[:,-1].argmax(-1,keepdim=True)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    out=model(input_ids=ids,past_key_values=warm.past_key_values,use_cache=True,logits_to_keep=1)
    token=out.logits[:,-1].argmax(-1)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print('PROFILE_STEP_TOKEN',token.tolist(),flush=True)
