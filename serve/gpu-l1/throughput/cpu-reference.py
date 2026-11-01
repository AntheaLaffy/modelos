#!/usr/bin/env python3
"""Untimed CPU FP32 golden IDs for the host-protocol shape matrix."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import json,random,time,torch,transformers
from pathlib import Path
from transformers import AutoModelForCausalLM
R=Path('/workspaces/repository');out=R/'docs/gpu-serve/l1-throughput-reference.json';torch.set_num_threads(4);torch.set_num_interop_threads(1)
model=AutoModelForCausalLM.from_pretrained('/workspaces/models/qwen3-0.6b/hf',torch_dtype=torch.float32,attn_implementation='eager',local_files_only=True).eval()
result={'model':'Qwen/Qwen3-0.6B','dtype':'FP32','attention':'eager','threads':4,'torch':torch.__version__,'transformers':transformers.__version__,'stop':'fixed budget, no EOS early stop','cases':[]}
for length,budget in [(128,128),(64,1),(1024,16)]:
 rng=random.Random(4700000+length);common=[rng.randrange(1000,12000) for _ in range(length)]
 for c in range(16):
  ids=[rng.randrange(1000,12000) for _ in range(length)];inputs=torch.tensor([ids]);past=None;outputs=[];begin=time.monotonic()
  with torch.inference_mode():
   for i in range(budget):
    value=model(input_ids=inputs,past_key_values=past,use_cache=True,logits_to_keep=1);token=int(value.logits[0,-1].argmax());outputs.append(token);past=value.past_key_values;inputs=torch.tensor([[token]])
  result['cases'].append({'shape':[length,budget],'case':c,'seed':4700000+length,'input_ids':ids,'output_ids':outputs,'cpu_seconds':time.monotonic()-begin})
  out.write_text(json.dumps(result,indent=2)+'\n');print('THROUGHPUT_CPU_REFERENCE',length,budget,c,outputs[:4],flush=True)
print('THROUGHPUT_CPU_REFERENCE_PASS',len(result['cases']),flush=True)
