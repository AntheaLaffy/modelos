#!/usr/bin/env python3
"""Shape-matched B1 128/128 FP32 CPU reference, no GPU dependency."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import torch,transformers,json,random,time,hashlib
from pathlib import Path
from transformers import AutoModelForCausalLM
root=Path('/workspaces/repository');model_path=Path('/workspaces/models/qwen3-0.6b/hf');torch.set_num_threads(4);torch.set_num_interop_threads(1)
rng=random.Random(20261101);common=[rng.randrange(1000,12000) for _ in range(128)];ids=[rng.randrange(1000,12000) for _ in range(128)]
model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,attn_implementation='eager',local_files_only=True).eval()
start=time.monotonic();past=None;inputs=torch.tensor([ids]);outputs=[]
with torch.inference_mode():
 for i in range(128):
  out=model(input_ids=inputs,past_key_values=past,use_cache=True,logits_to_keep=1);token=int(out.logits[0,-1].argmax());outputs.append(token);past=out.past_key_values;inputs=torch.tensor([[token]])
  if i%16==0:print('CPU_REFERENCE_128',i,token,flush=True)
j={'model':'Qwen/Qwen3-0.6B','dtype':'FP32','attention':'eager','threads':4,'torch':torch.__version__,'transformers':transformers.__version__,'prompt_seed':20261101,'prompt_generator':'serve/perf/bench.py prompts(1,128), independently copied; baseline cells use their own documented seeds','stop':'fixed 128 tokens, no EOS stop','reference_seconds':time.monotonic()-start,'cases':[{'input_ids':ids,'output_ids':outputs}]}
p=root/'docs/gpu-serve/l1-parallel-128-reference.json';p.write_text(json.dumps(j,indent=2)+'\n');print('CPU_REFERENCE_128_PASS',j['reference_seconds'])
