#!/usr/bin/env python3
"""Stock-guest HF CUDA graph control, fixed-budget IDs and explicit dtype."""
import os,time,json,statistics
from pathlib import Path
os.environ['OMP_NUM_THREADS']='4';os.environ['TOKENIZERS_PARALLELISM']='false'
import torch,transformers
from transformers import AutoModelForCausalLM,StaticCache
R=Path('/workspaces/repository');torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
references=json.loads((R/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((R/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases']
results=[]
for dtype in (torch.float32,torch.bfloat16):
 model=AutoModelForCausalLM.from_pretrained('/workspaces/models/qwen3-0.6b/hf',torch_dtype=dtype,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 runs=[]
 with torch.inference_mode():
  for c,case in enumerate(references):
   ids=case['input_ids'];budget=len(case['output_ids']);cache=StaticCache(config=model.config,max_cache_len=256)
   torch.cuda.synchronize();begin=time.perf_counter_ns()
   first=model(input_ids=torch.tensor([ids],device='cuda'),past_key_values=cache,use_cache=True,logits_to_keep=1)
   token=first.logits[:,-1].argmax(-1,keepdim=True);torch.cuda.synchronize();prefill=time.perf_counter_ns()-begin
   generated=[int(token.item())];input_ids=token.clone();position=torch.tensor([len(ids)],device='cuda');positions=position[None,:]
   mask=torch.full((1,1,1,256),torch.finfo(dtype).min,dtype=dtype,device='cuda');mask[:,:,:,:len(ids)+1]=0
   def forward():return model(input_ids=input_ids,past_key_values=cache,use_cache=True,cache_position=position,position_ids=positions,attention_mask=mask,logits_to_keep=1).logits[:,-1].argmax(-1,keepdim=True)
   # Warm the graph on the same next position. The cache entry is overwritten,
   # never treated as an extra generated position.
   for _ in range(3):
    for layer in cache.layers:layer.cumulative_length.fill_(len(ids))
    forward()
   for layer in cache.layers:layer.cumulative_length.fill_(len(ids))
   torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):output=forward()
   for layer in cache.layers:layer.cumulative_length.fill_(len(ids))
   times=[];events=[]
   for i in range(1,budget):
    input_ids.copy_(token);position.fill_(len(ids)+i-1);mask[:,:,:,len(ids)+i-1]=0
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    start=time.perf_counter_ns();a.record();g.replay();b.record();torch.cuda.synchronize();times.append(time.perf_counter_ns()-start);events.append(a.elapsed_time(b))
    token=output;generated.append(int(output.item()))
   runs.append({'case':c,'input':len(ids),'output':budget,'prefill_ns':prefill,'decode_cpu_ns':times,'decode_gpu_ms':events,'output_ids':generated,'reference_ids':case['output_ids'],'equal':generated==case['output_ids']})
   print('THROUGHPUT_TORCH_CASE',str(dtype),c,runs[-1]['equal'],statistics.mean(events),flush=True)
   Path('/workspaces/logs/gpu-serve/throughput-torch-control-partial.json').write_text(json.dumps({'results':results+[{'dtype':str(dtype),'runs':runs}]},indent=2)+'\n')
 results.append({'dtype':str(dtype),'runs':runs});del model;torch.cuda.empty_cache()
out={'torch':torch.__version__,'transformers':transformers.__version__,'device':torch.cuda.get_device_name(),'clocks':'unlocked','tf32':False,'attention':'SDPA','static_cache':256,'timing':'model graph replay and CUDA event; input/position/mask updates before window; host includes synchronize; not full TCP','results':results}
p=Path('/workspaces/logs/gpu-serve/throughput-torch-control.json');p.write_text(json.dumps(out,indent=2)+'\n');print('THROUGHPUT_TORCH_DONE',p,flush=True)
