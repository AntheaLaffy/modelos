"""Independent CPU/FP32 goldens and the extended FP16 flat image (no GPU)."""
import hashlib,json,math,shutil,struct,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

repo=Path('/workspaces/repository');out=Path('/workspaces/megakernel/batch');out.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
checkpoint=Path('/workspaces/models/qwen3-0.6b/hf')
model=AutoModelForCausalLM.from_pretrained(checkpoint,torch_dtype=torch.float32,attn_implementation='eager').eval()
tok=AutoTokenizer.from_pretrained(checkpoint)
short=json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
cases=[dict(name='short'+str(i),input_ids=c['input_ids'],output_ids=c['output_ids'])for i,c in enumerate(short)]
long=json.loads((repo/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
cases.append(dict(name='128-128',input_ids=long['input_ids'],output_ids=long['output_ids']))
filler=tok.encode('A rain cloud forms when moist air rises, cools, and condenses into tiny water droplets. ',add_special_tokens=False)
for n,budget in ((64,1),(512,128),(1024,128)):
 ids=(filler*math.ceil(n/len(filler)))[:n-len(short[0]['input_ids'])]+short[0]['input_ids']
 assert len(ids)==n
 start=time.monotonic();generated=[];past=None;inputs=torch.tensor([ids])
 with torch.inference_mode():
  for _ in range(budget):
   pred=model(input_ids=inputs,past_key_values=past,use_cache=True)
   t=int(pred.logits[0,-1].argmax());generated.append(t);past=pred.past_key_values;inputs=torch.tensor([[t]])
 cases.append(dict(name=f'{n}-{budget}',input_ids=ids,output_ids=generated,reference_seconds=time.monotonic()-start))
 print('CPU_REFERENCE',cases[-1]['name'],generated[:8],flush=True)
manifest=dict(dtype='FP32',attention='eager',torch=torch.__version__,threads=4,checkpoint_sha256=hashlib.file_digest((checkpoint/'model.safetensors').open('rb'),'sha256').hexdigest(),cases=cases)
(out/'reference.json').write_text(json.dumps(manifest,indent=2)+'\n')
# Keep every accepted weight byte unchanged; append 2048-position FP16 RoPE.
source=Path('/workspaces/megakernel/qwen3-fp16.bin');target=out/'qwen3-fp16-2048.bin'
shutil.copyfile(source,target)
freq=1.0/(1e6**(torch.arange(0,128,2,dtype=torch.float32)/128))
angles=torch.arange(2048,dtype=torch.float32)[:,None]*freq[None,:]
with target.open('r+b')as f:
 f.seek(0,2);cos=f.tell();f.write(angles.cos().repeat(1,2).half().numpy().tobytes());sin=f.tell();f.write(angles.sin().repeat(1,2).half().numpy().tobytes());total=f.tell()
 f.seek(40);f.write(struct.pack('<I',2048));f.seek(48);f.write(struct.pack('<Q',total));f.seek(72);f.write(struct.pack('<QQ',cos,sin))
(out/'model.json').write_text(json.dumps(dict(source=str(source),target=str(target),bytes=total,sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),change='Only header max_seq/total/rope offsets and appended 2048-position FP16 RoPE; existing weight bytes unchanged'),indent=2)+'\n')
print('BATCH_CPU_READY',flush=True)
