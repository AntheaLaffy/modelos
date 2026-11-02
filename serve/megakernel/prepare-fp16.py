import hashlib,json,shutil,struct
from pathlib import Path
import numpy as np
source=Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
target=Path('/workspaces/megakernel/qwen3-fp16.bin')
if not target.exists():shutil.copyfile(source,target)
with source.open('rb') as f:header=f.read(4096)
embedding,norm,cosine,sine=struct.unpack_from('<4Q',header,56)
regions=[(embedding,151936*1024),(norm,1024)]
counts=(1024,1024,128,128,2048*1024,1024*1024,1024*1024,1024*2048,3072*1024,3072*1024,1024*3072)
for layer in range(28):
 offsets=struct.unpack_from('<11Q',header,88+88*layer)
 regions.extend(zip(offsets,counts))
a=np.memmap(source,dtype='<u2',mode='r');b=np.memmap(target,dtype='<u2',mode='r+')
changed=0;max_error=0.
for offset,n in regions:
 assert offset%2==0
 for pos in range(0,n,1024*1024):
  lo=offset//2+pos;hi=lo+min(1024*1024,n-pos)
  values=(a[lo:hi].astype(np.uint32)<<16).view(np.float32)
  converted=values.astype(np.float16)
  assert np.isfinite(converted).all()
  changed+=int((converted.astype(np.float32)!=values).sum())
  max_error=max(max_error,float(np.abs(converted.astype(np.float32)-values).max()))
  b[lo:hi]=converted.view(np.uint16)
for offset in (cosine,sine):
 values=np.memmap(source,dtype='<f4',mode='r',offset=offset,shape=(256,64))
 values=np.concatenate((values,values),axis=1).reshape(-1)
 b[offset//2:offset//2+256*128]=values.astype(np.float16).view(np.uint16)
b.flush();del b,a
with target.open('r+b') as f:f.seek(44);f.write(struct.pack('<I',0x46313631))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
result={'source':str(source),'source_sha256':sha(source),'target':str(target),'target_sha256':sha(target),'bytes':target.stat().st_size,'weight_storage':'BF16 checkpoint values converted with IEEE FP16 rounding, same as upstream DPS loader','rope_storage':'FP32 tables rounded and packed to FP16 at existing offsets','header_reserved':hex(0x46313631),'changed_weight_values':changed,'max_weight_conversion_error':max_error}
Path('/workspaces/megakernel/results/dps-fp16-image.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
