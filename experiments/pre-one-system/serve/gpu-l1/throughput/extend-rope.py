#!/usr/bin/env python3
"""Append RoPE through QEMU loader; native upload patches its GPU header."""
import os
os.environ['OMP_NUM_THREADS']='4'
import torch,struct,json,hashlib
from pathlib import Path
torch.set_num_threads(4);B=Path('/workspaces/build/gpu-serve/throughput/long');B.mkdir(parents=True,exist_ok=True);M=Path('/workspaces/models/qwen3-0.6b');original=M/'qwen3-bf16.bin'
with original.open('rb') as f:header=bytearray(f.read(4096))
n=2048;config=json.loads((M/'hf/config.json').read_text());frequency=1.0/(config['rope_theta']**(torch.arange(0,128,2,dtype=torch.float32)/128));angles=torch.arange(n,dtype=torch.float32)[:,None]*frequency[None,:];rope=angles.cos().numpy().tobytes()+angles.sin().numpy().tobytes();assert len(rope)==1048576
# The old 256 positions remain bit-identical.
with original.open('rb') as f:
 for off,data in [(struct.unpack_from('<Q',header,72)[0],angles.cos()[:256].numpy().tobytes()),(struct.unpack_from('<Q',header,80)[0],angles.sin()[:256].numpy().tobytes())]:f.seek(off);assert f.read(len(data))==data
struct.pack_into('<I',header,40,n);struct.pack_into('<Q',header,48,original.stat().st_size+len(rope));struct.pack_into('<Q',header,72,original.stat().st_size);struct.pack_into('<Q',header,80,original.stat().st_size+len(rope)//2)
(B/'header.bin').write_bytes(header);(B/'rope.bin').write_bytes(rope)
j={'format':'original BF16 flat model plus adjacent RoPE; header patched after GPU upload','original':str(original),'original_bytes':original.stat().st_size,'original_sha256':'15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb','max_seq':n,'total_bytes':original.stat().st_size+len(rope),'gpu_header':{'file':str(B/'header.bin'),'bytes':len(header),'sha256':hashlib.sha256(header).hexdigest()},'overlays':[{'file':str(B/'rope.bin'),'offset':original.stat().st_size,'bytes':len(rope),'sha256':hashlib.sha256(rope).hexdigest()}],'old_rope_256_bit_identical':True};(B/'model.json').write_text(json.dumps(j,indent=2)+'\n');print(j,flush=True)
