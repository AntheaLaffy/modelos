#!/usr/bin/env python3
"""Download the pinned public small-model candidate; no GPU or weight changes."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download

repo='NVFP4/Qwen3-0.6B-FP4';revision='c035dfb93aaac621bc73a473d10d773526a031e8'
destination=Path('/tmp/modelos-perf/models/qwen3-0.6b-nvfp4')
info=HfApi().model_info(repo,revision=revision,files_metadata=True)
assert info.sha==revision
snapshot_download(repo,revision=revision,local_dir=destination,max_workers=3)
files=[]
for item in info.siblings:
    if not item.lfs:continue
    path=destination/item.rfilename;h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(8*1024*1024),b''):h.update(data)
    assert h.hexdigest()==item.lfs.sha256,item.rfilename
    files.append({'file':item.rfilename,'bytes':path.stat().st_size,'sha256':h.hexdigest(),'lfs_verified':True})
out=Path(__file__).resolve().parents[2]/'docs/perf/results/nvfp4-inputs.json'
out.write_text(json.dumps({'repo':repo,'revision':revision,'files':files,'config':json.loads((destination/'config.json').read_text()),
    'hf_quant_config':json.loads((destination/'hf_quant_config.json').read_text()),
    'metadata_sha256':{x.rfilename:hashlib.sha256((destination/x.rfilename).read_bytes()).hexdigest() for x in info.siblings if not x.lfs},
    'metadata_override':'vLLM CLI --hf-overrides adds quant_method=modelopt; downloaded config and weights remain unchanged'},indent=2)+'\n')
print(json.dumps({'repo':repo,'revision':revision,'verified_files':len(files)}))
