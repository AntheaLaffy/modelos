#!/usr/bin/env python3
"""Existing llama-quantize only: BF16 -> mixed low-bit resident candidate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ['HF_HOME'] = '/tmp/modelos-perf/hf-cache'
os.environ['HF_XET_CACHE'] = '/tmp/modelos-perf/hf-cache/xet'
from huggingface_hub import HfApi, hf_hub_download

base = Path('/tmp/modelos-perf')
repo = Path(__file__).resolve().parents[2]
out = repo / 'docs/perf/results/resident-inputs'
out.mkdir(parents=True, exist_ok=True)
master = base / 'resident-download/bf16/Qwen3.8-Flash-Next-bf16'
inputs = sorted(master.glob('*.gguf'))
assert len(inputs) == 9, 'Wait for the complete pinned BF16 download'
model = 'bartowski/Qwen3.8-Flash-Next-GGUF'
revision = 'db3a185731e162be9ffa4d52d20d7509939e60e8'
filename = 'Qwen3.8-Flash-Next-imatrix.gguf'
info = HfApi().model_info(model, revision=revision, files_metadata=True)
item = next(x for x in info.siblings if x.rfilename == filename)
matrix = Path(hf_hub_download(model, filename, revision=revision,
                             local_dir=base/'quant-inputs'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


assert sha(matrix) == item.lfs.sha256
destination = base/'resident-download/mixed/mixed'
destination.mkdir(parents=True, exist_ok=True)
assert not list(destination.glob('*.gguf')), 'Inspect existing quantization before rerunning'
binary = base/'llama/llama-b12032/llama-quantize'
env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
env['LD_LIBRARY_PATH'] = str(binary.parent)+':'+str(base/'llama/cudart-llama-b12032-bin-ubuntu-cuda-12.8-x64')
command = [str(binary), '--imatrix', str(matrix), '--keep-split', '--max-buffer-size', '1024',
           '--tensor-type', r'.*ffn_(gate|up)_exps\.weight=iq2_xxs',
           '--tensor-type', r'.*ffn_down_exps\.weight=q2_0',
           '--tensor-type', r'^per_layer_token_embd\.weight$=iq4_nl',
           str(inputs[0]), str(destination/'flash-mixed.gguf'), 'Q4_K_M', '8']
receipt = dict(source_model=model, source_revision=revision,
               source_bf16_files=[x.name for x in inputs],
               imatrix=dict(file=filename, sha256=item.lfs.sha256, bytes=item.size),
               quantizer_sha256=sha(binary), command=command,
               cuda_visible_devices='',
               scheme='BF16 source; IQ2_XXS routed gate/up, Q2_0 routed down, IQ4_NL PLE, native Q4_K_M remaining tensors; inspect actual output inventories')
(out/'mixed-quantization.json').write_text(json.dumps(receipt, indent=2)+'\n')
dry = command[:1]+['--dry-run']+command[1:]
with (base/'mixed-dry-run.log').open('w') as log:
    subprocess.run(dry, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
start = time.monotonic()
with (base/'mixed-quantize.log').open('w') as log:
    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
files = []
for index, path in enumerate(sorted(destination.glob('*.gguf')), 1):
    files.append(dict(file='mixed/'+path.name, bytes=path.stat().st_size, sha256=sha(path)))
    subprocess.run(['python3', str(repo/'serve/perf/gguf-inventory.py'), str(path),
                    '--out', str(out/f'mixed-shard{index}-tensors.json')], check=True)
assert len(files) == 9
total = sum(x['bytes'] for x in files)
receipt.update(quantization_seconds=time.monotonic()-start, files=files, total_file_bytes=total)
(out/'mixed-quantization.json').write_text(json.dumps(receipt, indent=2)+'\n')
assert total < 66_000_000_000, 'Actual output too large for this resident trial; review before a GPU run'
image = base/'disks/resident-mixed.raw'
staging = image.with_suffix('.preparing.raw')
assert not image.exists() and not staging.exists()
subprocess.run(['truncate', '-s', '68G', str(staging)], check=True)
subprocess.run(['mkfs.ext4', '-q', '-F', '-m', '0', '-T', 'largefile4',
                '-d', str(destination.parent), str(staging)], check=True)
staging.replace(image)
(out/'mixed.json').write_text(json.dumps(dict(model='local BF16-derived mixed candidate',
    revision=revision, files=files, image=str(image), image_logical_bytes=image.stat().st_size,
    image_allocated_bytes=image.stat().st_blocks*512, quantization=receipt,
    boundary='private ext4 image; QEMU cache=none; guest page cache inside 32768 MiB'), indent=2)+'\n')
print(json.dumps(dict(total_file_bytes=total, image=str(image))), flush=True)
