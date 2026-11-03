#!/usr/bin/env python3
"""Prepare published split GGUFs on root NVMe; no GPU or inference changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

os.environ['HF_HOME'] = '/tmp/modelos-perf/hf-cache'
os.environ['HF_XET_CACHE'] = '/tmp/modelos-perf/hf-cache/xet'
from huggingface_hub import HfApi, snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument('variant', choices=['iq2', 'q2', 'bf16'])
args = parser.parse_args()
base = Path('/tmp/modelos-perf')
repo = Path(__file__).resolve().parents[2]
if args.variant in ('iq2', 'q2'):
    model = 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF'
    revision = 'ed59f92082b1e93c0e96d60a8b11aab089b52f09'
    pattern = 'IQ2_XS/*' if args.variant == 'iq2' else 'Q2_0/*'
    size = '68G'
else:
    model = 'bartowski/Qwen3.8-Flash-Next-GGUF'
    revision = 'db3a185731e162be9ffa4d52d20d7509939e60e8'
    pattern = 'Qwen3.8-Flash-Next-bf16/*'
    size = '340G'
source = base / 'resident-download' / args.variant
image = base / 'disks' / ('resident-' + args.variant + '.raw')
out = repo / 'docs/perf/results/resident-inputs'
out.mkdir(exist_ok=True)
info = HfApi().model_info(model, revision=revision, files_metadata=True)
if args.variant == 'q2':
    shared = next((base / 'resident-download/iq2/IQ2_XS').glob('*00002*.gguf'))
    target = source / 'Q2_0' / shared.name.replace('IQ2_XS', 'Q2_0')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.hardlink_to(shared)  # Same immutable LFS SHA; avoid another 28.8-GB transfer.
snapshot_download(model, revision=revision, allow_patterns=[pattern, 'README.md'],
                  local_dir=source, max_workers=3)
files = []
for item in info.siblings:
    if not item.rfilename.endswith('.gguf') or not (source / item.rfilename).is_file():
        continue
    path = source / item.rfilename
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(data)
    assert digest.hexdigest() == item.lfs.sha256, item.rfilename
    files.append(dict(file=item.rfilename, bytes=path.stat().st_size,
                      sha256=digest.hexdigest()))
assert files
start = time.monotonic()
if not image.exists():
    image.parent.mkdir(exist_ok=True)
    assert shutil.disk_usage(base).free > sum(x['bytes'] for x in files) + 20 * 2**30
    staging = image.with_suffix('.preparing.raw')
    assert not staging.exists(), 'Inspect previous incomplete image before retrying'
    subprocess.run(['truncate', '-s', size, str(staging)], check=True)
    subprocess.run(['mkfs.ext4', '-q', '-F', '-m', '0', '-T', 'largefile4',
                    '-d', str(source), str(staging)], check=True)
    staging.replace(image)
receipt = dict(model=model, revision=revision, files=files, image=str(image),
               image_logical_bytes=image.stat().st_size,
               image_allocated_bytes=image.stat().st_blocks * 512,
               disk_prepare_seconds=time.monotonic() - start,
               boundary='private ext4 image; QEMU cache=none; guest page cache within guest RAM')
(out / (args.variant + '.json')).write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
