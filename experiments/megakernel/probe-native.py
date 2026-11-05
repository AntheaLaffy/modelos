#!/usr/bin/env python3
"""Existing L1 fresh-boot probe, with this lane's converted image and archives."""
import hashlib
import os
import subprocess
import json
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
source = subprocess.check_output(['git','-C',str(repo),'show','43f1df1:serve/gpu-l1/probe-modelos.py'],text=True)
source = source.replace("REPORT=Path('/workspaces/repository/docs/gpu-serve')",
                        "REPORT=Path('/workspaces/repository/docs/megakernel')")
source = source.replace("boot=LOG/'modelos-l1-probe.log'", "boot=Path('/workspaces/megakernel/native/probe.log')")
source = source.replace("archive=Path('/workspaces/traces/l1')", "archive=Path('/workspaces/megakernel/traces')")
source = source.replace('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin', '/workspaces/megakernel/qwen3-fp16.bin')
image = json.loads(Path('/workspaces/megakernel/results/dps-fp16-image.json').read_text())
source = source.replace('15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb', image['target_sha256'])
launch=Path(os.environ.get('MEGAKERNEL_L1_BUILD','/workspaces/megakernel/dps-l1-native'))
source = source.replace('/workspaces/repository/serve/gpu-l1/resource-trace.json',str(launch/'resource-trace.json'))
source = source.replace('L1_PARALLEL_PASS modes=2 cases=5 tokens_per_mode=320 cpl=0 mm=none',
                        'L1_DPS_PASS cases=6 repeats=4 tokens=1792 requests=24 cpl=0 mm=none no_libcuda=1')
source = source.replace('multi-CTA multi-warp Qwen decode graph versus cooperative persistent queue',
                        'recorded DPS whole-request megakernel; upstream atomic/copy compatibility path, typed constant banks 0 and 2')
print('L1_PROBE_SOURCE_SHA256', hashlib.sha256(source.encode()).hexdigest(), flush=True)
exec(compile(source, str(repo / 'serve/gpu-l1/probe-modelos.py'), 'exec'))
