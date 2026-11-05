#!/usr/bin/env python3
"""Existing stock-Linux CUDA health helper retained for frozen baselines."""
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
import shutil
import os
import signal
import time
ROOT=Path('/workspaces/multi')
REPO=Path(__file__).resolve().parents[2]
RUN=ROOT/'disk-health'

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def health():
    global RUN
    previous = RUN; RUN = ROOT / 'disk-health'
    linux = module('multi_linux', REPO / 'serve/multi/linux-pair.py')
    exec(inspect.getsource(linux.guest), globals())
    try:
        guest()
    finally:
        RUN = previous


def health_control():
    import torch
    RUN.mkdir(exist_ok=True)
    a=torch.full((32,32),2.,device='cuda'); b=torch.full((32,32),3.,device='cuda')
    c=a@b;torch.cuda.synchronize()
    assert torch.equal(c.cpu(),torch.full((32,32),192.))
    (RUN/'result.json').write_text(json.dumps(dict(passed=True)))
    print('MULTI_STOCK_HEALTH_PASS existing_ATen_cuBLAS=1',flush=True)


if __name__=='__main__':
    health_control() if '--guest' in sys.argv else health()
