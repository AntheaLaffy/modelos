#!/usr/bin/env python3
"""Existing stock-Linux CUDA health helper retained for frozen baselines."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import paths

import importlib.util
import types
import json


ROOT = paths["multi"]
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / "disk-health"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def health():
    linux = module("multi_linux", REPO / "serve/multi/linux-pair.py")
    # Reuse the original baseline guest body unchanged; only its script and
    # output directory point to this extracted health helper.
    scope = dict(linux.__dict__, ROOT=ROOT, RUN=RUN, __file__=__file__)
    types.FunctionType(linux.guest.__code__, scope)()


def health_control():
    import torch

    RUN.mkdir(exist_ok=True)
    a = torch.full((32, 32), 2.0, device="cuda")
    b = torch.full((32, 32), 3.0, device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    assert torch.equal(c.cpu(), torch.full((32, 32), 192.0))
    (RUN / "result.json").write_text(json.dumps(dict(passed=True)))
    print("MULTI_STOCK_HEALTH_PASS existing_ATen_cuBLAS=1", flush=True)


if __name__ == "__main__":
    health_control() if "--guest" in sys.argv else health()
