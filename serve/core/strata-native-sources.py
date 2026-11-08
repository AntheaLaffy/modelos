#!/usr/bin/env python3
"""Fetch the production CPU dependencies into the lane's PVC area, once."""
import fcntl
import io
from pathlib import Path
import tarfile
import urllib.request

state = Path('/workspaces/build/core-strata')
pin = '3cf03257f219afbe7334045ff7c6a06ac68c627d'
root = Path('/workspaces/modelos/baselines')
root.mkdir(exist_ok=True)
with (state/'cpu-build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    target = root/('llama.cpp-'+pin)
    if not (target/'ggml/src/ggml-cpu/quants.c').exists():
        request = urllib.request.Request('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/'+pin,
                                         headers={'User-Agent': 'ModelOS-core'})
        with urllib.request.urlopen(request, timeout=120) as response:
            archive = io.BytesIO(response.read())
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(root, filter='data')
    assert (target/'ggml/src/ggml-cpu/quants.c').exists()
    print('STRATA_CPU_SOURCE', target, flush=True)
    # Recompile an existing libm for the kernel ABI; never substitute a new
    # exp approximation for Strata's existing SiLU call.
    math = root/'musl-1.2.5'
    if not (math/'src/math/expf.c').exists():
        with urllib.request.urlopen('https://musl.libc.org/releases/musl-1.2.5.tar.gz', timeout=120) as response:
            archive = io.BytesIO(response.read())
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(root, filter='data')
    print('STRATA_LIBM_SOURCE', math, flush=True)
