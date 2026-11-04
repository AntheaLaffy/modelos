#!/usr/bin/env python3
"""CPU milestone: bounded bank capture and rejection of an omitted source write."""
import argparse
import ctypes as c
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--library', type=Path, default=Path('/workspaces/build/core-strata/segmented-recorder/recorder.so'))
p.add_argument('--child', action='store_true')
a = p.parse_args()
if not a.child:
    root = Path('/workspaces/build/core-strata/segment-probes')/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    root.mkdir(parents=True)
    env = dict(os.environ, MODELOS_IMAGE_CAPTURE=str(root), PYTHONDONTWRITEBYTECODE='1')
    with (root/'qualification.log').open('w') as log:
        run = subprocess.run([sys.executable, __file__, '--child', '--library', str(a.library)],
                             env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60)
    print((root/'qualification.log').read_text(), end='')
    print('STRATA_SEGMENT_QUALIFICATION', root)
    raise SystemExit(run.returncode)

library = c.CDLL(str(a.library))
library.modelos_strata_test_bank.argtypes = [c.c_void_p, c.c_size_t]
library.modelos_strata_test_bank.restype = c.c_uint64
library.modelos_strata_host_written.argtypes = [c.c_void_p, c.c_size_t]
for name in ('modelos_strata_test_checkpoint', 'modelos_strata_test_fence'):
    getattr(library, name).argtypes = [c.c_uint64]
library.modelos_strata_segment_stats.argtypes = [c.POINTER(c.c_uint64)]
size = 64 << 20
bank = mmap.mmap(-1, size)
address = c.addressof(c.c_char.from_buffer(bank))
identity = library.modelos_strata_test_bank(address, size)
assert identity
library.modelos_strata_test_checkpoint(identity)
bank[8192:8196] = b'MoOS'
library.modelos_strata_host_written(address+8192, 4)
library.modelos_strata_test_fence(identity)
library.modelos_strata_test_fence(identity)
stats = (c.c_uint64*4)()
library.modelos_strata_segment_stats(stats)
assert list(stats) == [size, 0, 1, size//4096], list(stats)
staging_size = 3 << 20
staging = mmap.mmap(-1, staging_size)
staging_address = c.addressof(c.c_char.from_buffer(staging))
staging_id = library.modelos_strata_test_bank(staging_address, staging_size)
library.modelos_strata_test_checkpoint(staging_id)
staging[4096:4100] = b'copy'
library.modelos_strata_host_written(staging_address+4096, 4)
library.modelos_strata_test_fence(staging_id)
library.modelos_strata_test_fence(staging_id)
library.modelos_strata_segment_stats(stats)
assert list(stats) == [size+staging_size, 0, 2, (size+staging_size)//4096], list(stats)
child = os.fork()
if child == 0:
    bank[16384:16388] = b'lost'
    library.modelos_strata_test_checkpoint(identity)
    os._exit(99)
_, status = os.waitpid(child, 0)
assert os.waitstatus_to_exitcode(status) == 206, status
print(json.dumps(dict(passed=True, bank_bytes=size, staging_bytes=staging_size, shadow_bytes=stats[1],
    fence_pages_read=stats[2], initial_checkpoint_pages=stats[3],
    missing_annotation_exit=206, boundary='CPU-only recorder; no engine/TCP/batch/precision/token gate')), flush=True)
