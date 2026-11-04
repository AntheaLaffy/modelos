#!/usr/bin/env python3
"""CPU milestone: bounded bank capture and rejection of an omitted source write."""
import argparse
import ctypes as c
import json
import mmap
import os
from pathlib import Path
import subprocess
import struct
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
library.modelos_strata_reference_stats.argtypes = [c.POINTER(c.c_uint64)]
library.modelos_strata_host_copied.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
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
reference_stats = (c.c_uint64*3)()
library.modelos_strata_reference_stats(reference_stats)
previous_payload = reference_stats[2]
# Real model bytes, not a second file copy. The only local-image exception
# remains the coordinator's read-only disk tier; scratch/capture stay on PVC.
file_size = 8 << 20
file_bank = mmap.mmap(-1, file_size)
file_address = c.addressof(c.c_char.from_buffer(file_bank))
file_id = library.modelos_strata_test_bank(file_address, file_size)
libc = c.CDLL(None, use_errno=True)
libc.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_longlong]
libc.mmap.restype = c.c_void_p
libc.munmap.argtypes = [c.c_void_p, c.c_size_t]
fd = os.open('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw', os.O_RDONLY)
source = libc.mmap(None, file_size, mmap.PROT_READ, mmap.MAP_PRIVATE, fd, 622592*512)
assert source != c.c_void_p(-1).value, c.get_errno()
try:
    c.memmove(file_address, source, file_size)
    library.modelos_strata_host_copied(file_address, source, file_size)
    library.modelos_strata_test_checkpoint(file_id)
finally:
    assert libc.munmap(source, file_size) == 0
    os.close(fd)
library.modelos_strata_reference_stats(reference_stats)
assert list(reference_stats) == [file_size//4096, file_size, previous_payload], list(reference_stats)
# Consume the actual records and reconstruct every page from the existing
# immutable disk file, proving offsets/identity rather than just counter totals.
frame = struct.Struct('<IIQQQQqII')
paths, restored = {}, 0
trace = Path(os.environ['MODELOS_IMAGE_CAPTURE'])/f'events-{os.getpid()}.bin'
with trace.open('rb') as stream:
    while raw := stream.read(frame.size):
        assert len(raw) == frame.size
        magic, kind, seq, record_address, record_identity, offset, result, error, size_bytes = frame.unpack(raw)
        payload = stream.read(size_bytes)
        assert len(payload) == size_bytes
        if kind == 46:
            paths[record_address] = payload.decode()
        if kind == 47 and record_identity == file_id:
            file_offset, page_hash = struct.unpack('<QQ', payload)
            assert record_address == file_address+offset and error == 0
            assert paths[result] == '/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'
            assert file_offset == 622592*512+offset
            with open(paths[result], 'rb', buffering=0) as source_file:
                source_file.seek(file_offset)
                page = source_file.read(4096)
            assert page == file_bank[offset:offset+4096]
            restored += len(page)
assert restored == file_size
child = os.fork()
if child == 0:
    bank[16384:16388] = b'lost'
    library.modelos_strata_test_checkpoint(identity)
    os._exit(99)
_, status = os.waitpid(child, 0)
assert os.waitstatus_to_exitcode(status) == 206, status
print(json.dumps(dict(passed=True, bank_bytes=size, staging_bytes=staging_size, shadow_bytes=stats[1],
    fence_pages_read=stats[2], initial_checkpoint_pages=stats[3],
    immutable_file_reference_bytes=reference_stats[1], file_copy_payload_bytes=reference_stats[2]-previous_payload,
    reconstructed_file_bytes=restored,
    missing_annotation_exit=206, boundary='CPU-only recorder; no engine/TCP/batch/precision/token gate')), flush=True)
