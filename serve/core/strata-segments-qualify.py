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
p.add_argument('--control-only',action='store_true')
p.add_argument('--missing-annotation-child', action='store_true')
p.add_argument('--missing-role-neighbor-child', action='store_true')
p.add_argument('--disk',type=Path,default=Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw'))
a = p.parse_args()
if not a.child:
    root = Path('/workspaces/build/core-strata/segment-probes')/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    root.mkdir(parents=True)
    env = dict(os.environ, MODELOS_IMAGE_CAPTURE=str(root), PYTHONDONTWRITEBYTECODE='1')
    with (root/'qualification.log').open('w') as log:
        run = subprocess.run([sys.executable, __file__, '--child', '--library', str(a.library),'--disk',str(a.disk)]+(['--control-only'] if a.control_only else []),
                             env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60)
    print((root/'qualification.log').read_text(), end='')
    print('STRATA_SEGMENT_QUALIFICATION', root)
    raise SystemExit(run.returncode)

library = c.CDLL(str(a.library))
if a.control_only:
    library.modelos_strata_test_control_result.argtypes=[c.c_uint]
    library.modelos_strata_test_control_result.restype=c.c_uint64
    rejected=library.modelos_strata_test_control_result(0x56)
    successful=library.modelos_strata_test_control_result(0)
    library.modelos_strata_test_control_inline.argtypes=[c.c_uint]
    library.modelos_strata_test_control_inline.restype=c.c_uint64
    inline=library.modelos_strata_test_control_inline(0)
    active_pointer=library.modelos_strata_test_control_inline(1)
    assert rejected==0 and successful==4 and inline==0 and active_pointer==2,(rejected,successful,inline,active_pointer)
    print(json.dumps(dict(passed=True,failed_call_omissions=rejected,successful_unknown_omissions=successful,inline_padding_omissions=inline,inline_active_pointer_omissions=active_pointer,
        boundary='CPU-only actual recorder control parser; no ioctl/GPU/engine/TCP/token gate')),flush=True)
    raise SystemExit(0)
library.modelos_strata_test_bank.argtypes = [c.c_void_p, c.c_size_t]
library.modelos_strata_test_bank.restype = c.c_uint64
library.modelos_strata_host_written.argtypes = [c.c_void_p, c.c_size_t]
library.modelos_strata_host_role.argtypes=[c.c_void_p,c.c_size_t,c.c_uint,c.c_char_p]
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
if a.missing_role_neighbor_child:
    library.modelos_strata_host_role(address+4096,32,2,b'fixture:gpu-exact')
    library.modelos_strata_test_fence(identity)
    bank[4096:4100]=b'GPU!'
    library.modelos_strata_test_checkpoint(identity)  # declared GPU output accepted
    bank[4160:4164]=b'CPU!'
    library.modelos_strata_test_checkpoint(identity)  # neighboring CPU byte must fail
    os._exit(99)
if a.missing_annotation_child:
    bank[16384:16388] = b'lost'
    library.modelos_strata_test_checkpoint(identity)
    os._exit(99)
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
library.modelos_strata_host_role(address+32768,4,1,b'fixture:cpu-input')
library.modelos_strata_test_fence(identity)
bank[32768:32772]=b'args'
library.modelos_strata_publish_cpu()
library.modelos_strata_test_fence(identity)
library.modelos_strata_test_checkpoint(identity)
library.modelos_strata_test_private.argtypes=[c.c_void_p,c.c_size_t]
library.modelos_strata_test_private.restype=c.c_uint64
private=mmap.mmap(-1,8<<20);private_address=c.addressof(c.c_char.from_buffer(private))
private_id=library.modelos_strata_test_private(private_address,8<<20)
library.modelos_strata_test_checkpoint(private_id)
private[12288:12292]=b'priv'
library.modelos_strata_test_checkpoint(private_id)  # driver data has no source journal
library.modelos_strata_private_stats.argtypes=[c.POINTER(c.c_uint64)]
library.modelos_strata_test_fence(private_id)  # initialize and protect driver pages
private_stats=(c.c_uint64*2)();library.modelos_strata_private_stats(private_stats)
initial_private_pages=private_stats[1]
assert initial_private_pages==2048,list(private_stats)
library.modelos_strata_test_fence(private_id)
private[16384:16388]=b'cpu1'
library.modelos_strata_test_fence(private_id)
private[16384:16388]=b'cpu2'
library.modelos_strata_test_fence(private_id)
library.modelos_strata_test_fence(private_id)
library.modelos_strata_private_stats(private_stats)
assert list(private_stats)==[2,initial_private_pages+2],list(private_stats)
library.modelos_strata_test_checkpoint(private_id)  # full GPU-state checkpoint remains

# Exercise the whole-VMA single-store path separately from anonymous page watches.
pool=mmap.mmap(-1,2<<20);pool_address=c.addressof(c.c_char.from_buffer(pool))
pool_id=library.modelos_strata_test_private(pool_address,2<<20)
library.modelos_strata_test_pool.argtypes=[c.c_uint64]
library.modelos_strata_test_pool(pool_id)
library.modelos_strata_test_fence(pool_id)
library.modelos_strata_private_stats(private_stats);pool_before=list(private_stats)
c.c_uint32.from_address(pool_address+4096).value=0x12345678
library.modelos_strata_test_fence(pool_id)
library.modelos_strata_private_stats(private_stats)
assert private_stats[0]-pool_before[0]==1 and private_stats[1]-pool_before[1]==2,list(private_stats)
assert pool[4096:4100]==b'\x78\x56\x34\x12'
pool_faults=private_stats[0]-pool_before[0]
# USERD keeps its initial and full snapshots; GPU-updated fields do not
# become new CPU writes at every producer fence. Actual USERD stores use the
# production recorder's separate instruction trap (not emulated by this fixture).
userd=mmap.mmap(-1,2<<20);userd_address=c.addressof(c.c_char.from_buffer(userd))
userd_id=library.modelos_strata_test_private(userd_address,2<<20)
library.modelos_strata_test_userd.argtypes=[c.c_uint64,c.c_size_t]
library.modelos_strata_test_userd(userd_id,4096)
library.modelos_strata_test_fence(userd_id)
library.modelos_strata_private_stats(private_stats);userd_before=list(private_stats)
userd[4096:4100]=b'GET!'
library.modelos_strata_test_fence(userd_id)
library.modelos_strata_private_stats(private_stats)
assert list(private_stats)==userd_before,(list(private_stats),userd_before)
library.modelos_strata_test_checkpoint(userd_id)  # private GPU changes still observed
userd_fence_extra_pages=private_stats[1]-userd_before[1]
stdio=c.CDLL(None)
stdio.fopen.argtypes=[c.c_char_p,c.c_char_p];stdio.fopen.restype=c.c_void_p
stdio.fseek.argtypes=[c.c_void_p,c.c_longlong,c.c_int]
stdio.fclose.argtypes=[c.c_void_p]
library.fread.argtypes=[c.c_void_p,c.c_size_t,c.c_size_t,c.c_void_p];library.fread.restype=c.c_size_t
stream=stdio.fopen(os.fsencode(a.disk),b'rb');assert stream
assert stdio.fseek(stream,1080,0)==0
assert library.fread(staging_address+12288,1,4,stream)==4
stdio.fclose(stream)
assert staging[12288:12292]!=b'\0'*4
library.modelos_strata_test_checkpoint(staging_id)  # tiny owned reads still publish writes
reference_stats = (c.c_uint64*3)()
library.modelos_strata_reference_stats(reference_stats)
previous_payload = reference_stats[2]
# Real model-image bytes, not a second file copy. The only local-image exception
# remains the coordinator's read-only disk tier; scratch/capture stay on PVC.
file_size = 8 << 20
file_bank = mmap.mmap(-1, file_size)
file_address = c.addressof(c.c_char.from_buffer(file_bank))
file_id = library.modelos_strata_test_bank(file_address, file_size)
libc = c.CDLL(None, use_errno=True)
libc.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_longlong]
libc.mmap.restype = c.c_void_p
libc.munmap.argtypes = [c.c_void_p, c.c_size_t]
fd = os.open(a.disk, os.O_RDONLY)
source = libc.mmap(None, file_size, mmap.PROT_READ, mmap.MAP_PRIVATE, fd, 0)
assert source != c.c_void_p(-1).value, c.get_errno()
try:
    library.modelos_strata_test_transfer_begin.argtypes=[c.c_void_p,c.c_size_t]
    library.modelos_strata_test_transfer_begin.restype=c.c_void_p
    library.modelos_strata_test_transfer_page.argtypes=[c.c_uint64,c.c_uint64,c.c_uint64,c.c_void_p]
    library.modelos_strata_test_transfer_end.argtypes=[c.c_void_p]
    transfer=library.modelos_strata_test_transfer_begin(source+32,8192)
    assert transfer
    library.modelos_strata_test_transfer_page(0xdead,0x100000,0,source+32)
    library.modelos_strata_test_transfer_page(0xdead,0x101000,4096,source+4128)
    mismatch=c.create_string_buffer(c.string_at(source+32,4096));mismatch[0]=bytes([mismatch[0][0]^1])
    library.modelos_strata_test_transfer_page(0xdead,0x102000,8192,c.addressof(mismatch))
    library.modelos_strata_test_transfer_end(transfer)
    c.memmove(file_address, source, file_size)
    library.modelos_strata_host_copied(file_address, source, file_size)
    library.modelos_strata_test_checkpoint(file_id)
    library.modelos_strata_test_gpu_upload.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_int]
    library.modelos_strata_test_gpu_reference.argtypes=[c.c_uint64,c.c_void_p]
    gpu=0x400000000
    library.modelos_strata_test_gpu_upload(gpu,source,16384,1)
    assert all(library.modelos_strata_test_gpu_reference(gpu+i,source+i)==1 for i in range(0,16384,4096))
    # An unknown write invalidates just its touched page, preserving neighbors.
    library.modelos_strata_test_gpu_upload(gpu+4097,None,1,0)
    assert library.modelos_strata_test_gpu_reference(gpu+4096,source+4096)==0
    assert library.modelos_strata_test_gpu_reference(gpu,source)==1
    assert library.modelos_strata_test_gpu_reference(gpu+8192,source+8192)==1
    library.modelos_strata_test_gpu_upload(gpu+4096,source+12288,4096,1)
    assert library.modelos_strata_test_gpu_reference(gpu+4096,source+12288)==1
    wrong=c.create_string_buffer(c.string_at(source,4096));wrong[0]=bytes([wrong[0][0]^1])
    assert library.modelos_strata_test_gpu_reference(gpu,c.addressof(wrong))==0
    # Unaligned uploads preserve whole-page provenance and invalidate edges.
    library.modelos_strata_test_gpu_upload(gpu+64,source,8192,1)
    assert library.modelos_strata_test_gpu_reference(gpu,source)==0
    assert library.modelos_strata_test_gpu_reference(gpu+4096,source+4032)==1
    assert library.modelos_strata_test_gpu_reference(gpu+8192,source+8192)==0
    # Plain startup staging is not a registered CUDA bank. Revalidate its
    # file bytes, including a heap mutation that bypasses the write journal.
    plain=mmap.mmap(-1,128<<10);plain_address=c.addressof(c.c_char.from_buffer(plain))
    c.memmove(plain_address,source,128<<10)
    library.modelos_strata_host_copied(plain_address,source,128<<10)
    library.modelos_strata_test_gpu_upload(gpu+65536,plain_address,8192,1)
    assert library.modelos_strata_test_gpu_reference(gpu+65536,source)==1
    plain[0:1]=bytes([plain[0]^1])
    library.modelos_strata_test_gpu_upload(gpu+65536,plain_address,8192,1)
    assert library.modelos_strata_test_gpu_reference(gpu+65536,plain_address)==0
    assert library.modelos_strata_test_gpu_reference(gpu+65536+4096,source+4096)==1
    library.pread.argtypes=[c.c_int,c.c_void_p,c.c_size_t,c.c_longlong]
    library.pread.restype=c.c_longlong
    assert library.pread(fd,plain_address,8192,16384)==8192
    library.modelos_strata_test_gpu_upload(gpu+131072,plain_address,8192,1)
    assert library.modelos_strata_test_gpu_reference(gpu+131072,source+16384)==1
finally:
    assert libc.munmap(source, file_size) == 0
    os.close(fd)
library.modelos_strata_reference_stats(reference_stats)
assert list(reference_stats) == [file_size//4096, file_size, previous_payload], list(reference_stats)
# Consume the actual records and reconstruct every page from the existing
# immutable disk file, proving offsets/identity rather than just counter totals.
frame = struct.Struct('<IIQQQQqII')
paths, restored, gpu_refs, staging_refs, staging_raw = {}, 0, [], [], 0
library.modelos_strata_test_flush()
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
            assert paths[result] == str(a.disk)
            assert file_offset == offset
            with open(paths[result], 'rb', buffering=0) as source_file:
                source_file.seek(file_offset)
                page = source_file.read(4096)
            assert page == file_bank[offset:offset+4096]
            restored += len(page)
        if record_identity==0xdead:
            if kind==47:
                file_offset,page_hash=struct.unpack('<QQ',payload)
                staging_refs.append((offset,file_offset))
            elif kind==23:
                assert payload==mismatch.raw[:4096]
                staging_raw+=1
            else:raise AssertionError(kind)
        if kind == 48:
            file_offset,page_hash=struct.unpack('<QQ',payload)
            assert paths[result]==str(a.disk) and record_identity==4096 and offset==record_address-gpu and not error
            gpu_refs.append((record_address-gpu,file_offset))
assert staging_refs==[(0,32),(4096,4128)] and staging_raw==1,(staging_refs,staging_raw)
assert restored == file_size
assert gpu_refs==[(0,0),(4096,4096),(8192,8192),(12288,12288),(0,0),(8192,8192),(4096,12288),(4096,4032),(65536,0),(69632,4096),(131072,16384)],gpu_refs
child = subprocess.run([sys.executable, __file__, '--child', '--missing-annotation-child',
    '--library', str(a.library), '--disk', str(a.disk)], env=os.environ, timeout=30)
assert child.returncode == 206, child.returncode
neighbor = subprocess.run([sys.executable, __file__, '--child', '--missing-role-neighbor-child',
    '--library', str(a.library), '--disk', str(a.disk)], env=os.environ, timeout=30)
assert neighbor.returncode==206,neighbor.returncode
print(json.dumps(dict(passed=True, bank_bytes=size, staging_bytes=staging_size, shadow_bytes=stats[1],
    fence_pages_read=stats[2], initial_checkpoint_pages=stats[3],
    immutable_file_reference_bytes=reference_stats[1], file_copy_payload_bytes=reference_stats[2]-previous_payload,
    reconstructed_file_bytes=restored,
    gpu_reference_records=len(gpu_refs), staging_reference_records=len(staging_refs), staging_unknown_raw_pages=staging_raw, private_write_faults=2, private_changed_pages=2, whole_vma_store_faults=pool_faults, userd_repeated_fence_pages=userd_fence_extra_pages,
    missing_annotation_exit=206, unmarked_gpu_neighbor_exit=206, named_cpu_publication=True, boundary='CPU-only recorder; no engine/TCP/batch/precision/token gate')), flush=True)
