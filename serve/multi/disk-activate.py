#!/usr/bin/env python3
"""First running-system disk activation: reuse Image replay and direct virtio I/O.

Initial diagnostic uses existing BAR restore, with no large CPU zero loop.
It is not the requested bulk-DMA or text-HTTP acceptance; those follow.
"""
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'disk-activate'
DISK = Path('/var/tmp/modelos-disk-tier/multi-activate-qwen.raw')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def atomic(path, text):
    temporary = path.with_name(path.name + '.multi-new')
    temporary.write_text(text); temporary.replace(path)


def install_storage(work):
    source = work / 'linux'
    target = source / 'init/modelos_multi_storage'
    target.mkdir(exist_ok=True)
    original = (REPO / 'serve/core/strata-storage.c').read_text()
    # Keep the existing production read adapter, omit its optional probe jobs.
    atomic(target / 'storage.c', original[:original.index('static unsigned long long probe_sector;')])
    atomic(target / 'strata-storage.h', (REPO / 'serve/core/strata-storage.h').read_text())
    atomic(target / 'Makefile', 'obj-y += storage.o\n')
    makefile = source / 'init/Makefile'
    text = makefile.read_text()
    text = text.replace('obj-y += modelos_multi_storage/\n', '')
    anchor = 'obj-$(CONFIG_MODELOS_L1) += modelos_l1/'
    assert text.count(anchor) == 1
    atomic(makefile, text.replace(anchor, 'obj-y += modelos_multi_storage/\n' + anchor))
    subprocess.run([str(source / 'scripts/config'), '--file', str(work / 'native/.config'), '-e', 'PCI', '-e', 'VIRTIO', '-e', 'VIRTIO_PCI', '-e', 'VIRTIO_PCI_LEGACY', '-e', 'VIRTIO_PCI_LIB', '-e', 'VIRTIO_RING'], check=True)


TAIL = r'''
#include <linux/vmalloc.h>
#include "../modelos_multi_storage/strata-storage.h"
static NV_STATUS multi_start_b(struct l1_context *c,void *source)
{
 NvU64 start=ktime_get_ns();
 for(unsigned i=0;i<ARRAY_SIZE(m0_state_submissions);i++)if(m0_state_submissions[i].setup){
  NV_STATUS status=m0_state_replay_submission(c,source,&m0_state_submissions[i]);if(status!=NV_OK)return status;
 }
 multi_program_setup_ns=ktime_get_ns()-start;
 start=ktime_get_ns();NV_STATUS status=multi_first_0(c,source);multi_first_ns=ktime_get_ns()-start;
 return status;
}
static NV_STATUS multi_restore(struct l1_context *a)
{
 /* SmolLM A is already active and has generated native tokens before t0. */
 NV_STATUS status=m1_state_image_restore(a);if(status!=NV_OK)return status;
 void *source_a=memremap(MULTI_A_PHYS,m1_STATE_IMAGE_BYTES,MEMREMAP_WB);
 if(!source_a)return NV_ERR_NO_MEMORY;
 status=multi_first_1(a,source_a);if(status!=NV_OK)return status;
 pr_info("MULTI_A_SERVING model=smollm rm_live=1 exact=1 no_reboot=1\n");
 struct mos_strata_disk *disk=NULL;
 int error=mos_strata_disk_open("vda",&disk);if(error){pr_err("MULTI_DISK_OPEN error=%d\n",error);return NV_ERR_NOT_READY;}
 NvU64 bytes=(m0_STATE_IMAGE_BYTES+511ULL)&~511ULL;
 multi_copied=multi_zeroed=multi_stores=0;
 NvU64 begin=ktime_get_ns();
 multi_disk_payload=vzalloc(bytes);if(!multi_disk_payload)return NV_ERR_NO_MEMORY;
 NvU64 allocated=ktime_get_ns(),read_begin=allocated;
 for(NvU64 offset=0;offset<bytes;offset+=16ULL<<20){
  error=mos_strata_disk_read(disk,offset>>9,(char *)multi_disk_payload+offset,min_t(NvU64,16ULL<<20,bytes-offset));
  if(error){pr_err("MULTI_DISK_READ error=%d offset=%llu\n",error,offset);return NV_ERR_GENERIC;}
 }
 NvU64 read_done=ktime_get_ns();
 struct l1_context b={.stack=a->stack,.client=a->client,.device=a->device,.sub=a->sub};
 status=l1_replay(&b,NULL);if(status!=NV_OK)return status;
 NvU64 address_done=ktime_get_ns();
 if(a->virt==b.virt)return NV_ERR_INVALID_STATE;
 status=m0_state_image_restore(&b);
 NvU64 end=ktime_get_ns();
 pr_info("MULTI_DISK_ACTIVATE total_ns=%llu host_alloc_ns=%llu disk_ns=%llu va_ns=%llu resources_ns=%llu upload_ns=%llu program_setup_ns=%llu first_ns=%llu disk_bytes=%llu copied_bytes=%llu zeroed_bytes=%llu io_store_bytes=%llu exact=%u status=%x rm_live=1 no_reboot=1 transfer=BAR stock_prefill_snapshot=1 tcp=0\n",end-begin,allocated-begin,read_done-read_begin,address_done-read_done,multi_resources_ns,multi_upload_ns,multi_program_setup_ns,multi_first_ns,bytes,multi_copied,multi_zeroed,multi_stores,status==NV_OK,status);
 if(status==NV_OK)status=multi_first_1(a,source_a);
 if(status==NV_OK)pr_info("MULTI_DISK_PASS model_a_still_serving=1 original_vas=1\n");
 mos_strata_disk_close(disk);vfree(multi_disk_payload);multi_disk_payload=NULL;memunmap(source_a);return status;
}
'''


def prepare_pair(job, work, compiler, a_phys):
    real_run = job.run
    def build(command, **kwargs):
        if 'build-pair-image.sh' not in str(command[1]):
            return real_run(command, **kwargs)
        header = compiler / 'serve/multi/pair-restore.h'
        text = header.read_text()
        split = text.index('static NV_STATUS multi_restore(')
        text = text[:split]
        boundary = text.index('struct m1_state_allocation')
        first, remaining = text[:boundary], text[boundary:]
        first = re.sub(r'void \*source=memremap\([^;]+;', 'void *source=multi_disk_payload;', first)
        first = first.replace('memunmap(source);', '')
        first = first.replace('static NV_STATUS m0_state_image_restore(struct l1_context *c)\n{', 'static NV_STATUS m0_state_image_restore(struct l1_context *c)\n{\n NvU64 multi_restore_begin=ktime_get_ns();')
        first = first.replace('NV_STATUS status=m0_state_copy_snapshot(source,false);', 'multi_resources_ns=ktime_get_ns()-multi_restore_begin;\n NvU64 multi_upload_begin=ktime_get_ns();\n NV_STATUS status=m0_state_copy_snapshot(source,false);\n multi_upload_ns=ktime_get_ns()-multi_upload_begin;')
        first = first.replace('m0_state_replay_streams(c,source)', 'multi_start_b(c,source)')
        # Large unused KV/workspace areas are not CPU-zeroed. Reset observed inputs/fences.
        first = first.replace('if(keep_queues && m0_state_queue_allocation(i))continue;', 'if((keep_queues && m0_state_queue_allocation(i)) || m0_state_memory[i].bytes>=(1ULL<<20))continue;')
        first = re.sub(r'\bpr_info\("IMAGE_(?:ZERO_DONE|ALLOC|FIXED_VA|CPU_MAP|RESOURCE)[^;]*;', '/* restore accounting replaces verbose per-object serial output */', first)
        preamble = 'static void *multi_disk_payload;\nstatic NvU64 multi_resources_ns,multi_upload_ns,multi_program_setup_ns,multi_first_ns;\nstatic NV_STATUS multi_start_b(struct l1_context *c,void *source);\n'
        text = preamble + first + remaining + TAIL.replace('MULTI_A_PHYS', str(a_phys) + 'ULL')
        header.write_text(text)
        install_storage(work)
        return real_run(command, **kwargs)
    job.run = build
    return job.paired_restore([ROOT / 'image-qwen', ROOT / 'image-smollm'], work, compiler)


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


def main():
    RUN.mkdir(exist_ok=True)
    job = module('multi_job', REPO / 'serve/multi/job.py')
    job.healthy();job.ensure_build_tools()
    # Reuse the already frozen private compiler; do not recapture or touch another lane.
    compiler=ROOT/'compiler';work=ROOT/'image-build-native'
    small=json.loads((ROOT/'image-qwen/state.json').read_text())['payload_bytes']
    a_phys=0x100000000+((small+0x1fffff)&~0x1fffff)
    states, _, _ = prepare_pair(job,work,compiler,a_phys)
    source=ROOT/'image-qwen/memory.bin'
    assert source.stat().st_size==states[0]['payload_bytes']
    created=False;process=None
    try:
        with source.open('rb') as inp,DISK.open('xb') as out:
            created=True;shutil.copyfileobj(inp,out,16<<20)
            out.truncate((source.stat().st_size+4095)&~4095);out.flush();os.fsync(out.fileno())
        with DISK.open('rb') as descriptor:
            os.posix_fadvise(descriptor.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        firmware=Path('/workspaces/serve/toolchain/usr/share/OVMF')
        shutil.copyfile(firmware/'OVMF_VARS_4M.fd',RUN/'vars.fd')
        reserved=(states[1]['payload_bytes']+4095)//4096*4096
        command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none','-kernel',str(work/'native/arch/x86/boot/bzImage'),'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime memmap={reserved//1024}K${hex(a_phys)}','-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={RUN}/vars.fd','-device',f'loader,file={ROOT}/image-smollm/memory.bin,addr={a_phys},force-raw=on','-drive',f'if=none,id=model,format=raw,cache=none,aio=threads,readonly=on,file={DISK}','-device','virtio-blk-pci,drive=model']
        for device in job.DEVICES:command+=['-device','vfio-pci,host='+device]
        (RUN/'command.json').write_text(json.dumps(command,indent=2))
        boot=RUN/'boot.log'
        with boot.open('wb') as log:
            process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+600
            while process.poll() is None and time.monotonic()<deadline:
                text=boot.read_text(errors='replace')
                if 'MULTI_DISK_PASS ' in text or 'Kernel panic' in text or 'MODELOS_READY' in text:break
                time.sleep(.2)
            if process.poll() is None:process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        job.healthy()
        text=boot.read_text(errors='replace')
        match=re.search(r'MULTI_DISK_ACTIVATE ([^\r\n]+)',text)
        row=dict(item.split('=',1)for item in match[1].split())if match else None
        passed='MULTI_DISK_PASS 'in text and row is not None and row['exact']=='1'
        result=dict(passed=passed,boundary='Already-active SmolLM A, live RM, no reboot; local direct virtio disk to Qwen B captured-prefix first native decode token. Initial BAR diagnostic, not DMA. Includes fresh B VA/resources, host staging allocation, disk, transfer and copied setup; excludes prefill, tokenization and HTTP. No Linux ratio yet.',row=row)
        (RUN/'result.json').write_text(json.dumps(result,indent=2))
        print('MULTI_DISK_RESULT',json.dumps(result),flush=True)
        if 'Xid (' in text or 'Graphics Exception:' in text:
            health()
        if not passed:raise RuntimeError('Running-system disk activation failed; inspect own boot.log')
    finally:
        if process is not None and process.poll() is None:
            process.terminate();process.wait(timeout=10)
        if created:DISK.unlink(missing_ok=True)


if __name__=='__main__':
    if '--guest' in sys.argv:
        RUN=ROOT/'disk-health';health_control()
    else:main()
