#!/usr/bin/env python3
"""Native Image retention/capacity diagnostic, reusing opaque production Images.

No host process or GPU context per parked Image; two fixed restore slots.
The activation gate is native captured-prefix decode, not matched text HTTP.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

ROOT=Path('/workspaces/multi')
REPO=Path(__file__).resolve().parents[2]
RUN=ROOT/'image-parked'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def save(path,result):
    temporary=path.with_suffix('.next');temporary.write_text(json.dumps(result,indent=2));temporary.replace(path)


def build():
    job=module('parked_image_job',REPO/'serve/multi/job.py')
    job.healthy();job.ensure_build_tools()
    compiler=ROOT/'compiler';work=ROOT/'image-build-native'
    # Only this lane's copied native tree/config is modified.
    subprocess.run([str(work/'linux/scripts/config'),'--file',str(work/'native/.config'),'--set-val','NR_CPUS','8'],check=True)
    real_run=job.run
    def install(command,**kwargs):
        if 'build-pair-image.sh'not in str(command[1]):return real_run(command,**kwargs)
        header=compiler/'serve/multi/pair-restore.h'
        text=header.read_text();text=text[:text.index('static NV_STATUS multi_restore(')]
        for prefix in ('m0_','m1_'):
            # Captured observed state is copied. Unwritten large KV/workspace
            # areas need no CPU zero before a captured-prefix activation.
            text=text.replace(f'if(keep_queues && {prefix}state_queue_allocation(i))continue;',f'if((keep_queues && {prefix}state_queue_allocation(i)) || {prefix}state_memory[i].bytes>=(1ULL<<20))continue;')
        text=re.sub(r'\bpr_info\("IMAGE_(?:ZERO_DONE|ALLOC|FIXED_VA|CPU_MAP|RESOURCE)[^;]*;','/* capacity accounting replaces per-object progress */',text)
        a=0x100000000
        size=json.loads((ROOT/'image-qwen/state.json').read_text())['payload_bytes']
        b=a+((size+0x1fffff)&~0x1fffff)
        tail=(REPO/'serve/multi/image-parked.h').read_text().replace('MULTI_QWEN_PHYS',str(a)+'ULL').replace('MULTI_SMOL_PHYS',str(b)+'ULL')
        header.write_text(text+tail)
        return real_run(command,**kwargs)
    job.run=install
    states,a,b=job.paired_restore([ROOT/'image-qwen',ROOT/'image-smollm'],work,compiler)
    return states,a,b,work


def parse(body):
    return {key:int(value,16 if key.endswith('status')or key=='status' else 10) if value.isdecimal()or key.endswith('status')or key=='status' else value
            for key,value in (part.split('=',1)for part in body.split())}


def main():
    RUN.mkdir(exist_ok=True)
    rows=[];result=dict(passed=False,diagnostic=True,rows=rows)
    boot=RUN/'guest/eval-boot.log'
    try:
        states,a,b,work=build()
        launcher=module('image_parked_launcher',REPO/'serve/eval/guest.py')
        stats=module('image_parked_stats',REPO/'serve/multi/parked.py')
        reserved=[(s['payload_bytes']+4095)//4096*4096 for s in states]
        append='console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime '
        append+=f'memmap={reserved[0]//1024}K${hex(a)} memmap={reserved[1]//1024}K${hex(b)}'
        payload=['qemu-system-x86_64','-kernel',str(work/'native/arch/x86/boot/bzImage'),'-append',append,
                 '-device',f'loader,file={ROOT}/image-qwen/memory.bin,addr={a},force-raw=on',
                 '-device',f'loader,file={ROOT}/image-smollm/memory.bin,addr={b},force-raw=on']
        with launcher.launch(payload,RUN/'guest',profile='small',lock_held=True)as vm:
            seen=set();deadline=time.monotonic()+900
            while True:
                text=boot.read_text(errors='replace')
                for match in re.finditer(r'MULTI_IMAGE_PARK_BEGIN ([^\r\n]+)[\r\n]',text):
                    row=parse(match[1])
                    if row['phase']in seen:continue
                    seen.add(row['phase']);vm.verify()
                    with vm.client_affinity():
                        before=stats.process(vm.pid);begin=time.monotonic_ns();time.sleep(5);after=stats.process(vm.pid)
                    elapsed=(time.monotonic_ns()-begin)/1e9
                    row['host_qemu']=dict(**after,idle_wall_s=elapsed,idle_cpu_s=after['cpu_s']-before['cpu_s'],idle_cpu_cores=(after['cpu_s']-before['cpu_s'])/elapsed)
                    rows.append(row);save(RUN/'progress.json',result)
                    print('MULTI_IMAGE_PARK_COST',json.dumps(row),flush=True)
                if re.search(r'MULTI_IMAGE_PARK_PASS ([^\r\n]+)[\r\n]',text) or 'Kernel panic'in text or 'Xid ('in text or 'Graphics Exception:'in text:break
                assert vm.poll()is None,'Native Image guest exited before capacity result'
                assert time.monotonic()<deadline,'Native capacity run timed out; no capacity claim'
                time.sleep(.1)
            final=re.search(r'MULTI_IMAGE_PARK_PASS ([^\r\n]+)[\r\n]',text)
            result.update(passed=final is not None and len(rows)==4,capacity=parse(final[1])if final else None)
            if 'Xid ('in text or 'Graphics Exception:'in text:result['gpu_fault']=True
        result.update(boundary='Shared launcher 8 pinned vCPUs,32GiB,tap/vhost, host QEMU five-second idle CPU/RSS/PSS. Independent alternating payload copies of this lane production Qwen/Smol Images; two fixed execution GPU address spaces/allocations are shared by activations, no per-parked-Image GPU context or user process. Each copy activates once and all reactivate at RAM limit with exact first native captured-prefix decode token. Captures retain their old context256/.20 configuration; text tokenization, fresh prefill and HTTP are absent, so no ratio to Linux HTTP-qualified capacity or causal OS advantage. Image bytes/pages/metadata and RM FB heap/free are guest measurements; host RSS includes the fixed guest envelope. Original two loader payloads remain fixed fixture overhead, excluded from admitted copy count.')
    except BaseException as error:
        result.update(error=repr(error),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        save(RUN/'result.json',result)
        vendor=Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor!='0x10de':raise RuntimeError('STOP GPU vendor '+vendor)
        if result.get('gpu_fault'):
            module('image_capacity_health',REPO/'serve/multi/disk-activate.py').health()
    assert result['passed'],'Native Image retention milestone failed; inspect own build/guest logs'


if __name__=='__main__':main()
