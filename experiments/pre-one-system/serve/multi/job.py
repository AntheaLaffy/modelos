#!/usr/bin/env python3
"""One locked capture-and-switch milestone; production GPU programs stay opaque."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
DEVICES = ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2')


def healthy():
    vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
    if vendor != '0x10de':
        raise RuntimeError('STOP: GPU vendor ' + vendor)


def run(command, **kwargs):
    print('MULTI_COMMAND', *map(str, command), flush=True)
    subprocess.run(list(map(str, command)), check=True, stdin=subprocess.DEVNULL, **kwargs)
    healthy()


def paired_restore(images, work, compiler):
    states = [json.loads((p / 'state.json').read_text()) for p in images]
    base = 0x100000000
    second = base + ((states[0]['payload_bytes'] + 0x1fffff) & ~0x1fffff)
    restore = (REPO / 'serve/kernels/image-restore.h').read_text()
    declarations = '''static NvU64 multi_copied,multi_zeroed,multi_stores;
static void multi_copy(void __iomem *d,const void *s,size_t n){multi_copied+=n;memcpy_toio(d,s,n);}
static void multi_zero(void __iomem *d,int v,size_t n){multi_zeroed+=n;memset_io(d,v,n);}
static void multi_write32(u32 v,void __iomem *d){multi_stores+=4;writel(v,d);}
static void multi_write64(u64 v,void __iomem *d){multi_stores+=8;writeq(v,d);}
'''
    body = [declarations]
    obj = work / 'native/init/modelos_l1'
    obj.mkdir(parents=True, exist_ok=True)
    for index, (image, physical) in enumerate(zip(images, (base, second))):
        prefix = f'm{index}_'
        def namespace(text):
            return re.sub(r'\b(?:state_[A-Za-z0-9_]+|STATE_[A-Za-z0-9_]+)\b', lambda m: prefix + m[0], text)
        header = f'multi-{index}-state.h'
        (obj / header).write_text(namespace((image / 'state-data.h').read_text()))
        code = restore.replace('#include "state-data.h"', f'#include "{header}"')
        code = code.replace('memremap(0x100000000ULL,', f'memremap({physical}ULL,')
        for original, replacement in [('memcpy_toio(', 'multi_copy('), ('memset_io(', 'multi_zero('), ('writel(', 'multi_write32('), ('writeq(', 'multi_write64(')]:
            code = code.replace(original, replacement)
        body.append(namespace(code))
        body.append(f'''
#if !{prefix}STATE_HAS_REQUEST || !{prefix}STATE_INPUT_RECORDS
#error multi switch requires captured production input records
#endif
static NV_STATUS multi_first_{index}(struct l1_context *c,void *source)
{{
 {prefix}state_prepare_counters(source);
 {prefix}state_request_inputs(source,0,{prefix}state_initial_tokens);
 for(unsigned i=0;i<ARRAY_SIZE({prefix}state_submissions);i++)if(!{prefix}state_submissions[i].setup){{
  NV_STATUS status={prefix}state_replay_submission(c,source,&{prefix}state_submissions[i]);if(status!=NV_OK)return status;
 }}
 return {prefix}state_output_token(0)=={prefix}state_reference[1]?NV_OK:NV_ERR_INVALID_DATA;
}}
static NV_STATUS multi_sample_{index}(struct l1_context *c,void *source,bool ram,unsigned repetition)
{{
 /* Empty the target's captured memory while retaining its address-space/allocation reservation.
  * This is rematerialization, not an allocator-eviction or disk result. */
 if(ram)for(unsigned i=0;i<ARRAY_SIZE({prefix}state_memory);i++)if(!{prefix}state_queue_allocation(i)){{
  for(NvU64 o=0;o<{prefix}state_memory[i].bytes;o+=65536){{
   memset_io((char __iomem *){prefix}state_memory[i].cpu+o,0,min_t(NvU64,65536,{prefix}state_memory[i].bytes-o));cond_resched();
  }}
 }}
 wmb();multi_copied=multi_zeroed=multi_stores=0;
 NvU64 start=ktime_get_ns();NV_STATUS status=NV_OK;
 if(ram)status={prefix}state_copy_snapshot(source,true);
 if(status==NV_OK)status=multi_first_{index}(c,source);
 NvU64 elapsed=ktime_get_ns()-start;
 pr_info("MULTI_SWITCH model={index} tier=%s repeat=%u ns=%llu copied_bytes=%llu zeroed_bytes=%llu io_store_bytes=%llu exact=%u status=%x cpl=0 mm=none\\n",ram?"ram-retained-allocation":"resident",repetition,elapsed,multi_copied,multi_zeroed,multi_stores,status==NV_OK,status);
 return status;
}}
''')
    body.append(f'''
static NV_STATUS multi_restore(struct l1_context *first)
{{
 struct l1_context second={{.stack=first->stack,.client=first->client,.device=first->device,.sub=first->sub}};
 NV_STATUS status=m0_state_image_restore(first);if(status!=NV_OK)return status;
 status=l1_replay(&second,NULL);if(status!=NV_OK)return status;
 if(first->virt==second.virt || first->resources[L1_VA].value==second.resources[L1_VA].value)return NV_ERR_INVALID_STATE;
 pr_info("MULTI_ADDRESS_SPACES first_va=%x second_va=%x first_dma=%x second_dma=%x original_gpu_vas=1\\n",(unsigned)first->resources[L1_VA].value,(unsigned)second.resources[L1_VA].value,first->virt,second.virt);
 status=m1_state_image_restore(&second);if(status!=NV_OK)return status;
 void *a=memremap({base}ULL,m0_STATE_IMAGE_BYTES,MEMREMAP_WB);
 void *b=memremap({second}ULL,m1_STATE_IMAGE_BYTES,MEMREMAP_WB);
 if(!a || !b)return NV_ERR_NO_MEMORY;
 for(unsigned r=0;r<12;r++){{
  status=multi_sample_0(first,a,false,r);if(status!=NV_OK)goto done;
  status=multi_sample_1(&second,b,false,r);if(status!=NV_OK)goto done;
 }}
 for(unsigned r=0;r<3;r++){{
  status=multi_sample_0(first,a,true,r);if(status!=NV_OK)goto done;
  status=multi_sample_1(&second,b,true,r);if(status!=NV_OK)goto done;
 }}
 pr_info("MULTI_SWITCH_PASS resident=24 ram=6 disk=unmeasured prefill=stock-snapshot tokenization=excluded tcp=excluded\\n");
done:
 memunmap(a);memunmap(b);return status;
}}
''')
    target = compiler / 'serve/multi'
    target.mkdir(exist_ok=True)
    (target / 'pair-restore.h').write_text('\n'.join(body))
    script = (REPO / 'serve/kernels/build-state-image.sh').read_text()
    script = script.replace('cp serve/kernels/image-restore.h "$root/state-data.h" "$out/init/modelos_l1/"', 'cp serve/multi/pair-restore.h "$out/init/modelos_l1/image-restore.h"\ncp "$root/state-data.h" "$out/init/modelos_l1/state-data.h"')
    script = script.replace('return state_image_restore(&c);', 'return multi_restore(&c);')
    build = compiler / 'serve/kernels/build-pair-image.sh'
    build.write_text(script)
    with (ROOT / 'pair-build.log').open('wb') as log:
        run(['bash', build, work], cwd=compiler, stdout=log, stderr=subprocess.STDOUT)
    return states, base, second


def ensure_build_tools():
    if shutil.which('flex') and shutil.which('bison') and shutil.which('m4'):
        return
    packages = ROOT / 'toolchain/packages'
    packages.mkdir(parents=True, exist_ok=True)
    run(['apt-get', '-o', 'Acquire::Retries=2', 'download', 'flex', 'bison', 'm4', 'libfl2'], cwd=packages)
    for package in packages.glob('*.deb'):
        run(['dpkg-deb', '-x', package, ROOT / 'toolchain'])


def resume_image(image, work, compiler):
    state_file = work / 'state.json'
    if not state_file.exists():
        return False
    state = json.loads(state_file.read_text())
    source = Path(state['source'])
    if str(image / 'capture-config') not in (source / 'job.sh').read_text():
        return False
    print('MULTI_REUSE_CAPTURE', source, 'payload_bytes', state['payload_bytes'], flush=True)
    with (image / 'build.log').open('ab') as log:
        run(['bash', compiler / 'serve/kernels/build-state-image.sh', work], cwd=compiler, stdout=log, stderr=subprocess.STDOUT)
    for name in ('memory.bin', 'state-data.h', 'state.json'):
        shutil.copyfile(work / name, image / name)
    shutil.copyfile(work / 'native/arch/x86/boot/bzImage', image / 'bzImage')
    for pattern in ('slots-*-prompt-a-*.json', 'output-*-prompt-a.json'):
        for path in source.glob(pattern):
            shutil.copyfile(path, image / path.name)
    return True


def main():
    healthy()
    ensure_build_tools()
    spec = importlib.util.spec_from_file_location('multi_capture', REPO / 'serve/multi/capture.py')
    capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capture)
    tool, small = capture.prepare()
    compiler = tool.parents[2]
    # The outer flock holds the entire reservation. Remove nested acquisitions in our private copy.
    for name in ('modelos', 'image.py', 'image-native.py'):
        path = tool.parent / name
        text = path.read_text()
        text = re.sub(r"\['flock',\s*'-n',\s*'/workspaces/gpu.lock',", '[', text)
        text = re.sub(r"\['flock',\s*'/workspaces/gpu.lock',", '[', text)
        path.write_text(text)
    images = []
    for name, model in [('qwen', Path('/workspaces/models/qwen3-0.6b/hf')), ('smollm', small)]:
        healthy()
        image = ROOT / ('image-' + name)
        if (image / 'bzImage').exists() and (image / 'state.json').exists():
            images.append(image)
            continue
        if image.exists() and resume_image(image, ROOT / 'image-build-native', compiler):
            images.append(image)
            continue
        if image.exists():
            image = ROOT / (image.name + '-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        config = ROOT / ('config-' + name)
        config.mkdir(exist_ok=True)
        command = [sys.executable, '-m', 'sglang.launch_server', '--model-path', str(model), '--served-model-name', 'perf', '--host', '127.0.0.1', '--port', '8000', '--dtype', 'bfloat16', '--context-length', '256', '--mem-fraction-static', '.20', '--max-total-tokens', '2048', '--max-running-requests', '1', '--chunked-prefill-size', '256', '--attention-backend', 'triton', '--cuda-graph-bs-decode', '1', '--cuda-graph-backend-prefill', 'disabled', '--skip-server-warmup']
        def case(seed):
            import random
            rng = random.Random(seed)
            return dict(input_ids=[rng.randrange(100,12000) for _ in range(64)], outputs=8)
        fixture = dict(record_inputs=True, warmup=case(63), capture=[case(61), case(62)], flush_before_capture=True)
        (config / 'command.json').write_text(json.dumps(command))
        (config / 'requests.json').write_text(json.dumps(fixture))
        run([sys.executable, tool, 'image', 'build', '--engine', 'sglang', '--model', model, '--config', config, '--batch', '1', '--input-length', '64', '--output-length', '8', '--output', image], cwd=compiler)
        images.append(image)
    (ROOT / 'pair-images.json').write_text(json.dumps(list(map(str, images))))
    work = ROOT / 'image-build-native'
    states, first, second = paired_restore(images, work, compiler)
    firmware = Path('/workspaces/serve/toolchain/usr/share/OVMF')
    shutil.copyfile(firmware / 'OVMF_VARS_4M.fd', ROOT / 'pair-vars.fd')
    total = second - first + states[1]['payload_bytes']
    reserved = (total + 4095) // 4096 * 4096
    command = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on', '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '24576', '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none', '-net', 'none', '-kernel', str(work / 'native/arch/x86/boot/bzImage'), '-append', f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon efi=noruntime memmap={reserved//1024}K$0x100000000', '-drive', f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on', '-drive', f'if=pflash,format=raw,unit=1,file={ROOT}/pair-vars.fd']
    for image, address in zip(images, (first, second)):
        command += ['-device', f'loader,file={image}/memory.bin,addr={address},force-raw=on']
    for device in DEVICES:
        command += ['-device', 'vfio-pci,host=' + device]
    (ROOT / 'pair-command.json').write_text(json.dumps(command, indent=2))
    boot = ROOT / 'pair-boot.log'
    with boot.open('wb') as log:
        guest = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while guest.poll() is None and time.monotonic() < deadline:
                text = boot.read_text(errors='replace')
                if 'MULTI_SWITCH_PASS' in text or 'Kernel panic' in text or 'MODELOS_READY' in text:
                    break
                time.sleep(.2)
        finally:
            if guest.poll() is None:
                guest.terminate()
            try:
                guest.wait(timeout=10)
            except subprocess.TimeoutExpired:
                guest.kill(); guest.wait()
    healthy()
    text = boot.read_text(errors='replace')
    rows = [dict(model=int(m[0]), tier=m[1], repeat=int(m[2]), ns=int(m[3]), copied_bytes=int(m[4]), zeroed_bytes=int(m[5]), io_store_bytes=int(m[6]), exact=int(m[7]), status=m[8]) for m in re.findall(r'MULTI_SWITCH model=(\d+) tier=(\S+) repeat=(\d+) ns=(\d+) copied_bytes=(\d+) zeroed_bytes=(\d+) io_store_bytes=(\d+) exact=(\d+) status=([0-9a-f]+)', text)]
    passed = 'MULTI_SWITCH_PASS' in text and len(rows) == 30 and all(r['exact'] for r in rows)
    (ROOT / 'switch-result.json').write_text(json.dumps(dict(passed=passed, images=list(map(str,images)), boundary='CPL0 internal first native decode token after stock prefill snapshot; tokenization/TCP excluded. RAM case empties/reloads nonqueue memory while retaining allocations; copy/zero/store byte counts are software-issued bytes, not measured PCIe traffic. Disk unmeasured.', rows=rows), indent=2))
    if not passed:
        raise RuntimeError('Paired native restore/switch failed; inspect pair-build.log and pair-boot.log')


if __name__ == '__main__':
    main()
