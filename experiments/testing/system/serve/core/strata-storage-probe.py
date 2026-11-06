#!/usr/bin/env python3
"""Read one real model window through the ring-0 block path; no GPU involved."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zlib

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--state', type=Path, default=Path('/workspaces/build/core-strata'))
p.add_argument('--disk', type=Path, default=Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'))
p.add_argument('--locked', action='store_true', help='caller already owns cpu-build.lock')
p.add_argument('--bytes', type=int, default=4096)
p.add_argument('--parallel', type=int, choices=(1,4), default=1)
p.add_argument('--cpu', action='store_true', help='production CPU expert component CRC gate')
p.add_argument('--pool',action='store_true',help='epoch-tagged pinned CPU pool integration gate')
p.add_argument('--mixed',action='store_true',help='all accepted mixed-format CPU pairs at widths 1/8')
a = p.parse_args()
assert not a.pool or (a.cpu and a.mixed)
assert a.state.resolve().is_relative_to('/workspaces')
fixture=a.disk.resolve()==a.state/'cpu-production/probe-iq.raw'
mixed=a.mixed and a.cpu and a.disk.resolve()==Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw') and a.disk.with_name('READY').read_text().split()==['ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF','ed59f92082b1e93c0e96d60a8b11aab089b52f09','IQ3_S']
assert (fixture and a.cpu) or mixed or (a.disk.resolve() == Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw') and a.disk.with_name('READY').exists())
lock = (a.state/'cpu-build.lock').open('a')
if not a.locked:
    fcntl.flock(lock, fcntl.LOCK_EX)
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ':'.join(str(x) for x in (
    a.state/'tools/usr/lib/x86_64-linux-gnu', Path('/workspaces/build/perf/root/usr/lib/x86_64-linux-gnu')))
debugfs = a.state/'tools/usr/sbin/debugfs'
if fixture or mixed:
    offset=0
else:
    stat = subprocess.check_output([str(debugfs), '-R', 'stat /pack/experts.bin', str(a.disk)],
                               env=env, stderr=subprocess.STDOUT, text=True)
    blocksize = subprocess.check_output([str(debugfs), '-R', 'stats', str(a.disk)],
                                    env=env, stderr=subprocess.STDOUT, text=True)
    block = int(re.search(r'Block size:\s+(\d+)', blocksize)[1])
    physical = int(re.search(r'\(0(?:-\d+)?\):(\d+)', stat)[1])
    offset = physical*block
    assert block == 4096 and offset % 512 == 0
with a.disk.open('rb', buffering=0) as stream:
    stream.seek(offset)
    window = stream.read(a.bytes)
assert len(window) == a.bytes and a.bytes % 512 == 0
crc = zlib.crc32(window)
assert crc
run = a.state/'storage-probes'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
run.mkdir(parents=True)
firmware = Path('/workspaces/build/perf/root/usr/share/OVMF')
shutil.copyfile(firmware/'OVMF_VARS_4M.fd', run/'vars.fd')
args = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
        '-smp', '2', '-m', '1024', '-nodefaults', '-display', 'none',
        '-serial', 'stdio', '-no-reboot', '-monitor', 'none', '-net', 'none',
        '-drive', f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on',
        '-drive', f'if=pflash,format=raw,unit=1,file={run}/vars.fd',
        '-kernel', str(a.state/'storage-native/arch/x86/boot/bzImage'),
        '-append', 'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon panic=-1 '+
                   (('strata_cpu_pool_probe.run=1' if a.pool else 'strata_cpu_probe.run=1') if a.cpu else f'modelos_strata.probe_sector={offset//512} '
                    f'modelos_strata.probe_crc={crc} modelos_strata.probe_only=1 '
                    f'modelos_strata.probe_bytes={a.bytes} modelos_strata.probe_parallel={a.parallel}'),
        '-drive', f'if=none,id=model,format=raw,cache=none,aio=threads,readonly=on,file={a.disk}',
        '-device', 'virtio-blk-pci,drive=model']
with (run/'boot.log').open('w') as log:
    result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=60)
text = (run/'boot.log').read_text()
tag = 'STRATA_CPU result=' if a.cpu else 'STRATA_STORAGE result='
line = next((x for x in text.splitlines() if tag in x), '')
expected_crc = (None if mixed else json.loads((a.state/'cpu-production/component.json').read_text())['expected_crc']) if a.cpu else crc
observed = re.search(r'crc=([0-9a-fA-F]+)', line)
passed = (result.returncode == 0 and bool(re.search(r'result=0 cpl=0 mm=none ', line))
          and observed is not None and int(observed[1], 16) == expected_crc)
if mixed:
    cases=json.loads((a.state/'cpu-production/mixed-component.json').read_text())['cases']
    lines=[x for x in text.splitlines() if 'STRATA_CPU result=' in x]
    passed=result.returncode==0 and len(lines)==2*len(cases)
    for i,l in enumerate(lines):
        match=re.search(r'result=0 cpl=0 mm=none cpu=\d+ case=(\d+) activation_rows=(\d+) gu=(\d+) down=(\d+).*?crc=([0-9a-fA-F]+)',l)
        ci,wi=divmod(i,2)
        passed=passed and match is not None and ci<len(cases)
        if match and ci<len(cases):
            passed=passed and tuple(map(int,match.groups()[:4]))==(ci,(1,8)[wi],cases[ci]['format'][2],cases[ci]['format'][3]) and int(match[5],16)==cases[ci]['expected'][wi]
    line=next((x for x in text.splitlines() if 'STRATA_CPU_MIXED result=' in x),'')
    passed=passed and f'STRATA_CPU_MIXED result=0 cases={2*len(cases)} ' in line
if a.pool:
    line=next((x for x in text.splitlines() if 'STRATA_CPU_POOL result=' in x),'')
    passed=result.returncode==0 and f'STRATA_CPU_POOL result=0 workers=2 epochs=2 checked_jobs={2*len(cases)+3} cpl=0 mm=none ' in line
if a.parallel > 1 and not a.cpu:
    peak = re.search(r'peak_inflight=(\d+)', line)
    passed = passed and peak is not None and int(peak[1]) > 1
(run/'result.json').write_text(json.dumps(dict(passed=passed, qemu_exit=result.returncode, boundary=('real expert(s), fixed synthetic f32 activation(s), CRC against identical production object on Linux; '
    if a.cpu else f'{a.bytes} immutable expert bytes × {a.parallel} readers, CRC gate; ')+'ring-0 pinned kernel thread, direct virtqueue, '+('PVC component fixture' if fixture else 'g485 local virtio image')+', no GPU/TCP/LLM token gate',
    sector=offset//512, expected_crc=expected_crc, line=line, command=args), indent=2)+'\n')
print('STRATA_STORAGE_PROBE', 'PASS' if passed else 'FAIL', line, run, flush=True)
raise SystemExit(0 if passed else 1)
