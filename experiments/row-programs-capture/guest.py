#!/usr/bin/env python3
"""One 32768-MiB Linux baseline guest. One queued guest; release gpu.lock between runs.

Prerequisites: the pinned Strata source and packaged engine under --state,
the perf Linux root, and core-strata/init.cpio.gz (the existing disk initrd,
whose init mounts /dev/vda at /model and executes --state/job.sh).
Weights must be a single read-only ext4 image, not a 9p weight mapping.
"""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import shlex
import shutil
import subprocess
import sys
import time

DEVICES = ('0000:02:00.0', '0000:02:00.1')
STOP = Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')
LOCAL_DISK = Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw')


def vendor():
    # sysfs vendor is cached; it remained 0x10de after the live PCI config
    # became all ones on 2026-11-04. Check the device before each guest and
    # after teardown without treating the cached ID as a recovery signal.
    with (Path('/sys/bus/pci/devices')/DEVICES[0]/'config').open('rb', buffering=0) as config:
        raw = config.read(2)
    if len(raw) != 2:
        raise RuntimeError('GPU PCI vendor unreadable')
    return f'0x{int.from_bytes(raw, "little"):04x}'


def end_guest(process):
    """Release the device by ending QEMU. Never suspend a lock owner."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def execute_guest(command, log, timeout, abort_log=None, launcher=None, run=None):
    """Return only after the guest exits, including yield and exception paths."""
    process = None
    try:
        if launcher:
            spec=importlib.util.spec_from_file_location('eval_guest',launcher);shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
            try:process=shared.launch(command,run,profile='offload',lock_held=True)
            except Exception:
                serial=Path(run)/'eval-boot.log'
                if serial.exists() and 'Device or resource busy' in serial.read_text(errors='replace'):
                    print('STRATA_RETRY: VFIO still busy during setup; launcher exited and released its device descriptors',flush=True)
                    return 75
                raise
        else:process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic()+timeout
        while process.poll() is None:
            if abort_log is not None and abort_log.exists() and 'STRATA_CAPTURE_OMISSION ' in abort_log.read_text(errors='replace'):
                print('STRATA_CAPTURE_ABORT: recorder omitted state; ending guest and releasing gpu.lock',flush=True)
                return 1
            left = deadline-time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                process.wait(timeout=min(2, left))
            except subprocess.TimeoutExpired:
                pass
        return process.poll()
    finally:
        if process is not None:
            if launcher:process.close()
            else:end_guest(process)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval-launcher',type=Path)
    p.add_argument('--state', type=Path, default=Path('/workspaces/build/core-strata'))
    p.add_argument('--disk', type=Path, default=Path('/workspaces/models/strata-nvfp4/pack-9b70ad3f.raw'))
    p.add_argument('--model-config', type=Path)
    p.add_argument('--root', type=Path, default=Path('/workspaces/modelos/baselines/stock-root'))
    p.add_argument('--timeout', type=int, default=900)
    p.add_argument('--mode', choices=('http', 'matrix', 'quality', 'upstream'), default='matrix')
    p.add_argument('--ram-budget', type=float)
    p.add_argument('--slot-context', type=int, default=65536)
    p.add_argument('--context', type=int, default=262144)
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('--activity', action='store_true')
    p.add_argument('--kernel-capture', action='store_true', help='CUPTI launch capture (kernels, grids, parameters, modules) of the engine')
    p.add_argument('--engine-path', type=Path)
    p.add_argument('--capture', action='store_true')
    p.add_argument('--capture-window', action='store_true')
    p.add_argument('--window-target', choices=('first','decode','prefill-decode','mtp','rows'), default='first')
    p.add_argument('--prompt-ids', type=Path)
    p.add_argument('--output-tokens', type=int)
    p.add_argument('--recorder', type=Path)
    p.add_argument('--initial-state', action='store_true')
    p.add_argument('--ssd-gbps', type=float)
    p.add_argument('--unbuffered', type=int, choices=(0, 1))
    p.add_argument('--prefill', type=int)
    p.add_argument('--memory-mib', type=int, default=32768)
    p.add_argument('--resident-required', action='store_true')
    p.add_argument('--headroom-gib', type=float)
    p.add_argument('--shape', action='append')
    p.add_argument('--length', type=int, choices=(64, 128, 2048), action='append')
    p.add_argument('--clients', type=int, choices=(1, 4), action='append')
    p.add_argument('--cache-mode', choices=('warm', 'both'), default='warm')
    p.add_argument('--reference-dir', type=Path)
    p.add_argument('--quality-kind', choices=('both', 'qa', 'generation'), default='both')
    a = p.parse_args()
    assert not a.eval_launcher or (a.mode=='matrix' and a.memory_mib==32768)
    assert not a.capture_window or a.capture
    assert not a.initial_state or a.capture_window
    def interrupted(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, interrupted)
    for path in (a.state, a.root):
        assert path.resolve().is_relative_to('/workspaces'), f'PVC path required: {path}'
    local_disk = a.disk.resolve().parent == LOCAL_DISK.parent and a.disk.name.startswith('pack-') and a.disk.suffix == '.raw'
    if local_disk:
        assert LOCAL_DISK.with_name('READY').exists(), 'local disk copy is not READY'
    else:
        assert a.disk.resolve().is_relative_to('/workspaces'), f'unapproved disk path: {a.disk}'
    assert not os.path.ismount(a.disk.parent/'local-9b70ad3f'), 'unmount the downloader before starting QEMU'
    assert a.state == Path('/workspaces/build/core-strata'), 'initrd job path is fixed; rebuild init for another state'
    assert a.disk.exists() and (a.state/'PACK_READY').exists(), 'pinned model pack not ready'
    assert (a.state/'DISK_READY').exists(), 'model image not populated'
    with open(a.state/'cpu-build.lock', 'a') as cpu_lock, open('/workspaces/gpu.lock', 'a') as lock:
        print('STRATA_WAIT: queued on gpu.lock', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            fcntl.flock(cpu_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            print('STRATA_YIELD: core CPU build active; no GPU job queued', flush=True)
            return 75
        before_vendor = vendor()
        if before_vendor == '0xffff' and not STOP.exists():
            STOP.parent.mkdir(parents=True, exist_ok=True)
            STOP.write_text(f'Strata: PCI vendor 0xffff before guest start; mode={a.mode}, capture={a.capture}; no reset attempted\n')
        if STOP.exists() or before_vendor != '0x10de':
            raise SystemExit('GPU stop condition; do not start a guest')
        if a.memory_mib > 32768:
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                               if x.startswith('MemAvailable:')))*1024
            if available < (a.memory_mib+1024)*1024*1024:
                print('STRATA_BLOCKED: host available RAM below guest + 1 GiB; no host swap control accepted',flush=True)
                return 76
        for dev in DEVICES:
            assert (Path('/sys/bus/pci/devices')/dev/'driver').resolve().name == 'vfio-pci'
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        run = a.state/'runs'/(time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'-'+a.mode)
        run.mkdir(parents=True, exist_ok=False)
        runner = Path(__file__).with_name('bench.py')
        # Freeze just the measurement script outside Git, so removing a publishing
        # worktree cannot change or interrupt the run.
        shutil.copyfile(runner, run/'bench.py')
        if a.mode in ('http', 'quality'):
            for name in ('strata-http-hook.py', 'strata-http-client.py'):
                shutil.copyfile(runner.with_name(name), run/name)
        python = a.state/'image/opt/strata/terminal/python/bin/python3'
        cmd = [str(python), str(run/'bench.py'), '--state', str(a.state), '--out', str(run),
               '--mode', 'http-quality' if a.mode == 'quality' else a.mode, '--slot-context', str(a.slot_context), '--slots', str(a.slots),
               '--context', str(a.context),
               '--cache-mode', a.cache_mode, '--quality-kind', a.quality_kind]
        if a.ram_budget is not None:
            cmd += ['--ram-budget', str(a.ram_budget)]
        if a.activity:
            cmd += ['--activity']
        if a.kernel_capture:
            cmd += ['--kernel-capture']
        if a.engine_path:
            assert a.engine_path.resolve().is_relative_to('/workspaces')
            cmd += ['--engine-path', str(a.engine_path)]
        if a.capture:
            cmd += ['--capture']
        if a.capture_window:
            cmd += ['--capture-window']
            cmd += ['--window-target',a.window_target]
        if a.initial_state:
            cmd += ['--initial-state']
        if a.prompt_ids:
            shutil.copyfile(a.prompt_ids, run/'prompt-ids.json')
            cmd += ['--prompt-ids', str(run/'prompt-ids.json')]
        if a.output_tokens:
            cmd += ['--output-tokens', str(a.output_tokens)]
        if a.recorder:
            cmd += ['--recorder', str(a.recorder)]
        if a.ssd_gbps is not None:
            cmd += ['--ssd-gbps', str(a.ssd_gbps)]
        if a.unbuffered is not None:
            cmd += ['--unbuffered', str(a.unbuffered)]
        if a.prefill is not None:
            cmd += ['--prefill', str(a.prefill)]
        if a.model_config:
            assert a.model_config.resolve().is_relative_to('/workspaces')
            shutil.copyfile(a.model_config, run/'model-config.json')
            cmd += ['--model-config', str(run/'model-config.json')]
        if a.resident_required:
            cmd += ['--resident-required']
        if a.headroom_gib is not None:
            cmd += ['--headroom-gib', str(a.headroom_gib)]
        for shape in a.shape or ():
            cmd += ['--shape',shape]
        if a.reference_dir:
            cmd += ['--reference-dir', str(a.reference_dir)]
        for length in a.length or ():
            cmd += ['--length', str(length)]
        for clients in a.clients or ():
            cmd += ['--clients', str(clients)]
        (a.state/'job.sh').write_text('set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n'
                                    f'export HOME={a.state}/home TMPDIR={a.state}/tmp PYTHONDONTWRITEBYTECODE=1\n'
                                    'mkdir -p "$HOME" "$TMPDIR"\n' + shlex.join(cmd) + '\n')
        firmware = a.root/'usr/share/OVMF'
        shutil.copyfile(firmware/'OVMF_VARS_4M.fd', run/'vars.fd')
        qemu = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
                '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '24,sockets=1,cores=24,threads=1',
                '-m', str(a.memory_mib), '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot',
                '-monitor', 'none', '-net', 'none', '-kernel', str(a.state/'tools/boot/vmlinuz-6.12.113+deb13-amd64'),
                '-initrd', str(a.state/'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
                '-virtfs', f'local,path={a.root},mount_tag=perfroot,security_model=none,readonly=on',
                '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none',
                '-drive', f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on',
                '-drive', f'if=pflash,format=raw,unit=1,file={run}/vars.fd',
                '-drive', f'if=none,id=weights,format=raw,cache=none,aio=threads,readonly=on,file={a.disk}',
                '-device', 'virtio-blk-pci,drive=weights']
        for dev in DEVICES:
            qemu += ['-device', 'vfio-pci,host='+dev]
        if a.mode in ('http', 'quality'):
            index = qemu.index('-net')
            del qemu[index:index+2]
            qemu += ['-netdev', 'user,id=http,hostfwd=tcp:127.0.0.1:18095-:8095',
                     '-device', 'virtio-net-pci,netdev=http']
        (run/'guest.json').write_text(json.dumps({'qemu': qemu, 'bench': cmd,
            'boundary': f'stock Linux 6.12.113, NVIDIA 615.78.08; 24 vCPUs, {a.memory_mib} MiB; no guest swap; VFIO DMA pins guest RAM',
            'diagnostic':True,'shared_launcher':str(a.eval_launcher) if a.eval_launcher else None,'effective_vcpus':20 if a.eval_launcher else 24,
            'memory_mib':a.memory_mib,'resident_required':a.resident_required,
            'disk_backing': str(a.disk.resolve()),
            'disk_location': 'g485 local container disk' if local_disk else 'Longhorn network PVC',
            'vendor_before': vendor()}, indent=2)+'\n')
        print('STRATA_RUN', run, flush=True)
        client = None
        try:
            if a.mode in ('http', 'quality'):
                with (run/'http-client.log').open('w') as client_log:
                    client = subprocess.Popen(['/workspaces/venvs/perf-sglang/bin/python',
                        str(run/'strata-http-client.py'), '--out', str(run)],
                        stdout=client_log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                                 TMPDIR=str(a.state/'tmp'), HOME=str(a.state/'home')))
            with (run/'console.log').open('wb') as log:
                result = execute_guest(qemu, log, a.timeout, (run/'engine.log') if a.capture else None,a.eval_launcher,run)
            if result:
                return result
            if not (run/'COMPLETE').exists():
                raise RuntimeError(f'guest did not complete: {run}/console.log')
            if client is not None:
                assert client.wait(timeout=30) == 0, f'HTTP client failed: {run}/http-client.log'
            return 0
        finally:
            if client is not None:
                end_guest(client)
            after = vendor()
            (run/'vendor-after.txt').write_text(after+'\n')
            if after == '0xffff':
                STOP.parent.mkdir(parents=True, exist_ok=True)
                STOP.write_text(f'Strata guest: PCI vendor 0xffff after {run}; mode={a.mode}, capture={a.capture}, engine={a.engine_path or "packaged Strata"}; inspect guest.json/config.json for shape and precision; stop GPU work\n')
                raise RuntimeError('GPU vendor 0xffff; stop and report')
            serial_path=run/('eval-boot.log' if a.eval_launcher else 'console.log')
            serial=serial_path.read_text(errors='replace') if serial_path.exists() else ''
            if after=='0x10de' and ('Xid (' in serial or sys.exc_info()[0] is subprocess.TimeoutExpired):
                # An engine stream fault does not freeze the fleet. QEMU has
                # exited; queue one stock CUDA check after releasing this run.
                raise RuntimeError('engine stream fault during capture; run a stock CUDA health check before the next GPU job')
            if after != '0x10de':
                raise RuntimeError(f'unexpected GPU vendor {after}')


if __name__ == '__main__':
    sys.exit(main())
