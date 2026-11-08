#!/usr/bin/env python3
"""Already-serving A -> public CRIU B restore -> exact host-side HTTP token.

Uses the shared launcher and one local raw timing file. File-based activation
control has explicit overhead and stays inside this diagnostic's total.
"""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'criu-restore'
CAPTURE = ROOT / 'criu-activate'
DISK = Path('/var/tmp/modelos-disk-tier/multi-linux-qwen.raw')
IMAGES = ROOT / 'linux-disk-model/checkpoint'


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


cr = load('multi_criu_capture', 'serve/multi/criu-activate.py')
http = cr.http


def save(path, value):
    temporary = path.with_suffix('.next')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def wait_file(path, vm=None, timeout=600):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if vm is not None:
            assert vm.poll() is None, 'Guest exited while waiting for ' + str(path)
        assert time.monotonic() < deadline, 'Control timeout: ' + str(path)
        time.sleep(.01)
    return json.loads(path.read_text())


def control():
    assert os.getpid() == 1 and Path('/run/busybox').exists()
    http.RUN = RUN
    Path('/proc/sys/kernel/io_uring_disabled').write_text('2\n')
    environment = dict(os.environ,
                       PATH=f'{ROOT}/toolchain/usr/sbin:{ROOT}/toolchain/usr/bin:{cr.TOOLS}/root/usr/bin:' + os.environ['PATH'],
                       LD_LIBRARY_PATH=f'{ROOT}/toolchain/usr/lib/x86_64-linux-gnu:{cr.TOOLS}/root/usr/lib/x86_64-linux-gnu:' + os.environ.get('LD_LIBRARY_PATH', ''),
                       XTABLES_LIBDIR=str(ROOT / 'toolchain/usr/lib/x86_64-linux-gnu/xtables'))
    with (RUN / 'modules.log').open('wb') as log:
        for name in ('unix_diag', 'tcp_diag', 'udp_diag', 'netlink_diag', 'af_packet_diag', 'ip_tables',
                     'iptable_filter', 'iptable_raw', 'xt_tcpudp', 'xt_mark', 'nf_tables', 'nft_compat'):
            subprocess.run([str(cr.TOOLS / 'root/usr/bin/modprobe'), name], env=environment,
                           stdout=log, stderr=subprocess.STDOUT, timeout=20)
    fixture = json.loads((CAPTURE / 'original-worker.json').read_text())
    assert fixture['listen_host'] == '0.0.0.0'
    assert (IMAGES / 'inventory.img').is_file()
    hooks = RUN / 'hooks'
    hooks.mkdir(exist_ok=True)
    a = None
    restored = None
    rows = []
    error_details = None
    try:
        a, _, _, _ = http.launch('active-a', ROOT / 'models/smollm2-135m', 8301, hooks, host='0.0.0.0')
        common = ['-L', cr.PLUGINS, '-D', IMAGES, '-v4', '--shell-job', '--tcp-established',
                  '--link-remap', '--file-locks', '--manage-cgroups=ignore',
                  '--external', 'mnt[]:sm', '--ghost-limit', str(64 << 20)]
        for repeat in range(3):
            stage = RUN / f'restore-{repeat}'
            stage.mkdir(exist_ok=True)
            # CRIU refuses an existing pidfile from an earlier guest.
            (stage / 'restored.pid').unlink(missing_ok=True)
            rootfs = stage / 'rootfs'
            rootfs.mkdir(exist_ok=True)
            cr.tool(['/run/busybox', 'mount', '--bind', '/', rootfs], stage, 'rootfs', environment)
            if repeat:
                http.request(8301, '/resume_memory_occupation', {})
            http.request(8301, '/flush_cache?timeout=30', {})
            active = http.token(8301, fixture['a_text'], time.perf_counter_ns())
            reference_a = fixture['a_reference']
            assert (active['ids'], active['text']) == (reference_a['ids'], reference_a['text'])
            for path in IMAGES.iterdir():
                if path.is_file():
                    with path.open('rb') as file:
                        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            # Replayed stdout appends to the original external file. Restore
            # its captured length outside timing before CRIU validates it.
            stdio = CAPTURE / 'capture/server.log'
            assert stdio.stat().st_size >= fixture['stdio_file_bytes']
            with stdio.open('r+b') as log:
                log.truncate(fixture['stdio_file_bytes'])
            before = http.disk_bytes()
            save(RUN / f'ready-{repeat}.json', dict(serving_a=True))
            wait_file(RUN / f'start-{repeat}.json')
            begin = time.perf_counter_ns()
            http.request(8301, '/release_memory_occupation', {})
            parked = time.perf_counter_ns()
            mounts = ['--external', f'mnt[perfroot]:{rootfs}', '--external', 'mnt[workspace]:/workspaces',
                      '--external', f'mnt[disktier]:{ROOT}/linux-disk-model']
            restore_ns = cr.tool([cr.CRIU, 'restore', *common, *mounts, '-W', stage,
                                  '--mntns-compat-mode', '--root', rootfs, '--restore-detached',
                                  '--pidfile', stage / 'restored.pid', '-o', 'restore.log'],
                                 stage, 'restore', environment)
            restored = int((stage / 'restored.pid').read_text())
            phases = dict(park_a_ns=parked-begin, public_restore_ns=restore_ns)
            save(RUN / f'restored-{repeat}.json', phases)
            gate = wait_file(RUN / f'complete-{repeat}.json')
            row = dict(repeat=repeat, disk_bytes=http.disk_bytes()-before, exact=gate['exact'], **phases)
            rows.append(row)
            cr.reap(restored)
            restored = None
            subprocess.run(['/run/busybox', 'umount', str(rootfs)], check=True)
            save(RUN / f'finished-{repeat}.json', row)
            assert gate['exact'], 'Host TCP token gate failed'
        http.request(8301, '/resume_memory_occupation', {})
        active = http.token(8301, fixture['a_text'], time.perf_counter_ns())
        reference_a = fixture['a_reference']
        assert (active['ids'], active['text']) == (reference_a['ids'], reference_a['text'])
    except BaseException as error:
        error_details = repr(error)
        traceback.print_exc()
    finally:
        cr.reap(restored)
        http.stop(a)
        result = dict(passed=len(rows)==3 and all(r['exact'] for r in rows), error=error_details, rows=rows)
        save(RUN / 'guest-result.json', result)
        print('MULTI_CRIU_RESTORE_RESULT', json.dumps(result), flush=True)
        subprocess.run(['/run/busybox', 'poweroff', '-f'], check=False)


def prepare():
    # The old loopback-listening dump cannot expose the frozen host TCP boundary.
    # Recapture once with the original production HTTP socket bound to all NICs.
    fixture = CAPTURE / 'original-worker.json'
    if not fixture.exists() or json.loads(fixture.read_text()).get('listen_host') != '0.0.0.0':
        old = cr.IMAGES.resolve()
        assert old == Path('/workspaces/multi/criu-activate/checkpoint')
        if old.exists():
            shutil.rmtree(old)
        cr.main()
    captured = json.loads((CAPTURE / 'result.json').read_text())
    assert captured['passed'] and (cr.IMAGES / 'inventory.img').is_file()
    RUN.mkdir(exist_ok=True)
    for pattern in ('ready-*.json', 'start-*.json', 'restored-*.json', 'complete-*.json', 'finished-*.json'):
        for path in RUN.glob(pattern):
            path.unlink()
    disk = load('multi_linux_disk', 'serve/multi/linux-disk.py')
    disk.RUN = RUN
    disk.prepare(checkpoint=cr.IMAGES)
    cr.prepare_guest_init(RUN)
    venv = Path('/workspaces/venvs/perf-sglang')
    libraries = ':'.join(str(p) for p in venv.glob('lib/python*/site-packages/nvidia/*/lib'))
    libraries += ':' + str(next(venv.glob('lib/python*/site-packages/torch/lib'))) + ':/usr/lib'
    job = f'''set -eu
ulimit -c 0
export PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:{venv}/bin:/usr/sbin:/usr/bin:/sbin:/bin
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export LD_LIBRARY_PATH={libraries}
export HOME={ROOT}/home TMPDIR={ROOT}/tmp TORCHINDUCTOR_CACHE_DIR={ROOT}/inductor TRITON_CACHE_DIR={ROOT}/triton
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4
exec {venv}/bin/python {Path(__file__).resolve()} --guest
'''
    (ROOT / 'job.sh').write_text(job)


def main():
    RUN.mkdir(exist_ok=True)
    rows = []
    error_details = None
    try:
        prepare()
        fixture = json.loads((CAPTURE / 'original-worker.json').read_text())
        launcher = load('multi_shared_launcher', 'serve/eval/guest.py')
        payload = ['qemu-system-x86_64', '-kernel', '/workspaces/modelos/toolchain/boot/vmlinuz-6.12.113+deb13-amd64',
                   '-initrd', str(RUN / 'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
                   '-virtfs', 'local,path=/workspaces/modelos/baselines/stock-root,mount_tag=perfroot,security_model=none,readonly=on',
                   '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none']
        with launcher.launch(payload, RUN / 'guest', profile='small', timing_disk=DISK, lock_held=True) as vm:
            boot = RUN / 'boot.log'
            boot.unlink(missing_ok=True)
            boot.symlink_to(vm.run_dir / 'eval-boot.log')
            wait_file(RUN / 'ready-0.json', vm)
            vm.verify()
            http.HOST = vm.host
            with vm.client_affinity():
                for repeat, (text, reference) in enumerate(zip(fixture['texts'], fixture['references'])):
                    wait_file(RUN / f'ready-{repeat}.json', vm)
                    # Include file-control dispatch/polling, A parking and public
                    # restore in host total; report control residual separately.
                    begin = time.perf_counter_ns()
                    save(RUN / f'start-{repeat}.json', {})
                    phases = wait_file(RUN / f'restored-{repeat}.json', vm)
                    request_begin = time.perf_counter_ns()
                    output = http.token(8300, text, begin)
                    exact = (output['ids'], output['text']) == (reference['ids'], reference['text'])
                    save(RUN / f'complete-{repeat}.json', dict(exact=exact))
                    parts = wait_file(RUN / f'finished-{repeat}.json', vm)
                    row = dict(total_ns=output['ttft_ns'], complete_ns=output['complete_ns'],
                               request_to_first_ns=output['ttft_ns']-(request_begin-begin),
                               control_ns=request_begin-begin-phases['park_a_ns']-phases['public_restore_ns'],
                               prompt_tokens=128, output_tokens=1, **parts)
                    rows.append(row)
                    print('MULTI_CRIU_HTTP_ACTIVATE', json.dumps(row), flush=True)
                    assert exact, row
            assert vm.wait(timeout=120) == 0
        assert json.loads((RUN / 'guest-result.json').read_text())['passed']
    except BaseException as error:
        error_details = repr(error)
        traceback.print_exc()
    finally:
        DISK.unlink(missing_ok=True)
        result = dict(passed=len(rows)==3 and error_details is None and all(r['exact'] for r in rows),
                      diagnostic=True, error=error_details, rows=rows,
                      checkpoint_image_bytes=json.loads((CAPTURE / 'result.json').read_text()).get('checkpoint_image_bytes'),
                      boundary='Shared launcher: 8 pinned vCPUs/32GiB, tap/vhost, host client CPUs20-23. Already-booted guest serving Smol A -> park A -> public CUDA/CRIU Qwen B restore from cold local ext4/virtio read-only raw cache=none io_uring -> first exact HTTP/SSE text token. Full 128/1 request, tokenizer/detokenizer and fresh prefill server side, context8192 .85 fraction max128. Host timer includes file-control dispatch/polling; its residual is reported separately. Dump/staging/boot/RM excluded. Diagnostic: no quiet-host window, only three samples, no matched ModelOS ratio.')
        save(RUN / 'result.json', result)
        vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor != '0x10de':
            raise RuntimeError('STOP GPU vendor ' + vendor)
        boot = RUN / 'boot.log'
        if boot.exists():
            text = boot.read_text(errors='replace')
            if 'Xid (' in text or 'Graphics Exception:' in text:
                cr.module('disk_activate', 'health.py').health()
    assert result['passed'], 'Live-guest CRIU restore failed; inspect own result/stage logs'


if __name__ == '__main__':
    control() if '--guest' in sys.argv else main()
