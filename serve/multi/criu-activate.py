#!/usr/bin/env python3
"""Public CUDA/CRIU activation in a guest already serving A; local disk only.

Reuses the production checkpoint controller's namespace and compatibility
settings. No CUDA/CRIU implementation or production compute is replaced.
"""
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'criu-activate'
DISK = Path('/var/tmp/modelos-disk-tier/multi-linux-qwen.raw')
TOOLS = Path('/workspaces/serve/checkpoint-tools')
CRIU = TOOLS / 'source/criu/criu'
PLUGINS = TOOLS / 'root/usr/libexec/criu'
CHECKPOINT = TOOLS / 'root/usr/bin/cuda-checkpoint'
MODEL = ROOT / 'linux-disk-model/hf'
# Untimed creation stays on this lane's network volume. The shared timing
# disk is read-only; a following job stages this dump into its one raw file.
IMAGES = RUN / 'checkpoint'


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO / 'serve/multi' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


http = module('activation_http', 'activation-http.py')


class CaptureComplete(Exception):
    pass


def tool(command, stage, name, environment):
    stage.mkdir(exist_ok=True)
    with (stage / (name + '-console.log')).open('wb') as log:
        begin = time.perf_counter_ns()
        result = subprocess.run(list(map(str, command)), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, env=environment, timeout=360)
    elapsed = time.perf_counter_ns() - begin
    if result.returncode:
        raise RuntimeError(f'{name} exited {result.returncode}; inspect {stage}')
    return elapsed


def reap(pid):
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            waited, _ = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
                return
        except ChildProcessError:
            if not Path(f'/proc/{pid}').exists():
                return
        time.sleep(.02)
    raise RuntimeError('Restored namespace did not exit: ' + str(pid))


def control():
    from transformers import AutoTokenizer
    assert os.getpid() == 1 and Path('/run/busybox').exists(), 'CRIU needs switch_root, not chroot'
    RUN.mkdir(exist_ok=True)
    http.RUN = RUN
    Path('/proc/sys/kernel/io_uring_disabled').write_text('2\n')
    environment = dict(os.environ, PATH=f'{ROOT}/toolchain/usr/sbin:{ROOT}/toolchain/usr/bin:{TOOLS}/root/usr/bin:' + os.environ['PATH'],
                       XTABLES_LIBDIR=str(ROOT / 'toolchain/usr/lib/x86_64-linux-gnu/xtables'),
                       LD_LIBRARY_PATH=f'{ROOT}/toolchain/usr/lib/x86_64-linux-gnu:{TOOLS}/root/usr/lib/x86_64-linux-gnu:' + os.environ.get('LD_LIBRARY_PATH', ''))
    with (RUN / 'modules.log').open('wb') as log:
        for name in ('unix_diag', 'tcp_diag', 'udp_diag', 'netlink_diag', 'af_packet_diag',
                     'ip_tables', 'iptable_filter', 'iptable_raw', 'xt_tcpudp', 'xt_mark', 'nf_tables', 'nft_compat'):
            subprocess.run([str(TOOLS / 'root/usr/bin/modprobe'), name], env=environment,
                           stdout=log, stderr=subprocess.STDOUT, timeout=20)
    hooks = RUN / 'hooks'
    hooks.mkdir(exist_ok=True)
    a_model = ROOT / 'models/smollm2-135m'
    def prompt(model, index):
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        ids = tokenizer.encode((f'Example {index}: ' + 'Explain a practical scientific observation in plain language. ' * 100), add_special_tokens=False)[:128]
        text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        assert len(tokenizer.encode(text, add_special_tokens=False)) == 128
        return text
    a_text = prompt(a_model, 0)
    texts = [prompt(MODEL, i + 1) for i in range(3)]
    rows = []
    a = namespace = None
    target = restored = None
    image_bytes = None
    error_details = None
    capture_complete = False
    stage_name = 'active A'
    try:
        a, _, _, _ = http.launch('active-a', a_model, 8301, hooks)
        a_reference = http.token(8301, a_text, time.perf_counter_ns())
        http.request(8301, '/release_memory_occupation', {})
        capture = RUN / 'capture'
        capture.mkdir(exist_ok=True)
        # Private IPC tmpfs mounts and stdio opened inside B's mount namespace
        # follow the already-qualified public production checkpoint controller.
        command = ['setsid', '--', str(CHECKPOINT), '--launch-job', sys.executable,
                   '-m', 'sglang.launch_server', '--model-path', str(MODEL),
                   '--served-model-name', 'perf', '--host', '127.0.0.1', '--port', '8300',
                   '--dtype', 'bfloat16', '--context-length', '8192',
                   '--mem-fraction-static', '.85', '--max-running-requests', '128',
                   '--max-total-tokens', '65536', '--chunked-prefill-size', '8192',
                   '--attention-backend', 'triton', '--cuda-graph-bs-decode', '1',
                   '--cuda-graph-backend-prefill', 'disabled', '--skip-server-warmup']
        setup = []
        for point, options in (('/dev/shm', 'size=4G,mode=1777'), ('/tmp', 'mode=1777')):
            setup += [['/run/busybox', 'umount', point], ['/run/busybox', 'mount', '-t', 'tmpfs', '-o', options, 'tmpfs', point]]
        inner = ' && '.join(shlex.join(c) for c in setup) + ' && exec ' + shlex.join(command)
        inner += ' </dev/null >' + shlex.quote(str(capture / 'server.log')) + ' 2>&1'
        stage_name = 'original B in checkpoint namespace'
        with (capture / 'namespace.log').open('wb') as log:
            namespace = subprocess.Popen(['unshare', '--mount', '--pid', '--fork', '--mount-proc', '/bin/bash', '-c', inner],
                                         env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 420
        while True:
            assert namespace.poll() is None, 'Original B namespace exited; inspect capture logs'
            try:
                http.request(8300, '/model_info')
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.02)
        references = []
        for text in texts:
            http.request(8300, '/flush_cache?timeout=30', {})
            references.append(http.token(8300, text, time.perf_counter_ns()))
        http.request(8300, '/flush_cache?timeout=30', {})
        children = Path(f'/proc/{namespace.pid}/task/{namespace.pid}/children').read_text().split()
        assert len(children) == 1, children
        target = int(children[0])
        assert next(line for line in Path(f'/proc/{target}/status').read_text().splitlines() if line.startswith('NSpid:')).split()[-1] == '1'
        IMAGES.mkdir(exist_ok=False)
        common = ['-L', PLUGINS, '-D', IMAGES, '-v4', '--shell-job', '--tcp-established',
                  '--link-remap', '--file-locks', '--manage-cgroups=ignore',
                  '--external', 'mnt[]:sm', '--ghost-limit', str(64 << 20)]
        mounts = ['--external', 'mnt[/]:perfroot', '--external', 'mnt[/workspaces]:workspace',
                  '--external', f'mnt[{ROOT}/linux-disk-model]:disktier']
        stage_name = 'public CRIU/CUDA dump'
        dump_ns = tool([CRIU, 'dump', *common, *mounts, '-W', capture, '-t', target, '-o', 'dump.log'], capture, 'dump', environment)
        namespace.wait(timeout=30)
        namespace = None
        target = None
        assert (IMAGES / 'inventory.img').exists()
        image_bytes = sum(p.stat().st_size for p in IMAGES.iterdir() if p.is_file())
        print('MULTI_CRIU_CAPTURE', json.dumps(dict(image_bytes=image_bytes, untimed_dump_ns=dump_ns)), flush=True)
        (RUN / 'original-worker.json').write_text(json.dumps(dict(texts=texts, references=references, a_text=a_text, a_reference=a_reference), indent=2))
        raise CaptureComplete()
        for repeat, (text, reference) in enumerate(zip(texts, references)):
            stage = RUN / f'restore-{repeat}'
            stage.mkdir(exist_ok=True)
            rootfs = stage / 'rootfs'
            rootfs.mkdir(exist_ok=True)
            tool(['/run/busybox', 'mount', '--bind', '/', rootfs], stage, 'rootfs', environment)
            restore_mounts = ['--external', f'mnt[perfroot]:{rootfs}', '--external', 'mnt[workspace]:/workspaces',
                              '--external', f'mnt[disktier]:{ROOT}/linux-disk-model']
            http.request(8301, '/resume_memory_occupation', {})
            resident_a = http.token(8301, a_text, time.perf_counter_ns())
            assert (resident_a['ids'], resident_a['text']) == (a_reference['ids'], a_reference['text'])
            for path in IMAGES.iterdir():
                if path.is_file():
                    with path.open('rb') as file:
                        os.fsync(file.fileno())
                        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            before = http.disk_bytes()
            begin = time.perf_counter_ns()
            http.request(8301, '/release_memory_occupation', {})
            parked = time.perf_counter_ns()
            stage_name = f'public CRIU/CUDA restore {repeat}'
            restore_ns = tool([CRIU, 'restore', *common, *restore_mounts, '-W', stage,
                               '--mntns-compat-mode', '--root', rootfs, '--restore-detached',
                               '--pidfile', stage / 'restored.pid', '-o', 'restore.log'], stage, 'restore', environment)
            restored = int((stage / 'restored.pid').read_text())
            ready = time.perf_counter_ns()
            output = http.token(8300, text, begin)
            exact = (output['ids'], output['text']) == (reference['ids'], reference['text'])
            row = dict(repeat=repeat, total_ns=output['ttft_ns'], park_a_ns=parked-begin,
                       public_restore_ns=restore_ns, request_to_first_ns=output['ttft_ns']-(ready-begin),
                       disk_bytes=http.disk_bytes()-before, exact=exact, prompt_tokens=128, output_tokens=1)
            rows.append(row)
            print('MULTI_CRIU_ACTIVATE', json.dumps(row), flush=True)
            assert exact, row
            reap(restored)
            restored = None
            subprocess.run(['/run/busybox', 'umount', str(rootfs)], check=True)
        http.request(8301, '/resume_memory_occupation', {})
        final_a = http.token(8301, a_text, time.perf_counter_ns())
        assert (final_a['ids'], final_a['text']) == (a_reference['ids'], a_reference['text'])
    except CaptureComplete:
        capture_complete = True
        stage_name = 'untimed public dump complete; local read-only restore staging next'
    except BaseException as error:
        error_details = repr(error)
        traceback.print_exc()
    finally:
        reap(restored)
        if target is not None:
            try:
                os.kill(target, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if namespace is not None:
            namespace.wait(timeout=30)
        http.stop(a)
        result = dict(passed=capture_complete, diagnostic=True, preparation_only=True,
                      stage=stage_name, error=error_details, checkpoint_image_bytes=image_bytes,
                      boundary='Untimed CUDA/CRIU checkpoint preparation only: shared launcher small guest, 8 pinned vCPUs, 32GiB, tap/vhost, same read-only virtio timing disk. Smol A served, then parked, Qwen B served three exact original-worker 128/1 text HTTP/SSE loopback requests before dump. Context8192 .85 fraction max128. Checkpoint output on /workspaces/multi is untimed; no disk activation or throughput number. A following job stages the completed dump into one local raw file for already-running-guest restore.', rows=rows)
        (RUN / 'result.json').write_text(json.dumps(result, indent=2))
        print('MULTI_CRIU_RESULT', json.dumps(result), flush=True)
        subprocess.run(['/run/busybox', 'poweroff', '-f'], check=False)


def main():
    disk = module('linux_disk', 'linux-disk.py')
    disk.RUN = RUN
    try:
        assert not IMAGES.exists(), 'Inspect/remove only this lane incomplete dump before recapture'
        disk.prepare()
        init = RUN / 'init-root/init'
        script = init.read_text()
        import lzma
        for name in ('failover', 'net_failover', 'virtio_net'):
            original = next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob(name + '.ko.xz'))
            (init.parent / (name + '.ko')).write_bytes(lzma.decompress(original.read_bytes()))
        script = script.replace('ip link set lo up', 'ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2')
        script = '\n'.join(line for line in script.splitlines() if 'perflocal /sysroot/tmp/modelos-perf' not in line) + '\n'
        old = 'chroot /sysroot /bin/bash /workspaces/multi/job.sh'
        assert script.count(old) == 1
        script = script.replace(old, 'cp /bin/busybox /sysroot/run/busybox\nexec /bin/busybox switch_root /sysroot /bin/bash /workspaces/multi/job.sh')
        init.write_text(script)
        with (RUN / 'init.cpio.gz').open('wb') as output:
            subprocess.run(['bash', '-o', 'pipefail', '-c', 'find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1'], cwd=init.parent, stdout=output, check=True)
        pair = disk.load()
        source = inspect.getsource(pair.guest)
        source = source.replace("'-smp', '4', '-m', '24576'", "'-smp', '8', '-m', '32768'")
        source = source.replace("str(ROOT / 'init.cpio.gz')", "str(RUN / 'init.cpio.gz')")
        anchor = "    for device in ('0000:02:00.0'"
        assert source.count(anchor) == 1
        source = source.replace(anchor, "    command += ['-drive', f'if=none,id=model,format=raw,cache=none,aio=threads,file={DISK}', '-device', 'virtio-blk-pci,drive=model']\n" + anchor)
        # PID1 powers off directly, so the ordinary init shell cannot print this marker.
        source = source.replace("'PERF_JOB_EXIT=0'", "'MULTI_CRIU_RESULT '")
        spec = importlib.util.spec_from_file_location('shared_eval_guest', REPO / 'serve/eval/guest.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        globals()['launcher'] = launcher
        old = "    with (RUN / 'boot.log').open('wb') as log:\n        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=1650, check=True)"
        new = """    with launcher.launch(command, RUN / 'guest', profile='small', timing_disk=DISK, lock_held=True) as vm:
        boot = vm.run_dir / 'eval-boot.log'
        link = RUN / 'boot.log'
        link.unlink(missing_ok=True)
        link.symlink_to(boot)
        deadline = time.monotonic() + 120
        while 'PERF_DRIVER_READY' not in boot.read_text(errors='replace'):
            assert vm.poll() is None, 'Shared guest exited before driver readiness'
            assert time.monotonic() < deadline, 'Shared guest driver readiness timeout'
            time.sleep(.1)
        vm.verify()
        code = vm.wait(timeout=1500)
        assert code == 0, 'Shared guest QEMU failed'
"""
        assert source.count(old) == 1
        source = source.replace(old, new)
        exec(source, globals())
        guest()
    finally:
        DISK.unlink(missing_ok=True)
        vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor != '0x10de':
            raise RuntimeError('STOP GPU vendor ' + vendor)
        boot = RUN / 'boot.log'
        if boot.exists():
            text = boot.read_text(errors='replace')
            if 'Xid (' in text or 'Graphics Exception:' in text:
                module('disk_activate', 'disk-activate.py').health()


if __name__ == '__main__':
    control() if '--guest' in sys.argv else main()
