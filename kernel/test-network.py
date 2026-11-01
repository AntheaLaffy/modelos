#!/usr/bin/env python3
"""Bounded CPU serving regression in one private VM; no GPU or host changes.

Reuses the serve owner's boot/client implementations unchanged except output
paths. Reads its model/reference; writes only the caller's new run directory.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build', type=Path, required=True)
parser.add_argument('--run-dir', type=Path, required=True)
parser.add_argument('--timeout', type=int, default=2400)
a = parser.parse_args()
repo = Path(__file__).resolve().parents[1]
build, run = a.build.resolve(), a.run_dir.resolve()
assert (build / 'vmlinux').is_file() and (build / 'arch/x86/boot/bzImage').is_file()
run.mkdir(parents=True, exist_ok=False)
vm = run / 'vm'
console = run / 'console'
client_root = run / 'client-root'
(vm).mkdir()
console.mkdir()
(client_root / 'docs/minimal-serve').mkdir(parents=True)
(vm / 'kernel').symlink_to(build, target_is_directory=True)
reference = repo / 'docs/minimal-serve/reference.json'
shutil.copyfile(reference, client_root / 'docs/minimal-serve/reference.json')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()

def remap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)

boot_source = repo / 'serve/boot.py'
client_source = repo / 'serve/client.py'
boot = remap(boot_source.read_text(), "Path('/workspaces/build/serve')", f'Path({str(vm)!r})')
boot = remap(boot, "Path('/workspaces/logs/serve')", f'Path({str(console)!r})')
# Keep the existing no-initrd assertion and enforce this lane's resource scope.
boot = remap(boot, "assert '-initrd' not in args", """assert '-initrd' not in args
assert args[args.index('-m') + 1] == '4096'
assert args[args.index('-smp') + 1] == '4'
assert 'restrict=on,hostfwd=tcp:127.0.0.1:' in ' '.join(args)
for i, value in enumerate(args[:-1]):
    if value == '-device':
        assert args[i + 1].startswith(('loader,', 'virtio-net-pci,'))""")
client = remap(client_source.read_text(), "Path('/workspaces/repository')", f'Path({str(client_root)!r})')


(run / 'boot.py').write_text(boot)
(run / 'client.py').write_text(client)
# Git authentication belongs to publication, not model-test subprocesses.
env = {k: v for k, v in os.environ.items()
       if not k.startswith('GIT_CONFIG') and k not in ('GH_TOKEN', 'GITHUB_TOKEN')}
env.update(SERVE_BUILD=str(vm), SERVE_KERNEL=str(build),
           SERVE_BOOT_LOG=str(console / 'boot.log'),
           SERVE_RESULTS=str(client_root / 'docs/minimal-serve/results.json'),
           CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
           TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
meta = dict(classification='temporary CPU evaluation', workspace='modelos-dev on lab',
            model='Qwen3-0.6B', revision=json.loads(reference.read_text())['revision'],
            build=str(build), timeout_seconds=a.timeout, cpus=4, ram_MiB=4096,
            gpu=False, authentication='custom protocol has no authentication; Pod loopback only',
            cleanup_owner='trim lane test runner, finally block',
            stop_command=f'SERVE_BUILD={vm} {sys.executable} -B {run / "client.py"} --stop',
            sha256={str(p): digest(p) for p in [boot_source, client_source, reference,
                    build / '.config', build / 'vmlinux', build / 'arch/x86/boot/bzImage',
                    Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')]})
(run / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
subprocess.run([sys.executable, str(repo / 'kernel/audit-entry.py'), str(build / 'vmlinux')],
               check=True, stdout=(run / 'entry-audit.json').open('w'), env=env)
measured = subprocess.check_output([sys.executable, str(repo / 'kernel/measure.py'), build.name],
                                   env={**env, 'BUILD_ROOT': str(build.parent)}, text=True)
(run / 'symbol-audit.json').write_text(measured)
assert not any(json.loads(measured)['families'].values()), 'forbidden linked symbols'
with (build.parent / 'modelos-vm.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    boot_process = subprocess.Popen([sys.executable, '-B', str(run / 'boot.py')],
                                   stdout=(run / 'boot-runner.log').open('w'),
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True)
    client_code = None
    stop_code = None
    try:
        with (run / 'client.log').open('w') as log:
            client_code = subprocess.run([sys.executable, '-B', str(run / 'client.py'), '--test'],
                                         stdout=log, stderr=subprocess.STDOUT,
                                         timeout=a.timeout, env=env).returncode
    except Exception as exc:
        meta['error'] = repr(exc)
    finally:
        try:
            if (vm / 'vm.json').exists():
                stop = subprocess.run([sys.executable, '-B', str(run / 'client.py'), '--stop'],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      timeout=25, env=env)
                stop_code = stop.returncode
                (run / 'stop.log').write_text(stop.stdout.decode(errors='replace'))
        except Exception as exc:
            meta['stop_error'] = repr(exc)
        try:
            qemu_exit = boot_process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            # Only this runner's new session: never signal another lane's VM.
            os.killpg(boot_process.pid, signal.SIGTERM)
            try:
                qemu_exit = boot_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(boot_process.pid, signal.SIGKILL)
                qemu_exit = boot_process.wait(timeout=10)
        meta.update(client_exit=client_code, qmp_stop_exit=stop_code, qemu_exit=qemu_exit)
        result = client_root / 'docs/minimal-serve/results.json'
        if result.exists():
            shutil.copyfile(result, run / 'results.json')
        meta['pass'] = (client_code == stop_code == qemu_exit == 0 and result.exists()
                        and json.loads(result.read_text()).get('pass') is True)
        (run / 'result.json').write_text(json.dumps(meta, indent=2) + '\n')
        print(json.dumps(meta), flush=True)
sys.exit(0 if meta['pass'] else 1)
