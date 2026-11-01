#!/usr/bin/env python3
"""GPU-lane suites. CPU all never imports or runs this module."""
import collections
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess as sp
import sys
import traceback
from zoneinfo import ZoneInfo

repo = Path(__file__).resolve().parents[1]
suite = {'k': 'k1'}.get(sys.argv[1], sys.argv[1])
assert suite in ('vfio', 'reference', 'l1', 'l2', 'k1')
assert os.environ.get('CODER_WORKSPACE_NAME') == 'modelos-vfio', 'GPU owners run only in yunwei356/modelos-vfio'
date = dt.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d')
run = date+'-'+dt.datetime.now(dt.timezone.utc).strftime('%H%M%SZ')+'-gpu-'+suite+'-'+str(os.getpid())
folder = repo/'docs/test-results'/run
folder.mkdir(parents=True)
report = dict(suite='gpu-'+suite, run=run, status='pending',
              commit=sp.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
devices = ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2')
marker = Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')
code = 2
command = sys.argv[2:]
if command[:1] == ['--']:
    command = command[1:]

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def enumerate_host():
    out = {}
    for name in devices:
        p = Path('/sys/bus/pci/devices')/name
        assert (p/'iommu_group').exists(), ('no IOMMU group', name)
        out[name] = {key: (p/key).read_text().strip() for key in ('vendor', 'device', 'class')}
        out[name].update(driver=(p/'driver').resolve().name, iommu_group=(p/'iommu_group').resolve().name)
    return out

def execute(args, name, env=None):
    report.setdefault('commands', []).append(args)
    with (folder/name).open('w') as log:
        result = sp.run(args, env=env, stdout=log, stderr=sp.STDOUT)
    assert result.returncode == 0, (name, result.returncode)

def preserve(path):
    path = Path(path)
    target = folder/path.name
    if path.resolve() != target.resolve():
        shutil.copy2(path, target)

def vfio_guest():
    # A stock guest with init proves PCI assignment, not the ModelOS boundary.
    build = Path('/workspaces/build/tests')/run
    root = build/'root'
    for name in ('bin', 'dev', 'proc', 'sys'):
        (root/name).mkdir(parents=True, exist_ok=True)
    shutil.copy2('/bin/busybox', root/'bin/busybox')
    for name in ('sh', 'mount', 'cat', 'poweroff'):
        (root/'bin'/name).symlink_to('busybox')
    os.mknod(root/'dev/console', stat.S_IFCHR | 0o600, os.makedev(5, 1))
    shutil.copy2(repo/'tests/gpu-vfio-init.sh', root/'init')
    (root/'init').chmod(0o755)
    entries = b'\0'.join(str(p.relative_to(root)).encode() for p in root.rglob('*'))+b'\0'
    archive = sp.run(['cpio', '--null', '-o', '-H', 'newc'], cwd=root, input=entries,
                     stdout=sp.PIPE, stderr=sp.PIPE, check=True).stdout
    initrd = build/'init.cpio.gz'
    with gzip.open(initrd, 'wb') as f:
        f.write(archive)
    kernel = Path('/boot/vmlinuz-6.12.113+deb13-amd64')
    args = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
            '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '4096',
            '-nographic', '-no-reboot', '-monitor', 'none', '-net', 'none',
            '-kernel', str(kernel), '-initrd', str(initrd), '-append', 'console=ttyS0 panic=-1']
    for device in devices:
        args += ['-device', 'vfio-pci,host='+device]
    report['command'] = args
    report['kernel_sha256'], report['initrd_sha256'] = sha(kernel), sha(initrd)
    with (folder/'guest-console.log').open('w') as log:
        result = sp.run(args, stdout=log, stderr=sp.STDOUT, timeout=180)
    report['qemu_exit'] = result.returncode
    text = (folder/'guest-console.log').read_text(errors='replace')
    actual = collections.Counter(tuple(line.split()[1:]) for line in text.splitlines() if line.startswith('TEST_GUEST_PCI '))
    expected = collections.Counter(tuple(v[k] for k in ('vendor', 'device', 'class')) for v in report['before'].values())
    assert not (expected-actual), (expected, actual)
    assert result.returncode == 0 and 'TEST_GUEST_ENUM_DONE' in text and 'Kernel panic' not in text
    report['guest_devices'] = [list(key)+[count] for key, count in actual.items()]
    report['scope'] = 'Assigned identities observed inside a fresh stock guest; no GPU initialization/compute claim'

def reference():
    execute(['bash', 'serve/gpu/prepare-reference.sh'], 'prepare.log')
    execute(['python3', 'serve/gpu/run-reference.py'], 'command.log')
    path = repo/'docs/gpu-serve/reference-result.json'
    lane = json.loads(path.read_text())
    assert lane['pass'] and lane['compute_pass'] and lane['qemu_exit'] == 0 and not lane['needs_host_reboot']
    preserve(path); preserve(repo/'docs/gpu-serve/reference-boot.log')
    report['acceptance'] = lane

def l1():
    env = {**os.environ, 'JOBS': '4', 'L1_QWEN': '1', 'L1_TCP': '0', 'L1_LAUNCH': '',
           'L1_GATE': 'qwen', 'L1_UEFI': '1', 'L1_RUN_TAG': run}
    result = repo/'docs/gpu-serve'/('l1-qwen-'+run+'-result.json')
    console = repo/'docs/gpu-serve'/('l1-qwen-'+run+'.log')
    assert not result.exists() and not console.exists(), 'L1 run artifacts must be fresh'
    env.setdefault('L1_KERNEL_BUILD', '/workspaces/build/gpu-serve/modelos-l1-efi')
    env.setdefault('L1_TIMEOUT', '1800')
    # The GPU owners' existing model uses RAM above 4 GiB. The lab's CPU
    # guest bound does not authorize silently relocating their model image.
    execute(['bash', 'serve/gpu-l1/prepare-qwen.sh'], 'prepare.log', env)
    execute(['bash', 'serve/gpu-l1/build-modelos.sh'], 'build.log', env)
    execute(['python3', 'serve/gpu-l1/probe-modelos.py'], 'probe.log', env)
    shutil.copy2(Path(env['L1_KERNEL_BUILD'])/'.config', '/workspaces/logs/gpu-serve/qwen-kernel.config')
    shutil.copy2('/workspaces/build/gpu-serve/qwen/image.json', '/workspaces/logs/gpu-serve/qwen-compiled-image.json')
    execute(['python3', 'serve/gpu-l1/analyze-qwen.py', '--result', str(result), '--log', str(console),
             '--output', str(folder/'checked.json')], 'analyze.log', env)
    checked = json.loads((folder/'checked.json').read_text())
    golden = json.loads((repo/'docs/minimal-serve/reference.json').read_text())
    assert checked['pass'] and len(checked['cases']) == len(golden['cases']) == 5
    for case, ref in zip(checked['cases'], golden['cases']):
        assert len(case['output_ids']) == 64 and case['output_ids'] == ref['output_ids']
    preserve(result); preserve(console)
    report['acceptance'] = checked
    report['scope'] = 'Sequential persistent decode 5x64 only; GPU concurrency/cancel and C1/C2/C3 are separate'

def k1():
    # Reuse published defaults; ambient request experiments must not alter this suite.
    env = {key: value for key, value in os.environ.items() if not key.startswith('KEXEC_')}
    env['JOBS'] = '4'
    for script in ('build-gpu.sh', 'build-producer.sh', 'pack-gpu.sh'):
        execute(['bash', 'serve/gpu-kexec/'+script], script+'.log', env)
    execute(['python3', 'kernel/audit-entry.py', '/workspaces/kexec/build-gpu/vmlinux'], 'entry-audit.log')
    base = Path('/workspaces/kexec')
    config = (base/'build-gpu/.config').read_text().splitlines()
    assert 'CONFIG_MODELOS_KERNEL_ONLY=y' in config
    for option in ('BLK_DEV_INITRD', 'BINFMT_ELF', 'BINFMT_SCRIPT', 'BINFMT_MISC', 'IA32_EMULATION', 'X86_X32_ABI'):
        assert all(f'CONFIG_{option}={value}' not in config for value in ('y', 'm')), option
    previous = set(base.glob('k1-*'))
    execute(['python3', 'serve/gpu-kexec/run-gpu.py', 'k1'], 'command.log', env)
    lane = json.loads((base/'k1-latest.json').read_text())
    fresh = Path(lane['run'])
    assert fresh.parent == base and fresh not in previous
    assert lane['pass'] and lane['token_pass'] and lane['payload_pass']
    assert lane['qemu_exit'] == 0 and not lane['needs_host_reboot']
    assert lane['target_image_sha256'] == sha(base/'disk-files/target')
    ref = json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases'][0]['output_ids'][0]
    assert lane['actual_token'] == lane['reference_token'] == ref
    markers = lane['markers']
    begin, end = markers['KEXEC_EXEC_BEGIN'], markers['KEXEC_FIRST_TOKEN']
    assert 0 < begin < end and abs(lane['first_token_seconds']-(end-begin)) < 1e-6
    console = fresh/'boot.log'
    text = console.read_text(errors='replace')
    for marker in ('KEXEC_EXEC_BEGIN', 'KEXEC_PAYLOAD_PASS', 'L1_QWEN_PERSISTENT_SUBMIT',
                   'KEXEC_QWEN_PASS matched=1 cpl=0 mm=none', 'L1_RM_FREE status=0x00000000'):
        assert marker in text, marker
    assert 'L1_QWEN_FINISH status=0x0 release=1 matched=1' in text
    assert f'KEXEC_FIRST_TOKEN token={ref} expected={ref} cpl=0 mm=none' in text
    shutil.copy2(fresh/'result.json', folder/'k1-owner-result.json')
    for path in (console, base/'payload-files.json', base/'build-gpu/.config'):
        preserve(path)
    report.update(acceptance=lane, console_sha256=sha(console),
                  kexec_to_first_checked_token_seconds=end-begin,
                  timing='K-lane host monotonic marker observations, 100ms polling; relative seconds retained without fabricating absolute nanoseconds',
                  scope='Normal-release K1 retained weights/cubin and checked GPU first token; no prefix/KV continuity or K2 adoption claim')


def owner_replay():
    path = folder/'lane-result.json'
    execute(command, 'command.log', {**os.environ, 'MODELOS_TEST_RESULT': str(path), 'MODELOS_TEST_RUN_ID': run, 'JOBS': '4'})
    lane = json.loads(path.read_text())
    assert lane['suite'] == 'gpu-'+suite and lane['run_id'] == run and lane['pass'] is True
    console = Path(lane['console'])
    assert console.exists() and sha(console) == lane['console_sha256']
    preserve(console)
    assert lane['fresh_guest'] is True and lane['qemu_exit'] == 0
    if suite == 'l2':
        assert lane['rm_present'] is False and lane['gpu_written'] is True
        assert lane['gpu_output'] and lane['gpu_output'] == lane['expected_output']
        report['scope'] = 'RM-free replay result; recording or full-driver cubin success cannot pass'
    else:
        assert all(lane[key] is True for key in ('kexec_performed', 'kernel_only_after', 'no_userspace_after'))
        assert lane['gpu_written'] is True and isinstance(lane['gpu_completion'], int) and lane['gpu_completion'] > 0
        assert sha(lane['gpu_image']) == lane['gpu_image_sha256']
        assert lane['clock'] == 'host_monotonic_ns'
        begin, end = lane['host_kexec_begin_ns'], lane['host_first_checked_token_ns']
        assert isinstance(begin, int) and isinstance(end, int) and 0 < begin < end
        refs = json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
        assert 0 <= lane['reference_case'] < len(refs)
        assert lane['first_token_id'] == refs[lane['reference_case']]['output_ids'][0]
        text = console.read_text(errors='replace')
        assert 'KEXEC_EXEC_BEGIN' in text and 'cpl=0' in text and 'mm=none' in text
        report['kexec_to_first_checked_token_ns'] = end-begin
        report['c2_state_evidence'] = lane.get('retained_state', 'not demonstrated: first token alone does not prove retained weights/KV/context')
    report['acceptance'] = lane

try:
    os.chdir(repo)
    if suite == 'l2' and not command:
        report['reason'] = 'No complete owner replay/first-token entrypoint supplied; recording and stock RAM handover are insufficient. Use -- <owner-command>.'
    else:
        with Path('/workspaces/gpu.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert not marker.exists(), 'GPU stop marker exists; operator recovery required'
            report['before'] = enumerate_host()
            assert all(v['driver'] == 'vfio-pci' for v in report['before'].values())
            assert report['before'][devices[0]]['vendor'] == '0x10de'
            try:
                {'vfio': vfio_guest, 'reference': reference, 'l1': l1,
                 'l2': owner_replay, 'k1': owner_replay if command else k1}[suite]()
                report['status'], code = 'pass', 0
            finally:
                report['after'] = enumerate_host()
                if report['after'][devices[0]]['vendor'] == '0xffff':
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text('GPU vendor is 0xffff after test; stop GPU work and request operator recovery.\n')
                assert report['after'] == report['before'], 'STOP: device identity/driver changed; no further GPU work'
except Exception as exc:
    report.update(status='fail', error=str(exc), traceback=traceback.format_exc(), owning_lane='gpu-'+suite)
    code = 1
finally:
    text = json.dumps(report, indent=2)+'\n'
    (folder/'result.json').write_text(text)
    (folder.parent/f'{date}-gpu-{suite}.json').write_text(text)
    summary = f'# GPU {suite}: {report["status"]}\n\nSee result.json and command/console logs.\n'
    (folder/'summary.md').write_text(summary)
    (folder.parent/f'{date}-gpu-{suite}.md').write_text(summary)
    print(text)
raise SystemExit(code)
