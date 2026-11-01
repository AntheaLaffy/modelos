#!/usr/bin/env python3
"""GPU-owner entry points. Never invoked by the CPU all suite."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import traceback
from zoneinfo import ZoneInfo

repo = Path(__file__).resolve().parents[1]
suite = sys.argv[1]
assert suite in ('vfio', 'reference', 'l1', 'l2', 'k')
assert os.environ.get('CODER_WORKSPACE_NAME') == 'modelos-vfio', 'Run only in yunwei356/modelos-vfio'
date = dt.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d')
run = date+'-'+dt.datetime.now(dt.timezone.utc).strftime('%H%M%SZ')+'-gpu-'+suite
folder = repo/'docs/test-results'/run
folder.mkdir(parents=True)
report = dict(suite='gpu-'+suite, status='pending',
              commit=sp.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
code = 2
devices = ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2')
def enumerate_devices():
    result = {}
    for name in devices:
        path = Path('/sys/bus/pci/devices')/name
        assert (path/'iommu_group').exists(), ('missing IOMMU group', name)
        result[name] = dict(vendor=(path/'vendor').read_text().strip(),
                            device=(path/'device').read_text().strip(),
                            driver=(path/'driver').resolve().name,
                            iommu_group=(path/'iommu_group').resolve().name)
    return result
try:
    os.chdir(repo)
    with Path('/workspaces/gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').exists(), 'GPU stop marker exists'
        report['before'] = enumerate_devices()
        assert all(v['driver'] == 'vfio-pci' for v in report['before'].values())
        assert report['before'][devices[0]]['vendor'] == '0x10de'
        try:
            if suite == 'vfio':
                report.update(status='pass', scope='Host VFIO/IOMMU enumeration only; guest execution is gpu-reference')
                code = 0
            else:
                command = sys.argv[2:]
                if command[:1] == ['--']:
                    command = command[1:]
                if suite == 'reference':
                    command = ['bash', '-c', 'serve/gpu/prepare-reference.sh && python3 serve/gpu/run-reference.py']
                if not command:
                    report['reason'] = 'Lane executable not yet supplied. Pass -- <owning-lane acceptance command>; no result inferred.'
                else:
                    acceptance = folder/'lane-result.json'
                    env = {**os.environ, 'JOBS': '4', 'PATH': str(repo/'tests/bin')+':'+os.environ['PATH'],
                           'MODELOS_TEST_RESULT': str(acceptance)}
                    report['command'] = command
                    with (folder/'command.log').open('w') as log:
                        exit_code = sp.call(command, env=env, stdout=log, stderr=sp.STDOUT)
                    report['command_exit'] = exit_code
                    assert exit_code == 0, 'lane command failed'
                    if suite == 'reference':
                        lane = json.loads((repo/'docs/gpu-serve/reference-result.json').read_text())
                        assert lane['pass'] and lane['compute_pass'] and lane['qemu_exit'] == 0
                        assert not lane['needs_host_reboot']
                        report['acceptance'] = lane
                        report['resource_override'] = 'tests/bin QEMU adapter caps the stock 8-GiB recipe to 4096 MiB / 4 vCPUs; actual argv in command.log'
                    else:
                        lane = json.loads(acceptance.read_text())
                        assert lane['pass'] is True and lane['suite'] == 'gpu-'+suite
                        assert lane['evidence'], 'lane must link raw fresh-run evidence and its defined acceptance checks'
                        report['acceptance'] = lane
                    report['status'], code = 'pass', 0
        finally:
            report['after'] = enumerate_devices()
            if report['after'][devices[0]]['vendor'] == '0xffff':
                Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text(
                    'GPU vendor is 0xffff after test; stop GPU work and request operator recovery.\n')
                raise AssertionError('STOP: GPU requires operator recovery')
except Exception as exc:
    report.update(status='fail', error=str(exc), traceback=traceback.format_exc())
    code = 1
finally:
    text = json.dumps(report, indent=2)+'\n'
    (folder/'result.json').write_text(text)
    (folder.parent/f'{date}-gpu-{suite}.json').write_text(text)
    (folder/'summary.md').write_text(f'# GPU {suite}: {report["status"]}\n\nSee result.json and command.log.\n')
    print(text)
raise SystemExit(code)
