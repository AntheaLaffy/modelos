#!/usr/bin/env python3
"""Run owner-provided CPU scripts in a disposable, clean /workspaces view."""
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time
import traceback
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO/'docs/test-results/evidence'
PYTHON = '/workspaces/venvs/serve/bin/python'
RESULTS = {}


def command(args, log, **kwargs):
    print('+ ' + ' '.join(map(str, args)), flush=True)
    with (EVIDENCE/log).open('w') as output:
        result = sp.run(list(map(str, args)), stdout=output, stderr=sp.STDOUT, **kwargs)
    if result.returncode:
        raise RuntimeError(f'{log}: command exited {result.returncode}; see evidence')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def image_checks(build, limit):
    config = (build/'.config').read_text()
    assert 'CONFIG_MODELOS_KERNEL_ONLY=y' in config
    for option in ('BLK_DEV_INITRD', 'BINFMT_ELF', 'BINFMT_SCRIPT', 'IA32_EMULATION', 'X86_X32_ABI'):
        assert f'CONFIG_{option}=y' not in config, option
    image = build/'arch/x86/boot/bzImage'
    record = dict(bzImage_bytes=image.stat().st_size, bzImage_limit=limit,
                  image_sha256=sha(image), config_sha256=sha(build/'.config'),
                  vmlinux_bytes=(build/'vmlinux').stat().st_size,
                  vmlinux_sha256=sha(build/'vmlinux'))
    audit_log = build.name+'-entry-audit.log'
    try:
        command(['python3', 'kernel/audit-entry.py', build/'vmlinux'], audit_log)
        record['entry_audit_pass'] = True
    except RuntimeError:
        record['entry_audit_pass'] = False
    record['entry_audit'] = json.JSONDecoder().raw_decode((EVIDENCE/audit_log).read_text())[0]
    record['size_pass'] = image.stat().st_size <= limit
    (EVIDENCE/(build.name+'-image.json')).write_text(json.dumps(record, indent=2)+'\n')
    assert record['size_pass'] and record['entry_audit_pass'], 'Image size/common entry audit failed; see '+build.name+'-image.json'
    return record


def unit():
    pinned = json.loads((REPO/'docs/minimal-serve/reference.json').read_text())
    assert Path('/workspaces/models/qwen3-0.6b/revision.txt').read_text().strip() == pinned['revision']
    command([PYTHON, 'serve/prepare_model.py'], 'unit-reference.log')
    fresh = json.loads((REPO/'docs/minimal-serve/reference.json').read_text())
    for key in ('revision', 'checkpoint_sha256', 'flat_sha256'):
        assert fresh[key] == pinned[key], key
    assert [(x['input_ids'], x['output_ids']) for x in fresh['cases']] == [
        (x['input_ids'], x['output_ids']) for x in pinned['cases']]
    assert fresh['smoke'] == pinned['smoke']
    shutil.copy2(REPO/'docs/minimal-serve/reference.json', EVIDENCE/'reference.json')
    command([PYTHON, 'tests/numerics.py'], 'unit-numerics.log')
    command([PYTHON, 'serve/check_host.py'], 'unit-host.log')
    shutil.copy2(REPO/'docs/minimal-serve/host-check.json', EVIDENCE/'host-check.json')
    return {'fresh_reference_matches_pin': True, 'layer_numerics': 'numerics.json',
            'host_greedy': 'host-check.json',
            'domain_lifecycle': 'covered by integration on the real kernel; no standalone host domain unit API'}


def kernel():
    command(['python3', 'tests/kernel_series.py'], 'kernel-series.log')
    profiles = {}
    for profile in ('modelos-trim-cpu', 'modelos-trim-cpu-rust'):
        # Continue to the second independent profile even if the first fails.
        try:
            command(['bash', 'kernel/build.sh', profile], profile+'-build.log',
                    env={**os.environ, 'LINUX_SRC': '/workspaces/src/linux-series'})
            build = Path('/workspaces/build')/profile
            record = image_checks(build, 708608)  # Historical + 10%, round up to 512 bytes.
            measure = 'current-rust-measure.json' if profile.endswith('-rust') else 'current-cpu-measure.json'
            latest = REPO/'docs/kernel-trim/net'/('final-rust-measure.json' if profile.endswith('-rust') else 'final-cpu-measure.json')
            measured = latest if latest.exists() else REPO/'docs/kernel-trim/trim'/measure
            historical = json.loads(measured.read_text())
            formatting = REPO/'docs/kernel-trim/format/vma/measurements.json'
            if formatting.exists():
                measured = formatting
                historical = json.loads(formatting.read_text())[profile]['after']
            events = REPO/'docs/kernel-trim/events/summary.json'
            if events.exists():
                measured = events
                historical = json.loads(events.read_text())['control'][profile]['after']
                record['trim_record_selector'] = 'control/'+profile+'/after'
            controls = REPO/'docs/kernel-trim/controls/summary.json'
            if controls.exists():
                measured = controls
                historical = json.loads(controls.read_text())['sysfs'][profile]['after']
                record['trim_record_selector'] = 'sysfs/'+profile+'/after'
            dispatch = REPO/'docs/kernel-trim/dispatch/summary.json'
            if dispatch.exists():
                measured = dispatch
                historical = json.loads(dispatch.read_text())['route'][profile]['after']
                record['trim_record_selector'] = 'route/'+profile+'/after'
            genl = REPO/'docs/kernel-trim/genl/summary.json'
            if genl.exists():
                measured = genl
                historical = json.loads(genl.read_text())['framework'][profile]['after']
                record['trim_record_selector'] = 'framework/'+profile+'/after'
            notifications = REPO/'docs/kernel-trim/notifications/summary.json'
            if notifications.exists():
                measured = notifications
                historical = json.loads(notifications.read_text())['thermal'][profile]['after']
                record['trim_record_selector'] = 'thermal/'+profile+'/after'
            record['trim_record_provenance'] = dict(record=str(measured.relative_to(REPO)), recorded_vmlinux_sha256=historical['sha256'],
                actual_matches=record['vmlinux_sha256'] == historical['sha256'],
                acceptance='Informational only: timestamps/compiler/build paths may change the hash')
            command(['bash', 'kernel/boot.sh', profile], profile+'-boot.log',
                    env={**os.environ, 'ACCEL': 'kvm', 'BOOT_TIMEOUT': '30'})
            boot = (EVIDENCE/(profile+'-boot.log')).read_text()
            for cpu in range(4):
                assert re.search(rf'MODELOS_BUSY cpu={cpu}\b[^\n]*cpl=0[^\n]*mm=none', boot), cpu
            assert 'VM_QMP_QUIT' in boot and 'MODELOS_READY workers=4' in boot
            assert '-initrd' not in boot.splitlines()[0]
            assert 'Kernel panic' not in boot and not re.search(r'Run /\S+ as init', boot)
            # The trim lane's real stop/return and 20-second worker checks.
            assert 'MODELOS_KTHREAD_EXIT result=37 expected=37' in boot, 'stop/return marker'
            for cpu in range(4):
                assert re.search(rf'MODELOS_BUSY cpu={cpu}\b[^\n]*elapsed_s=20\b', boot), ('20s worker', cpu)
            record['status'] = 'pass'
            profiles[profile] = record
        except Exception as exc:
            profiles[profile] = {'status': 'fail', 'error': str(exc), 'traceback': traceback.format_exc()}
    (EVIDENCE/'kernel-profiles.json').write_text(json.dumps(profiles, indent=2)+'\n')
    assert all(p['status'] == 'pass' for p in profiles.values()), profiles
    return profiles


def integration():
    assert RESULTS.get('unit', {}).get('status') == 'pass', 'fresh unit/reference prerequisite failed'
    command(['bash', 'serve/build.sh'], 'integration-build.log')
    return integration_acceptance()


def integration_acceptance():
    (REPO/'docs/minimal-serve/results.json').unlink(missing_ok=True)
    # A static product failure must not prevent independent runtime evidence.
    try:
        record = image_checks(Path('/workspaces/build/serve/kernel'), 1510503)  # historical + 10%
        record['static_status'] = 'pass'
    except Exception as exc:
        record = dict(static_status='fail', error=str(exc), traceback=traceback.format_exc())
    (EVIDENCE/'integration-static.json').write_text(json.dumps(record, indent=2)+'\n')
    controller = None
    with (EVIDENCE/'integration-controller.log').open('w') as log:
        try:
            controller = sp.Popen(['python3', 'serve/boot.py'], stdout=log, stderr=sp.STDOUT)
            # Wait for this new controller's VM record, never a previous VM.
            vm = Path('/workspaces/build/serve/vm.json')
            for _ in range(300):
                if vm.exists():
                    break
                assert controller.poll() is None, 'controller exited before VM record'
                time.sleep(0.1)
            assert vm.exists(), 'controller did not create VM record'
            command([PYTHON, 'serve/client.py', '--test'], 'integration-client.log')
        finally:
            try:
                if controller is not None and Path('/workspaces/build/serve/qmp.sock').exists():
                    command(['python3', 'serve/client.py', '--stop'], 'integration-stop.log')
                if controller is not None:
                    assert controller.wait(timeout=30) == 0, 'QEMU/controller exit'
            finally:
                for src, dest in [('/workspaces/logs/serve/boot.log', 'integration-boot.log'),
                                  (str(REPO/'docs/minimal-serve/results.json'), 'integration-results.json')]:
                    if Path(src).exists():
                        shutil.copy2(src, EVIDENCE/dest)
    result = json.loads((EVIDENCE/'integration-results.json').read_text())
    assert result['pass']
    assert result['initial']['admitted'] == result['initial']['released'] == 0
    assert result['after_100']['admitted'] == result['after_100']['released'] == 110
    assert 'QEMU_EXIT=0' in (EVIDENCE/'integration-boot.log').read_text()
    record['acceptance'] = 'integration-results.json'
    assert record['static_status'] == 'pass', 'Serving-image static audit failed; see integration-static.json and kernel-image.json'
    return record



def release_kernel_source():
    """Reduce all's peak disk use after both kernel profiles have passed."""
    source = Path('/workspaces/src/linux-series')
    assert source.resolve() == source and source.is_dir() and not source.is_symlink()
    series = json.loads((EVIDENCE/'kernel-series.json').read_text())
    tree = sp.check_output(['git', '-C', str(source), 'write-tree'], text=True).strip()
    assert tree == series['reconstructed_tree']
    retained = []
    for profile in ('modelos-trim-cpu', 'modelos-trim-cpu-rust'):
        for tail in ('.config', 'System.map', 'vmlinux', 'arch/x86/boot/bzImage'):
            path = Path('/workspaces/build')/profile/tail
            retained.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
    receipt = dict(removed=str(source), reconstructed_tree=tree,
                   reason='Both kernel profiles passed; reclaim only disposable reconstructed source before serving build',
                   retained_final_artifacts=retained,
                   retained='Canonical patch export/hash/tree evidence, logs and all compiled kernel artifacts; base fork and serving source untouched')
    (EVIDENCE/'kernel-source-retention.json').write_text(json.dumps(receipt, indent=2)+'\n')
    shutil.rmtree(source)
    for artifact in retained:
        assert sha(artifact['path']) == artifact['sha256']
    print('KERNEL_SOURCE_RECLAIMED ' + str(source), flush=True)


def inside(suite):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    os.environ.update(JOBS=os.environ.get('JOBS', '4'), OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1')
    assert os.environ['JOBS'] in tuple(map(str, range(1, 9)))
    os.chdir(REPO)
    selected = ['unit', 'kernel', 'integration'] if suite == 'all' else (
        ['unit', 'integration'] if suite == 'integration' else [suite])
    for name in selected:
        started = time.time()
        print(f'SUITE_START {name}', flush=True)
        result = dict(suite=name, started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            result['checks'] = globals()[name]()
            result['status'] = 'pass'
        except Exception as exc:
            result.update(status='fail', error=str(exc), traceback=traceback.format_exc(),
                          owning_lane={'unit': 'serve', 'kernel': 'trim', 'integration': 'serve/trim'}.get(name, 'test'),
                          triage='Owner handoff: inspect the raw command and static/runtime evidence; test lane does not change product code.')
        result['seconds'] = time.time()-started
        RESULTS[name] = result
        (EVIDENCE.parent/(name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
        print(f'SUITE_END {name} {result["status"]} {result["seconds"]:.1f}s', flush=True)
        if suite == 'all' and name == 'kernel' and result['status'] == 'pass':
            release_kernel_source()
    return int(any(x['status'] != 'pass' for x in RESULTS.values()))


def clone(source, dest, revision):
    # A worktree's common object store may live on another filesystem.
    common = Path(sp.check_output(['git', '-C', str(source), 'rev-parse',
                                 '--git-common-dir'], text=True).strip())
    if not common.is_absolute():
        common = Path(source)/common
    args = ['git', 'clone', '--quiet', '--local', '--no-checkout']
    if (common/'objects').stat().st_dev != Path(dest).parent.stat().st_dev:
        args.append('--no-hardlinks')
    sp.run([*args, str(source), str(dest)], check=True)
    sp.run(['git', '-C', str(dest), 'checkout', '--quiet', '--detach', revision], check=True)


def outside(suite):
    if suite in ('performance', 'isolation'):
        return sp.call(['python3', str(REPO/'tests/protocol.py'), suite])
    if suite.startswith('gpu-'):
        return sp.call(['python3', str(REPO/'tests/gpu.py'), suite[4:], *sys.argv[2:]])
    if suite not in ('all', 'unit', 'kernel', 'integration'):
        raise SystemExit('Usage: tests/run.sh [all|unit|kernel|integration|gpu-vfio|gpu-reference|gpu-l1|gpu-l2|gpu-k1|performance|isolation]')
    assert os.geteuid() == 0, 'Workspace mount namespace requires root (default Workspace user)'
    date = dt.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d')
    run = date+'-'+dt.datetime.now(dt.timezone.utc).strftime('%H%M%SZ')+'-'+str(os.getpid())
    store = REPO/'docs/test-results'
    dest = store/run
    dest.mkdir(parents=True)
    sandbox = Path('/workspaces/build/tests')/run/'workspaces'
    sandbox.mkdir(parents=True)
    revision = sp.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    metadata = dict(run=run, commit=revision, suite=suite, date_timezone='America/Los_Angeles',
                    workspace=os.environ.get('CODER_WORKSPACE_NAME', 'unknown'),
                    hostname=sp.check_output(['hostname'], text=True).strip(),
                    source_worktree=sp.check_output(['git', '-C', str(REPO), 'status', '--short'], text=True),
                    jobs=os.environ.get('JOBS', '4'), guest_limits={'MiB': 4096, 'vcpus': 4},
                    sandbox=str(sandbox), status='running')
    code = 1
    reserve = dest/'.collection-reserve'
    try:
        # Leave room to retain a failure receipt if builds fill the shared PVC.
        reserve.write_bytes(bytes(4*1024*1024))
        clone(REPO, sandbox/'repository', revision)
        assert not sp.check_output(['git', '-C', str(sandbox/'repository'), 'status', '--porcelain'])
        for name in ('build', 'logs', 'src', 'venvs'):
            (sandbox/name).mkdir()
        if suite in ('all', 'kernel', 'integration'):
            pin = dict(line.strip().split('=', 1) for line in (sandbox/'repository/kernel/sources.env').read_text().splitlines()
                       if line and not line.startswith('#'))
            clone('/workspaces/src/linux', sandbox/'src/linux', pin['LINUX_COMMIT'])
            metadata['linux_pin'] = pin
        serving_pin = sandbox/'repository/serve/sources.env'
        if suite in ('all', 'integration') and serving_pin.exists():
            metadata['serving_pin'] = dict(line.split('=', 1) for line in serving_pin.read_text().splitlines()
                                           if line and not line.startswith('#'))
        if suite != 'kernel':
            model = sandbox/'models/qwen3-0.6b'
            model.mkdir(parents=True)
            # Cached immutable checkpoint is copied; flat weights/reference are regenerated.
            sp.run(['cp', '-a', '--reflink=auto', '/workspaces/models/qwen3-0.6b/hf', str(model/'hf')], check=True)
            pinned = json.loads((sandbox/'repository/docs/minimal-serve/reference.json').read_text())
            (model/'revision.txt').write_text(pinned['revision']+'\n')
        command_log = dest/'runner.log'
        with command_log.open('w') as log:
            code = sp.call(['unshare', '--mount', '--propagation', 'private', 'bash',
                            str(sandbox/'repository/tests/sandbox.sh'), str(sandbox), suite], stdout=log, stderr=sp.STDOUT)
    except Exception as exc:
        metadata.update(error=str(exc), traceback=traceback.format_exc())
    finally:
        reserve.unlink(missing_ok=True)
        generated = sandbox/'repository/docs/test-results'
        if (generated/'evidence').exists():
            try:
                shutil.copytree(generated/'evidence', dest/'evidence')
            except OSError as exc:
                metadata.setdefault('collection_errors', []).append(str(exc))
                code = 1
        # Truncated copies are raw evidence, never valid machine results.
        for path in dest.rglob('*.json'):
            try:
                json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                path.rename(str(path)+'.partial')
                metadata.setdefault('collection_errors', []).append(f'{path}: {exc}')
                code = 1
        results = []
        for name in ('unit', 'kernel', 'integration'):
            path = generated/(name+'.json')
            if path.exists():
                try:
                    result = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    code = 1
                    error = f'{name} result unreadable: {exc}'
                    metadata.setdefault('collection_errors', []).append(error)
                    try:
                        shutil.copy2(path, dest/(name+'.json.partial'))
                    except OSError as copy_exc:
                        metadata['collection_errors'].append(str(copy_exc))
                    result = dict(suite=name, status='fail', seconds=None,
                                  phase='result_collection', error=error,
                                  owning_lane='test/infrastructure')
                result.update(commit=revision, run=run, evidence=f'{run}/evidence')
                results.append(result)
                (store/f'{date}-{name}.json').write_text(json.dumps(result, indent=2)+'\n')
                (dest/(name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
        # Keep full command output, compressed to avoid committing megabytes of build chatter.
        for path in dest.rglob('*.log'):
            if path.stat().st_size > 100000:
                with path.open('rb') as source, gzip.open(str(path)+'.gz', 'wb') as target:
                    shutil.copyfileobj(source, target)
                path.unlink()
        metadata.update(status='pass' if code == 0 else 'fail', exit_code=code, suites=results)
        (dest/'run.json').write_text(json.dumps(metadata, indent=2)+'\n')
        (store/f'{date}-{suite}.json').write_text(json.dumps(metadata, indent=2)+'\n') if suite == 'all' or not results else None
        summary = '\n'.join([f'# CPU test run {run}', '', f'Commit: `{revision}`. Overall: **{metadata["status"]}**.', '',
            *[f'- {r["suite"]}: **{r["status"]}** (' +
              (f'{r["seconds"]:.1f} s' if isinstance(r.get('seconds'), (int, float)) else 'duration unknown') + ')'
              for r in results], '',
            'Evidence and commands: this run directory. Sandbox retained outside Git at '+str(sandbox)+'.',
            'No GPU was used. Functional rates are observations on a shared host, not performance acceptance.', ''])
        (dest/'summary.md').write_text(summary)
        (store/f'{date}-{suite}.md').write_text(summary)
        if suite == 'all':
            static_path = dest/'evidence/integration-static.json'
            runtime_path = dest/'evidence/integration-results.json'
            static = json.loads(static_path.read_text()) if static_path.exists() else {'static_status': 'not_reached'}
            runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {'pass': None}
            claims = {name: 'not_demonstrated' for name in ('C1', 'C2', 'C3')}
            claims['C2'] = 'not_demonstrated_by_cpu_suites'
            claims['C3'] = 'deferred_not_demonstrated'
            acceptance = dict(run=run, commit=revision, overall=metadata['status'], suites=results,
                integration_static=static, integration_runtime_pass=runtime.get('pass'), claims=claims,
                gpu='not run by CPU lane', performance='not_run', isolation='not_run')
            (store/f'{date}-cpu-summary.json').write_text(json.dumps(acceptance, indent=2)+'\n')
            handoff = ['# Owning-lane handoff', '', f'Run `{run}`, project `{revision}`.', '']
            for result in results:
                if result['status'] != 'pass':
                    handoff += [f'## {result["suite"]}: {result.get("owning_lane", "test")}', '',
                                result.get('error', 'See raw evidence.'), '',
                                'Evidence: this run\'s evidence directory; retain the literal error and source pin.', '']
            if not results:
                handoff += ['Setup did not reach the CPU suites; owner: test/prerequisite provider.', '',
                            metadata.get('error', 'See runner.log for the prerequisite failure.'), '']
            elif metadata['status'] == 'pass':
                handoff += ['No CPU suite failure in this run. GPU/research claims remain separately unqualified.', '']
            elif not any(r['status'] != 'pass' for r in results):
                handoff += ['Reported assertions passed but the runner/collection failed; owner: test/infrastructure.',
                            *metadata.get('collection_errors', []), '']
            (dest/'owner-handoff.md').write_text('\n'.join(handoff))
            current = summary + '\nIntegration static: **'+str(static.get('static_status'))+'**; fresh runtime pass: **'+str(runtime.get('pass'))+'**.\n\n'
            current += f'[Owner handoff]({run}/owner-handoff.md), [machine summary]({date}-cpu-summary.json).\n\n'
            current += 'C1: not demonstrated (performance protocol not run). C2: not demonstrated by this CPU run; separate GPU-lane reports may provide partial retained-state evidence, while full C2 remains unqualified. C3: deferred by quote 41, not demonstrated and not a current acceptance gate. GPU suites are run by their owners.\n'
            (store/f'{date}-summary.md').write_text(current)
        print(summary)
    return code


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--inside':
        raise SystemExit(inside(sys.argv[2]))
    raise SystemExit(outside(sys.argv[1] if len(sys.argv) >= 2 else 'all'))
