#!/usr/bin/env python3
"""Parked-model resource and admission diagnostic, production engines unchanged.

Alternating Qwen/Smol replicas have independent processes, CUDA owners and
backups. Count is measured until admission/reactivation fails, not a division
of a single-model estimate. ModelOS Image capacity is a following milestone.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'parked'
TICKS = os.sysconf('SC_CLK_TCK')


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


http = load('parked_http', 'serve/multi/activation-http.py')
cr = load('parked_criu', 'serve/multi/criu-activate.py')


def save(path, value):
    next_ = path.with_suffix('.next')
    next_.write_text(json.dumps(value, indent=2))
    next_.replace(path)


def process(pid):
    base = Path('/proc') / str(pid)
    try:
        fields = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        memory = {}
        for line in (base / 'smaps_rollup').read_text().splitlines():
            parts = line.split()
            if parts[0] in ('Rss:', 'Pss:', 'Private_Clean:', 'Private_Dirty:'):
                memory[parts[0][:-1].lower()] = int(parts[1]) * 1024
        return dict(pid=pid, ppid=int(fields[1]), cpu_s=(int(fields[11])+int(fields[12]))/TICKS,
                    threads=int(fields[17]), **memory)
    except (OSError, ValueError, IndexError):
        return None


def tree(root):
    parents = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            parents.setdefault(int(fields[1]), []).append(int(path.name))
        except (OSError, ValueError):
            pass
    found = []
    def visit(pid):
        row = process(pid)
        if row is not None:
            found.append(row)
        for child in parents.get(pid, []):
            visit(child)
    visit(root)
    return found


def summary(rows):
    return {name: sum(r.get(name, 0) for r in rows) for name in
            ('rss', 'pss', 'private_clean', 'private_dirty', 'threads', 'cpu_s')}


def meminfo():
    return {line.split(':')[0]: int(line.split()[1])*1024
            for line in Path('/proc/meminfo').read_text().splitlines() if line.split(':')[0] in ('MemTotal', 'MemFree', 'MemAvailable', 'SwapTotal', 'SwapFree')}


def wait_file(path, timeout=600, vm=None):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if vm is not None:
            assert vm.poll() is None, 'Guest exited during idle observation'
        assert time.monotonic() < deadline, 'Observation control timeout: ' + str(path)
        time.sleep(.01)
    return json.loads(path.read_text())


def command(variant, model, port):
    if variant == 'sglang':
        return [sys.executable, '-m', 'sglang.launch_server', '--model-path', str(model),
                '--served-model-name', 'perf', '--host', '0.0.0.0', '--port', str(port),
                '--dtype', 'bfloat16', '--context-length', '8192', '--mem-fraction-static', '.85',
                '--max-running-requests', '128', '--max-total-tokens', '65536',
                '--chunked-prefill-size', '8192', '--attention-backend', 'triton',
                '--cuda-graph-bs-decode', '1', '--cuda-graph-backend-prefill', 'disabled',
                '--enable-memory-saver', '--enable-weights-cpu-backup', '--skip-server-warmup']
    return [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model),
            '--served-model-name', 'perf', '--host', '0.0.0.0', '--port', str(port),
            '--dtype', 'bfloat16', '--max-model-len', '8192', '--gpu-memory-utilization', '.85',
            '--max-num-seqs', '128', '--max-num-batched-tokens', '8192', '--enable-sleep-mode',
            '--no-enable-prefix-caching', '--compilation-config',
            json.dumps(dict(cudagraph_capture_sizes=[1], cudagraph_mode='FULL_DECODE_ONLY'))]


def launch(variant, model, port, stage):
    stage.mkdir(exist_ok=True)
    environment = dict(os.environ, VLLM_SERVER_DEV_MODE='1', VLLM_CACHE_ROOT=str(ROOT / 'vllm-cache'),
                       XDG_CACHE_HOME=str(ROOT / 'cache'))
    environment.pop('PYTHONPATH', None)
    with (stage / 'server.log').open('wb') as log:
        child = subprocess.Popen(command(variant, model, port), env=environment, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 420
        while True:
            if child.poll() is not None:
                raise RuntimeError(f'Admission process exited {child.returncode}; inspect {stage}/server.log')
            try:
                http.request(port, '/model_info' if variant == 'sglang' else '/health')
                return child
            except Exception:
                assert time.monotonic() < deadline, f'Admission readiness timeout: {stage}'
                time.sleep(.1)
    except BaseException:
        http.stop(child)
        raise


def park(variant, unit):
    if variant == 'sglang':
        http.request(unit['port'], '/release_memory_occupation', {})
    else:
        http.request(unit['port'], '/sleep?level=' + variant[-1], {})


def wake(variant, unit):
    if variant == 'sglang':
        http.request(unit['port'], '/resume_memory_occupation', {})
        http.request(unit['port'], '/flush_cache?timeout=30', {})
    elif variant == 'vllm2':
        http.request(unit['port'], '/wake_up?tags=weights', {})
        http.request(unit['port'], '/collective_rpc', dict(method='reload_weights', kwargs=dict(weights_path=str(unit['path']))))
        http.request(unit['port'], '/wake_up?tags=kv_cache', {})
    else:
        http.request(unit['port'], '/wake_up', {})


def gpu_rows(nvml, handle):
    return [dict(pid=p.pid, used_bytes=p.usedGpuMemory if isinstance(p.usedGpuMemory,int) and 0<=p.usedGpuMemory<(1<<63) else None)
            for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle)]


def observe(stage, variant, units, nvml, handle):
    number = len(units)
    save(stage / f'event-{number}.json', dict(models=number))
    wait_file(stage / f'observe-{number}.json')
    before = {u['process'].pid: summary(tree(u['process'].pid))['cpu_s'] for u in units}
    begin = time.monotonic_ns()
    time.sleep(5)
    elapsed = (time.monotonic_ns()-begin)/1e9
    compute = gpu_rows(nvml, handle)
    rows = []
    for unit in units:
        assert unit['process'].poll() is None, 'Parked engine died during idle observation'
        processes = tree(unit['process'].pid)
        resources = summary(processes)
        pids = {p['pid'] for p in processes}
        gpu = [r for r in compute if r['pid'] in pids]
        rows.append(dict(model=unit['model'], root_pid=unit['process'].pid,
                         processes=processes, process_count=len(processes), **resources,
                         idle_cpu_s=resources['cpu_s']-before[unit['process'].pid],
                         idle_cpu_cores=(resources['cpu_s']-before[unit['process'].pid])/elapsed,
                         cuda_owner_processes=gpu,
                         vram_bytes=sum(p['used_bytes'] for p in gpu) if all(p['used_bytes'] is not None for p in gpu) else None))
    row = dict(variant=variant, models=number, idle_wall_s=elapsed, per_model=rows,
               guest_meminfo=meminfo(), gpu_used_bytes=nvml.nvmlDeviceGetMemoryInfo(handle).used,
               gpu_compute_processes=compute)
    save(stage / f'observed-{number}.json', row)
    wait_file(stage / f'ack-{number}.json')
    print('MULTI_PARKED_COST', json.dumps(row), flush=True)
    return row


def control(variant):
    import pynvml as nvml
    from transformers import AutoTokenizer
    stage = RUN / variant
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByIndex(0)
    models = [('qwen', Path('/workspaces/models/qwen3-0.6b/hf')),
              ('smollm', ROOT / 'models/smollm2-135m')]
    prompts = {}
    for name, model in models:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        ids = tokenizer.encode('Explain a practical scientific observation in plain language. '*100, add_special_tokens=False)[:128]
        prompts[name] = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        assert len(tokenizer.encode(prompts[name], add_special_tokens=False)) == 128
    units = []
    rows = []
    last_safe = 0
    failure = None
    current_stage = stage
    operation = 'baseline observation'
    try:
        rows.append(observe(stage, variant, units, nvml, handle))
        while True:
            index = len(units)
            name, model = models[index % len(models)]
            current_stage = stage / f'model-{index}-{name}'
            operation = 'admission'
            child = launch(variant, model, 8400+index, current_stage)
            unit = dict(process=child, model=name, path=model, port=8400+index)
            units.append(unit)
            unit['reference'] = http.token(unit['port'], prompts[name], time.perf_counter_ns())
            park(variant, unit)
            operation = 'reactivation'
            # Every independent lifetime must still activate with all peers parked.
            for retained in units:
                wake(variant, retained)
                output = http.token(retained['port'], prompts[retained['model']], time.perf_counter_ns())
                reference = retained['reference']
                assert (output['ids'], output['text']) == (reference['ids'], reference['text']), 'Reactivation exact token/text gate failed'
                park(variant, retained)
            operation = 'idle observation'
            rows.append(observe(stage, variant, units, nvml, handle))
            last_safe = len(units)
    except BaseException as error:
        detail = (current_stage / 'server.log').read_text(errors='replace')[-10000:] if (current_stage / 'server.log').exists() else ''
        failure = dict(error=repr(error), operation=operation, attempted_models=last_safe+1, last_safe_models=last_safe,
                       stage=str(current_stage), tail=detail)
        print('MULTI_PARKED_CAPACITY_LIMIT', json.dumps(failure), flush=True)
    finally:
        for unit in reversed(units):
            http.stop(unit['process'])
        limit_observed = failure is not None and operation in ('admission', 'reactivation') and 'timeout' not in failure['error'].lower() and 'unrecognized arguments' not in failure['tail'].lower()
        result = dict(passed=last_safe>0 and limit_observed, diagnostic=True, capacity_failure_observed=limit_observed,
                      variant=variant, validated_parked_models=last_safe, failure=failure, rows=rows,
                      boundary='32GiB shared-launcher guest, independent alternating Qwen/Smol production engine replicas; each admitted prefix must reactivate every model and pass its original-worker 128/1 exact HTTP token/text gate. All other models parked. CPU is five-second idle window; guest process RSS/PSS and actual host QEMU RSS/PSS/CPU are separate. NVML gives CUDA-owning process counts, not exact context counts. Counts are this pair/engine/configuration, not distinct pretrained model identities or an SLO capacity.')
        save(stage / 'guest-result.json', result)
        print('MULTI_PARKED_RESULT', json.dumps(dict(variant=variant, validated_parked_models=last_safe)), flush=True)
        subprocess.run(['/run/busybox', 'poweroff', '-f'], check=False)


def prepare(stage, variant):
    stage.mkdir(parents=True, exist_ok=True)
    for pattern in ('event-*.json', 'observe-*.json', 'observed-*.json', 'ack-*.json'):
        for path in stage.glob(pattern):
            path.unlink()
    (stage / 'guest-result.json').unlink(missing_ok=True)
    init = stage / 'init-root'
    if not init.exists():
        shutil.copytree(ROOT / 'init-root', init, symlinks=True, copy_function=os.link)
    script = ROOT / 'init-root/init'
    target = init / 'init'
    target.unlink()
    target.write_text(script.read_text())
    target.chmod(0o755)
    cr.prepare_guest_init(stage)
    venv = Path('/workspaces/venvs/perf-sglang' if variant == 'sglang' else '/workspaces/venvs/perf-vllm')
    libraries = ':'.join(str(p) for p in venv.glob('lib/python*/site-packages/nvidia/*/lib'))
    libraries += ':' + str(next(venv.glob('lib/python*/site-packages/torch/lib'))) + ':/usr/lib'
    job = f'''set -eu
ulimit -c 0
export PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:{venv}/bin:/usr/sbin:/usr/bin:/sbin:/bin
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export LD_LIBRARY_PATH={libraries}
export HOME={ROOT}/home TMPDIR={ROOT}/tmp TORCHINDUCTOR_CACHE_DIR={ROOT}/inductor TRITON_CACHE_DIR={ROOT}/triton
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4
exec {venv}/bin/python {Path(__file__).resolve()} --guest {shlex_quote(variant)}
'''
    (ROOT / 'job.sh').write_text(job)


def shlex_quote(value):
    import shlex
    return shlex.quote(value)


def main():
    RUN.mkdir(exist_ok=True)
    launcher = load('parked_launcher', 'serve/eval/guest.py')
    results = []
    deadline = time.monotonic()+1620
    for variant in ('sglang', 'vllm1', 'vllm2'):
        stage = RUN / variant
        prepare(stage, variant)
        result = dict(variant=variant, passed=False, rows=[])
        try:
            payload = ['qemu-system-x86_64', '-kernel', '/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64',
                       '-initrd', str(stage / 'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
                       '-virtfs', 'local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on',
                       '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none']
            with launcher.launch(payload, stage / 'guest', profile='small', lock_held=True) as vm:
                number = 0
                baseline = None
                while True:
                    event = stage / f'event-{number}.json'
                    while not event.exists():
                        if (stage / 'guest-result.json').exists() or vm.poll() is not None:
                            break
                        assert time.monotonic() < deadline, 'Bounded GPU hold ended; capacity is a lower bound only'
                        time.sleep(.1)
                    if not event.exists():
                        break
                    vm.verify()
                    with vm.client_affinity():
                        before = process(vm.pid)
                        if baseline is None:
                            baseline = before
                        begin = time.monotonic_ns()
                        save(stage / f'observe-{number}.json', {})
                        time.sleep(5)
                        after = process(vm.pid)
                        elapsed = (time.monotonic_ns()-begin)/1e9
                        measured = wait_file(stage / f'observed-{number}.json', timeout=max(1, deadline-time.monotonic()), vm=vm)
                        measured['host_qemu'] = dict(**after, idle_wall_s=elapsed,
                                                    idle_cpu_s=after['cpu_s']-before['cpu_s'],
                                                    idle_cpu_cores=(after['cpu_s']-before['cpu_s'])/elapsed,
                                                    rss_delta_from_baseline=after['rss']-baseline['rss'],
                                                    pss_delta_from_baseline=after['pss']-baseline['pss'])
                        result['rows'].append(measured)
                        save(stage / 'progress.json', result)
                        save(stage / f'ack-{number}.json', {})
                    number += 1
                assert vm.wait(timeout=30) == 0
            guest = json.loads((stage / 'guest-result.json').read_text())
            result.update(passed=guest['passed'], validated_parked_models=guest['validated_parked_models'],
                          failure=guest['failure'], boundary=guest['boundary'])
        except BaseException as error:
            result.update(error=repr(error), traceback=traceback.format_exc())
        finally:
            save(stage / 'result.json', result)
            results.append(result)
            save(RUN / 'result.json', dict(passed=all(r['passed'] for r in results), diagnostic=True, results=results))
        print('MULTI_PARKED_HOST_RESULT', json.dumps(dict(variant=variant, passed=result['passed'], validated_parked_models=result.get('validated_parked_models'), error=result.get('error'))), flush=True)
        vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor != '0x10de':
            raise RuntimeError('STOP GPU vendor ' + vendor)
        boot = stage / 'guest/eval-boot.log'
        if boot.exists() and ('Xid (' in boot.read_text(errors='replace') or 'Graphics Exception:' in boot.read_text(errors='replace')):
            cr.module('parked_health', 'disk-activate.py').health()
        if time.monotonic() >= deadline:
            break
    assert len(results)==3 and all(r['passed'] for r in results), 'Parked diagnostic incomplete; inspect own results'


if __name__ == '__main__':
    control(sys.argv[-1]) if '--guest' in sys.argv else main()
