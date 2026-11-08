#!/usr/bin/env python3
"""Two original SGLang workers/contexts; first native decode after a prepared prefix."""
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get('MODELOS_MULTI_RUN', str(ROOT / 'linux-pair')))


def install():
    import inspect
    import torch
    from sglang.srt.layers.sampler import Sampler
    original_graph = torch.cuda.CUDAGraph.replay
    original_sample = Sampler.forward
    phases = {}
    if os.environ.get('MODELOS_MULTI_DISK_BASELINE') == '1':
        from sglang.srt.model_executor.model_runner import ModelRunner
        def timed(original, name):
            def call(self, *args, **kwargs):
                begin = time.perf_counter_ns()
                try:
                    return original(self, *args, **kwargs)
                finally:
                    phases[name] = phases.get(name, 0) + time.perf_counter_ns() - begin
            return call
        for name in ('init_device', 'load_model', 'init_cuda_graphs'):
            if hasattr(ModelRunner, name):
                setattr(ModelRunner, name, timed(getattr(ModelRunner, name), name))
    index = int(os.environ['MODELOS_MULTI_MODEL'])
    pending = {}
    def replay(graph):
        if (RUN / f'arm-{index}').exists() and not pending:
            frame = inspect.currentframe().f_back
            runner = None
            while frame is not None:
                candidate = getattr(frame.f_locals.get('self'), '_cuda_graph_runner', None)
                if candidate is not None and hasattr(candidate, 'buffers'):
                    runner = candidate
                    break
                frame = frame.f_back
            del frame
            assert runner is not None, 'No production graph-buffer owner'
            tensors = {}
            owners = [runner.buffers, runner.model_runner.attn_backend]
            metadata = getattr(runner.model_runner.attn_backend, 'forward_metadata', None)
            if metadata is not None:
                owners.append(metadata)
            for owner in owners:
                for value in vars(owner).values():
                    if isinstance(value, torch.Tensor) and value.device.type == 'cuda' and value.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool) and value.numel():
                        assert value.is_contiguous()
                        data = value.detach().cpu().numpy().tobytes()
                        address = value.data_ptr()
                        if address not in tensors or len(data) > len(tensors[address][1]):
                            tensors[address] = (value, data)
            pending.update(model=runner.model_runner.model, graph=graph, inputs=[(address, ctypes.create_string_buffer(data), len(data)) for address, (_, data) in tensors.items()], owners=tensors)
        return original_graph(graph)
    def sample(self, *args, **kwargs):
        first = original_sample(self, *args, **kwargs)
        if not pending or pending.get('entered'):
            return first
        pending['entered'] = True
        torch.cuda.synchronize()
        expected = int(first.reshape(-1)[0].item())
        cuda = ctypes.CDLL('libcuda.so.1')
        copy = cuda.cuMemcpyHtoDAsync_v2
        copy.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        copy.restype = ctypes.c_int
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        with socket.socket(socket.AF_UNIX) as connection:
            connection.connect(str(RUN / f'worker-{index}.sock'))
            channel = connection.makefile('rwb', buffering=0)
            channel.write((json.dumps(dict(ready=True, expected=expected, input_bytes=sum(n for _, _, n in pending['inputs']), phases_ns=phases)) + '\n').encode())
            while True:
                command = json.loads(channel.readline())
                if command['op'] == 'stop':
                    break
                if command['op'] == 'prepare-weights':
                    weights = []
                    for parameter in pending['model'].parameters():
                        if parameter.device.type != 'cuda' or not parameter.numel():
                            continue
                        assert parameter.is_contiguous(), 'CUDA reload needs contiguous production parameter'
                        host = torch.empty_like(parameter, device='cpu', pin_memory=True)
                        host.copy_(parameter)
                        weights.append((parameter, host, parameter.numel() * parameter.element_size()))
                    torch.cuda.synchronize()
                    pending['weights'] = weights
                    channel.write((json.dumps(dict(prepared=True, weight_bytes=sum(n for _, _, n in weights))) + '\n').encode())
                    continue
                if command['op'] == 'evict-weights':
                    memset = cuda.cuMemsetD8Async
                    memset.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p]
                    memset.restype = ctypes.c_int
                    for parameter, _, count in pending['weights']:
                        assert memset(parameter.data_ptr(), 0, count, stream) == 0
                    torch.cuda.synchronize()
                    channel.write(b'{"invalidated":true}\n')
                    continue
                assert command['op'] in ('resident', 'ram')
                start = time.perf_counter_ns()
                weight_bytes = 0
                if command['op'] == 'ram':
                    for parameter, host, count in pending['weights']:
                        assert copy(parameter.data_ptr(), ctypes.c_void_p(host.data_ptr()), count, stream) == 0
                        weight_bytes += count
                copied = time.perf_counter_ns()
                for address, data, count in pending['inputs']:
                    status = copy(address, data, count, stream)
                    assert status == 0, ('cuMemcpyHtoDAsync_v2', status)
                original_graph(pending['graph'])
                token = original_sample(self, *args, **kwargs)
                torch.cuda.synchronize()
                observed = int(token.reshape(-1)[0].item())
                elapsed = time.perf_counter_ns() - start
                channel.write((json.dumps(dict(model=index, tier=command['op'], ns=elapsed, weight_copy_api_ns=copied-start, weight_bytes=weight_bytes, copied_bytes=weight_bytes + sum(n for _, _, n in pending['inputs']) + token.element_size(), token=observed, exact=observed == expected, boundary='worker-local: input reset, original CUDA Graph and production sampler to CPU-visible first native decode token; excludes IPC, prefill, tokenization and TCP; logical H2D input bytes plus D2H token only')) + '\n').encode())
        return first
    torch.cuda.CUDAGraph.replay = replay
    Sampler.forward = sample


def http(port, path, body=None):
    request = urllib.request.Request(f'http://127.0.0.1:{port}' + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def control():
    RUN.mkdir(exist_ok=True)
    hooks = RUN / 'hooks'
    hooks.mkdir(exist_ok=True)
    (hooks / 'sitecustomize.py').write_text('import runpy\nrunpy.run_path(%r)["install"]()\n' % str(Path(__file__).resolve()))
    processes, logs, listeners, channels, futures = [], [], [], [], []
    rows, fresh = [], []
    disk_mode = os.environ.get('MODELOS_MULTI_DISK_BASELINE') == '1'
    reload_mode = os.environ.get('MODELOS_MULTI_RAM_RELOAD') == '1'
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        try:
            order = ((1, 'smollm'), (0, 'qwen')) if disk_mode else enumerate(('qwen', 'smollm'))
            for index, name in order:
                arm = RUN / f'arm-{index}'
                arm.unlink(missing_ok=True)
                endpoint = RUN / f'worker-{index}.sock'
                endpoint.unlink(missing_ok=True)
                listener = socket.socket(socket.AF_UNIX)
                listener.bind(str(endpoint)); listener.listen(1); listener.settimeout(300)
                listeners.append(listener)
                command = json.loads((ROOT / f'image-{name}/capture-config/command.json').read_text())
                port = 8100 + index
                command[command.index('--port') + 1] = str(port)
                if disk_mode and index == 0:
                    command[command.index('--model-path') + 1] = str(ROOT / 'linux-disk-model/hf')
                environment = dict(os.environ, PYTHONPATH=str(hooks), MODELOS_MULTI_MODEL=str(index))
                log = (RUN / f'{name}.log').open('wb'); logs.append(log)
                spawn_ns = time.perf_counter_ns()
                process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                processes.append(process)
                deadline = time.monotonic() + 600
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'{name} server exited; inspect {name}.log')
                    try:
                        http(port, '/model_info')
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise
                        time.sleep(1)
                fixture = json.loads((ROOT / f'image-{name}/capture-config/requests.json').read_text())
                body = dict(model='perf', prompt=fixture['capture'][0]['input_ids'], max_tokens=8, temperature=0, stream=False, return_token_ids=True, ignore_eos=True)
                if not (disk_mode and index == 0):
                    http(port, '/v1/completions', body)
                    http(port, '/flush_cache?timeout=30', {})
                arm.touch()
                futures.append(executor.submit(http, port, '/v1/completions', body))
                connection, _ = listener.accept(); connection.settimeout(60)
                channel = connection.makefile('rwb', buffering=0)
                channels.append((connection, channel))
                ready = json.loads(channel.readline())
                first_ready_ns = time.perf_counter_ns()
                state = json.loads((ROOT / f'image-{name}/state.json').read_text())
                reference = json.loads((Path(state['source']) / 'reference.json').read_text())[0]['output_ids'][1]
                assert ready['expected'] == reference, (name, ready, reference)
                print('LINUX_MODEL_READY', name, ready, flush=True)
                if disk_mode and index == 0:
                    fresh.append(dict(model='qwen', ns=first_ready_ns-spawn_ns, phases_ns=ready['phases_ns'], exact=True, boundary='Already-serving SmolLM A; fresh SGLang B process/context to first native decode token after real 64-token prefill; local ext4/virtio weights; includes Python/framework setup, original graph factory, prefill and HTTP framing, no guest boot/global RM init. ModelOS diagnostic instead imports its prefill snapshot; this is not a matched text-HTTP ratio.'))
                    print('LINUX_FRESH_ACTIVATE', json.dumps(fresh[-1]), flush=True)
            for repetition in range(12):
                for index, (_, channel) in enumerate(channels):
                    start = time.perf_counter_ns()
                    channel.write(b'{"op":"resident"}\n')
                    row = json.loads(channel.readline())
                    row.update(repeat=repetition, dispatch_ns=time.perf_counter_ns() - start)
                    rows.append(row)
                    assert row['exact'], row
                    print('LINUX_SWITCH', json.dumps(row), flush=True)
            if reload_mode:
                for _, channel in channels:
                    channel.write(b'{"op":"prepare-weights"}\n')
                    prepared = json.loads(channel.readline())
                    assert prepared['prepared'], prepared
                    print('LINUX_PINNED_WEIGHTS', prepared, flush=True)
                for repetition in range(3):
                    for _, channel in channels:
                        channel.write(b'{"op":"evict-weights"}\n')
                        assert json.loads(channel.readline())['invalidated']
                        start = time.perf_counter_ns()
                        channel.write(b'{"op":"ram"}\n')
                        row = json.loads(channel.readline())
                        row.update(repeat=repetition, dispatch_ns=time.perf_counter_ns()-start)
                        rows.append(row); assert row['exact'], row
                        print('LINUX_PINNED_RELOAD', json.dumps(row), flush=True)
        finally:
            for connection, channel in channels:
                try:
                    channel.write(b'{"op":"stop"}\n')
                except OSError:
                    pass
            for process in processes:
                process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
            for connection, channel in channels:
                channel.close(); connection.close()
            for listener in listeners:
                listener.close()
            for log in logs:
                log.close()
            (RUN / 'result.json').write_text(json.dumps(dict(passed=len(rows) == (30 if reload_mode else 24) and all(r['exact'] for r in rows), fresh=fresh, boundary='Two original SGLang model workers and distinct CUDA contexts, same model/config/production graph and sampler as Images. Worker-local and parent dispatch times are separate. RAM rows reload model parameters from pinned host RAM with retained allocations and fresh copy contents; invalidating GPU weight contents is outside timing; no KV zero. Logical API bytes are not hardware bus counters. Fresh B uses local disk only in disk mode.', rows=rows), indent=2))


def guest():
    healthy = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
    if healthy != '0x10de':
        raise RuntimeError('STOP GPU vendor ' + healthy)
    RUN.mkdir(exist_ok=True)
    venv = Path('/workspaces/venvs/perf-sglang')
    libraries = ':'.join(str(p) for p in venv.glob('lib/python*/site-packages/nvidia/*/lib'))
    libraries += ':' + str(next(venv.glob('lib/python*/site-packages/torch/lib'))) + ':/usr/lib'
    job = f'''set -eu
ulimit -c 0
export PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:{venv}/bin:/usr/bin:/bin
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export LD_LIBRARY_PATH={libraries}
export HOME={ROOT}/home TMPDIR={ROOT}/tmp TORCHINDUCTOR_CACHE_DIR={ROOT}/inductor TRITON_CACHE_DIR={ROOT}/triton
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4
exec {venv}/bin/python {Path(__file__).resolve()} --guest
'''
    (ROOT / 'job.sh').write_text(job)
    firmware = Path('/workspaces/modelos/toolchain/usr/share/OVMF')
    shutil.copyfile(firmware / 'OVMF_VARS_4M.fd', RUN / 'vars.fd')
    command = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on', '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '24576', '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none', '-net', 'none', '-kernel', '/workspaces/modelos/toolchain/boot/vmlinuz-6.12.113+deb13-amd64', '-initrd', str(ROOT / 'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime', '-virtfs', 'local,path=/workspaces/modelos/baselines/stock-root,mount_tag=perfroot,security_model=none,readonly=on', '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none', '-virtfs', f'local,path={ROOT},mount_tag=perflocal,security_model=none', '-drive', f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on', '-drive', f'if=pflash,format=raw,unit=1,file={RUN}/vars.fd']
    for device in ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2'):
        command += ['-device', 'vfio-pci,host=' + device]
    with (RUN / 'boot.log').open('wb') as log:
        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=1650, check=True)
    vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
    if vendor != '0x10de':
        raise RuntimeError('STOP GPU vendor ' + vendor)
    result = json.loads((RUN / 'result.json').read_text())
    assert result['passed'] and 'PERF_JOB_EXIT=0' in (RUN / 'boot.log').read_text(errors='replace'), 'Linux pair failed; inspect own logs'


if __name__ == '__main__':
    control() if '--guest' in sys.argv else guest()
