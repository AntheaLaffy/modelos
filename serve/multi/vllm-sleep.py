#!/usr/bin/env python3
"""Secondary baseline: vLLM level-1 RAM wake through its HTTP/SSE API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import time
import urllib.request


ROOT = paths['multi']
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'vllm-sleep'


def install():
    from vllm.device_allocator.cumem import CuMemAllocator
    original = CuMemAllocator.wake_up
    def wake(self, *args, **kwargs):
        tags = kwargs.get('tags', args[0] if args else None)
        count = sum(d.cpu_backup_tensor.numel() * d.cpu_backup_tensor.element_size() for d in self.pointer_to_data.values() if d.cpu_backup_tensor is not None and (tags is None or d.tag in tags))
        start = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        elapsed = time.perf_counter_ns() - start
        # This is the allocator's logical CPU-backup copy count, not PCIe telemetry.
        index = os.environ['MODELOS_MULTI_MODEL']
        (RUN / f'wake-{index}.json').write_text(json.dumps(dict(copied_bytes=count, allocator_ns=elapsed)))
        return result
    CuMemAllocator.wake_up = wake


def http(port, path, body=None):
    request = urllib.request.Request(f'http://127.0.0.1:{port}' + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def first_token(port, body, start):
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    token, elapsed = None, None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data: ') or line[6:].strip() == b'[DONE]':
                continue
            data = json.loads(line[6:])
            for choice in data.get('choices', []):
                if token is None and choice.get('text'):
                    token = choice['text']; elapsed = time.perf_counter_ns() - start
    assert token is not None, 'No nonempty SSE token'
    return token, elapsed


def control():
    from transformers import AutoTokenizer
    RUN.mkdir(exist_ok=True)
    hooks = RUN / 'hooks'; hooks.mkdir(exist_ok=True)
    (hooks / 'sitecustomize.py').write_text('import runpy\nrunpy.run_path(%r)["install"]()\n' % str(Path(__file__).resolve()))
    processes, logs, rows, bodies = [], [], [], []
    try:
        for index, name in enumerate(('qwen', 'smollm')):
            model = paths['models'] / 'qwen3-0.6b/hf' if name == 'qwen' else ROOT / 'models/smollm2-135m'
            command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model), '--served-model-name', 'perf', '--host', '127.0.0.1', '--port', str(8200 + index), '--dtype', 'bfloat16', '--max-model-len', '256', '--gpu-memory-utilization', '.20', '--max-num-seqs', '1', '--enable-sleep-mode', '--no-enable-prefix-caching', '--compilation-config', json.dumps(dict(cudagraph_capture_sizes=[1], cudagraph_mode='FULL_DECODE_ONLY'))]
            environment = dict(os.environ, PYTHONPATH=str(hooks), MODELOS_MULTI_MODEL=str(index), VLLM_SERVER_DEV_MODE='1', VLLM_CACHE_ROOT=str(ROOT / 'vllm-cache'), XDG_CACHE_HOME=str(ROOT / 'cache'))
            log = (RUN / f'{name}.log').open('wb'); logs.append(log)
            process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT); processes.append(process)
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'{name} vLLM exited; inspect own server log')
                try:
                    http(8200 + index, '/health'); break
                except Exception:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(1)
            fixture = json.loads((ROOT / f'image-{name}/capture-config/requests.json').read_text())
            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
            prompt = tokenizer.decode(fixture['capture'][0]['input_ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            body = dict(model='perf', prompt=prompt, max_tokens=1, temperature=0, stream=True)
            bodies.append((body, len(tokenizer.encode(prompt, add_special_tokens=False))))
            first_token(8200 + index, body, time.perf_counter_ns())
        expected = {}
        for repetition in range(3):
            for index, (body, input_tokens) in enumerate(bodies):
                token, ns = first_token(8200 + index, body, time.perf_counter_ns())
                if index not in expected:
                    expected[index] = token
                assert token == expected[index]
                rows.append(dict(model=index, tier='resident-http-prefill', repeat=repetition, ns=ns, input_tokens=input_tokens, copied_bytes=None, exact=True))
        for index in range(2):
            http(8200 + index, '/sleep?level=1', {})
        for repetition in range(3):
            for index, (body, input_tokens) in enumerate(bodies):
                start = time.perf_counter_ns()
                http(8200 + index, '/wake_up', {})
                wake_ns = time.perf_counter_ns() - start
                token, ns = first_token(8200 + index, body, start)
                assert token == expected[index]
                allocator = json.loads((RUN / f'wake-{index}.json').read_text())
                row = dict(model=index, tier='ram-wake-http-prefill', repeat=repetition, ns=ns, wake_ns=wake_ns, input_tokens=input_tokens, exact=True, **allocator)
                rows.append(row); print('VLLM_SLEEP_SWITCH', json.dumps(row), flush=True)
                http(8200 + index, '/sleep?level=1', {})
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        for log in logs:
            log.close()
        result = dict(passed=len(rows) == 12 and all(r['exact'] for r in rows), boundary='vLLM HTTP/SSE loopback TCP, prompt text tokenization and fresh prefill included, max_tokens=1. RAM timing starts before wake_up HTTP; resident timing starts before generation HTTP. Level-1 backup bytes come from the allocator, exclude request-path copies and bus overhead. Wake wrapper writes its small accounting file before HTTP returns. This is not matched to ModelOS stock-prefill-snapshot internal decode timing; no ratio claimed.', rows=rows)
        (RUN / 'result.json').write_text(json.dumps(result, indent=2))


def main():
    spec = importlib.util.spec_from_file_location('linux_pair', REPO / 'serve/multi/linux-pair.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    source = inspect.getsource(module.guest).replace(str(paths['venvs'] / 'perf-sglang'), str(paths['venvs'] / 'perf-vllm')).replace('Linux pair failed', 'vLLM sleep baseline failed')
    exec(source, globals())
    guest()


if __name__ == '__main__':
    control() if '--guest' in sys.argv else main()
