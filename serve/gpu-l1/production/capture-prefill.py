#!/usr/bin/env python3
"""Add a 64-token production prefill frame, retaining the accepted B1 gate.

Stock reference guest only, with kernels lane's build-time capture.so preloaded.
No arithmetic is implemented here: reuse ProductionQwen's witnessed production
GEMM, Triton attention and helpers. Raw cubins and snapshots stay workspace-only.
"""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import aiohttp

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'serve/kernels'))
spec = importlib.util.spec_from_file_location('production_compose', REPO / 'serve/kernels/compose-prefill.py')
compose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compose)


async def reference(run, case):
    command = json.loads((REPO / 'results/perf/results/20261101T200049Z-sglang/server-command.json').read_text())
    if '--host' in command:
        command[command.index('--host') + 1] = '127.0.0.1'
    else:
        command += ['--host', '127.0.0.1']
    key = secrets.token_hex(32)
    command += ['--api-key', key]
    env = os.environ.copy()
    for name in ('LD_PRELOAD', 'MODELOS_KERNEL_CAPTURE', 'MODELOS_GRAPH_CAPTURE'):
        env.pop(name, None)
    server = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + key},
                                        timeout=aiohttp.ClientTimeout(total=600)) as session:
            deadline = time.monotonic() + 600
            unreachable = None
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'SGLang reference exited ({server.returncode}) before readiness: {unreachable}')
                if time.monotonic() > deadline:
                    raise TimeoutError(f'SGLang reference not ready after 600 s: {unreachable}')
                try:
                    async with session.get('http://127.0.0.1:8000/health', timeout=aiohttp.ClientTimeout(total=2)) as response:
                        if response.status == 200:
                            break
                        unreachable = f'health returned HTTP {response.status}'
                except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                    unreachable = repr(error)
                await asyncio.sleep(1)
            payload = {'model': 'perf', 'prompt': case['input_ids'], 'max_tokens': 1,
                       'temperature': 0, 'ignore_eos': True, 'return_token_ids': True,
                       'stream': True, 'stream_options': {'include_usage': True}}
            tokens = []
            async with session.post('http://127.0.0.1:8000/v1/completions', json=payload) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b'data: ') or line[6:].strip() == b'[DONE]':
                        continue
                    data = json.loads(line[6:])
                    for choice in data.get('choices', []):
                        tokens.extend(choice.get('token_ids') or [])
            assert tokens == case['output_ids'], (tokens, case['output_ids'])
            (run / 'sglang-64.json').write_text(json.dumps({'equal': True, 'output_ids': tokens}) + '\n')
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    run = Path(sys.argv[1])
    baseline = Path('/workspaces/serve/production/binding.json')
    snapshot = Path(json.loads(baseline.read_text())['snapshot'])
    cases = json.loads((snapshot / 'result.json').read_text())['cases']
    cases = [dict(c) for c in cases]
    timed = json.loads((REPO / 'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases']
    short = next(c for c in timed if len(c['input_ids']) == 64 and len(c['output_ids']) == 1)
    cases.append({'input_ids': short['input_ids'], 'output_ids': short['output_ids'], 'expected_ids': short['output_ids'], 'prefix_tokens': 0})
    runtime = compose.ProductionRuntime(run)
    model = compose.ProductionQwen(runtime)
    unique = {(len(c['input_ids']), c['prefix_tokens']): c for c in cases}
    for c in unique.values():
        model.prefill(c['input_ids'], c['prefix_tokens'])
        model.prefill(c['input_ids'], c['prefix_tokens'])
    for c in unique.values():
        model.prefill(c['input_ids'], c['prefix_tokens'], record=True)
    results = []
    for index, c in enumerate(cases):
        token = model.prefill(c['input_ids'], c['prefix_tokens'])
        output = [token]
        for pos in range(1, len(c['output_ids'])):
            token = model.step(token, len(c['input_ids']) + pos - 1)
            output.append(token)
        # The new shape is gated against SGLang below, not a different-precision
        # CPU expectation; the original six streams retain their exact gate.
        if index < len(cases) - 1:
            assert output == c['output_ids'], (index, output)
        results.append(dict(c, case=index, output_ids=output, exact=index < len(cases)-1))
        (run / 'result.json').write_text(json.dumps({'cases': results}, indent=2) + '\n')
        print('PRODUCTION_PREFILL_CASE', index, len(output), flush=True)
    asyncio.run(reference(run, results[-1]))
    results[-1]['exact'] = True
    (run / 'result.json').write_text(json.dumps({'cases': results}, indent=2) + '\n')
    print('PRODUCTION_PREFILL_GATE', sum(len(c['output_ids']) for c in results), flush=True)


if __name__ == '__main__':
    main()
