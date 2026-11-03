#!/usr/bin/env python3
"""One bounded, authenticated, guest-loopback SGLang HTTP reference batch."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import aiohttp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, '/workspaces/kernels/20261102T045851Z-measure')
from bench import request


async def main():
    run = Path(sys.argv[1])
    composed = json.loads((run / 'result.json').read_text())['cases'][0]
    batch = composed['batch_size']
    inputs = composed['input_ids']
    inputs = [inputs[i * 128:(i + 1) * 128] for i in range(batch)]
    command = json.loads((REPO / 'docs/perf/results/20261101T200049Z-sglang/server-command.json').read_text())
    if '--host' in command:
        command[command.index('--host') + 1] = '127.0.0.1'
    else:
        command += ['--host', '127.0.0.1']
    key = secrets.token_hex(32)
    command += ['--api-key', key]
    environment = os.environ.copy()
    for name in ('LD_PRELOAD', 'MODELOS_KERNEL_CAPTURE', 'MODELOS_GRAPH_CAPTURE',
                 'TRITON_ALWAYS_COMPILE', 'TRITON_KERNEL_DUMP', 'TRITON_DUMP_DIR'):
        environment.pop(name, None)
    # No command or server log can retain the temporary credential.
    server = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + key},
                                        timeout=aiohttp.ClientTimeout(total=1200)) as client:
            deadline = time.monotonic() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError('SGLang reference exited: %d' % server.returncode)
                if time.monotonic() > deadline:
                    raise TimeoutError('SGLang reference startup')
                try:
                    async with client.get('http://127.0.0.1:8000/health', timeout=aiohttp.ClientTimeout(total=2)) as response:
                        if response.status == 200:
                            break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(1)
            due = time.monotonic()
            outputs = await asyncio.gather(*(request(client, ids, 128, 'sglang', due) for ids in inputs))
            assert all(not r['error'] for r in outputs), [r['error'] for r in outputs]
            ids = sum([r['output_ids'] for r in outputs], [])
            assert len(ids) == batch * 128
            result = {'batch_size': batch, 'precision': 'BF16', 'boundary': 'SGLang 0.5.23 HTTP loopback in stock guest',
                      'output_ids': ids, 'composed_equal': ids == composed['output_ids'],
                      'matching_tokens': sum(a == b for a, b in zip(ids, composed['output_ids']))}
            (run / 'sglang-reference.json').write_text(json.dumps(result, indent=2) + '\n')
            print('SGLANG_BATCH_TOKEN_GATE', batch, result['composed_equal'], result['matching_tokens'], len(ids), flush=True)
            if not result['composed_equal']:
                raise RuntimeError('Production composition differs from SGLang at this batch')
    finally:
        # Exact cleanup: terminate the isolated process group, then kill only
        # that group if it fails to exit. Guest shutdown is the final boundary.
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


if __name__ == '__main__':
    asyncio.run(main())
