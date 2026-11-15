#!/usr/bin/env python3
"""Exact baseline server flags, captured launches, independent FP32 token checks."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get('MODELOS_BENCH_SOURCE', str(REPO/'eval/workers')))
from bench import request, prompts, summarize, cpu_tree, Meter

async def main():
    import aiohttp
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['capture', 'measure'])
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    phase = a.out/'phase'
    phase.write_text('startup')
    cmd = json.loads((REPO/'results/perf/results/20261101T200049Z-sglang/server-command.json').read_text())
    env = os.environ.copy()
    if a.mode == 'capture':
        env.update(MODELOS_KERNEL_CAPTURE=str(a.out), TRITON_ALWAYS_COMPILE='1',
                   MODELOS_GRAPH_CAPTURE='1',
                   TRITON_KERNEL_DUMP='1', TRITON_DUMP_DIR=str(a.out/'dump'),
                   PYTHONPATH=str(REPO/'serve/kernels'),
                   LD_PRELOAD='/workspaces/kernels/capture.so',
                   CUBLASLT_LOG_LEVEL='5', CUBLASLT_LOG_FILE=str(a.out/'cublaslt.log'),
                   CUBLAS_LOGINFO_DBG='1', CUBLAS_LOGTRACE_DBG='1',
                   CUBLAS_LOGDEST_DBG=str(a.out/'cublas.log'))
    (a.out/'server-command.json').write_text(json.dumps(cmd, indent=2)+'\n')
    checks = []
    with (a.out/'server.log').open('w') as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200)) as session:
                unreachable = None
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f'Server exited {server.returncode} before readiness: {unreachable}')
                    try:
                        async with session.get('http://127.0.0.1:8000/health', timeout=aiohttp.ClientTimeout(total=2)) as response:
                            if response.status == 200:
                                break
                            unreachable = f'health returned HTTP {response.status}'
                    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                        unreachable = repr(error)
                    await asyncio.sleep(1)
                async def run(ids, output):
                    value = await request(session, ids, output, 'sglang', time.monotonic())
                    if value['error']:
                        raise RuntimeError(value['error'])
                    return value
                for ids in prompts(4, 128):
                    await run(ids, 32)
                short = json.loads((REPO/'docs/minimal-serve/reference.json').read_text())['cases']
                long = json.loads((REPO/'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases']
                for group, cases in [('short', short), ('128-128', [x for x in long if x['shape']==[128,128]][:4])]:
                    phase.write_text('check-'+group)
                    for index, case in enumerate(cases):
                        result = await run(case['input_ids'], len(case['output_ids']))
                        got = result['output_ids']
                        expected = case['output_ids']
                        if len(got) != len(expected) or any(not isinstance(x,int) for x in got):
                            raise RuntimeError(f'Authoritative token IDs unavailable: {group} case {index}: {got[:8]}')
                        prefix = next((i for i, (x,y) in enumerate(zip(got, expected)) if x != y), min(len(got),len(expected)))
                        checks.append({'group': group, 'case': index, 'input_ids': case['input_ids'],
                                       'expected': expected, 'actual': got, 'matching_prefix': prefix,
                                       'equal': got == expected, 'timed_request': result})
                        (a.out/'token-checks.json').write_text(json.dumps(checks, indent=2)+'\n')
                        print('KERNEL_TOKEN_CHECK', group, index, prefix, len(expected), flush=True)
                rows = []
                for length, output, batch in [(128,128,1), (128,128,4), (64,1,1), (64,1,4)]:
                    phase.write_text(f'{length}-{output}-b{batch}')
                    for repeat in range(1 if a.mode=='capture' else 3):
                        inputs = prompts(batch if a.mode=='capture' else max(32,batch*2), length, seed=20261102+len(rows))
                        before=cpu_tree(server.pid)
                        client_cpu=time.process_time()
                        with Meter() as meter:
                            start=time.monotonic()
                            results=[]
                            for offset in range(0,len(inputs),batch):
                                due=time.monotonic()
                                results += await asyncio.gather(*(request(session, ids, output, 'sglang', due) for ids in inputs[offset:offset+batch]))
                            elapsed=time.monotonic()-start
                        row=summarize(results,elapsed,meter,before,cpu_tree(server.pid),time.process_time()-client_cpu,output)
                        row.update(prompt_tokens=length,requested_output_tokens=output,batch=batch,repeat=repeat,
                                   instrumentation=a.mode, prompt_seed=20261102+len(rows))
                        rows.append(row)
                        (a.out/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
                        with (a.out/'requests.jsonl').open('a') as f:
                            f.write(json.dumps({'row':len(rows)-1,'requests':results})+'\n')
                        print('KERNEL_CELL',length,output,batch,repeat,row['tokens_per_second'],flush=True)
                (a.out/'result.json').write_text(json.dumps({'complete':True,'mode':a.mode,
                    'all_equal':all(x['equal'] for x in checks),
                    'short_tokens_equal':sum(sum(x==y for x,y in zip(c['actual'],c['expected'])) for c in checks if c['group']=='short'),
                    'short_tokens':sum(len(c['expected']) for c in checks if c['group']=='short')},indent=2)+'\n')
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid,signal.SIGKILL)
                    server.wait()

if __name__ == '__main__':
    asyncio.run(main())
