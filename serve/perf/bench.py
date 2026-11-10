#!/usr/bin/env python3
"""Real local serving traffic and eager control; no inferred performance numbers."""
import argparse
import asyncio
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time

import psutil
from metrics import request_metrics, contract_metrics

MODEL = os.getenv('PERF_MODEL', '/workspaces/models/qwen3-0.6b/hf')

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def percentile(values, q):
    if not values: return None
    v = sorted(values)
    return v[max(0, math.ceil(q * len(v)) - 1)]

class Meter:
    """NVML samples cover the measured interval, not startup or warmup."""
    def __init__(self):
        self.rows = []
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
    def __enter__(self):
        def poll():
            try:
                import pynvml as nv
                nv.nvmlInit()
                h = nv.nvmlDeviceGetHandleByIndex(0)
                while True:
                    row = {'t': time.monotonic()}
                    for key, fn in [('power_w', lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                                    ('memory_used_bytes', lambda: nv.nvmlDeviceGetMemoryInfo(h).used),
                                    ('gpu_util_percent', lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
                                    ('pcie_rx_kb_s', lambda: nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_RX_BYTES)),
                                    ('pcie_tx_kb_s', lambda: nv.nvmlDeviceGetPcieThroughput(h,nv.NVML_PCIE_UTIL_TX_BYTES)),
                                    ('energy_mj', lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h))]:
                        try: row[key] = fn()
                        except nv.NVMLError: row[key] = None
                    self.rows.append(row)
                    self.ready.set()
                    if self.stop.is_set(): break
                    self.stop.wait(.05)
            except Exception as exc:
                self.error = repr(exc)
                self.ready.set()
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        self.ready.wait()
        return self
    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
    def summary(self):
        r = self.rows
        joules = None
        boundary = None
        if len(r) > 1:
            if r[0]['energy_mj'] is not None and r[-1]['energy_mj'] is not None:
                joules = (r[-1]['energy_mj'] - r[0]['energy_mj']) / 1000
                boundary = 'NVML board total-energy counter; first through last sample'
            elif all(x['power_w'] is not None for x in r):
                joules = sum((b['t'] - a['t']) * (b['power_w'] + a['power_w']) / 2 for a, b in zip(r, r[1:]))
                boundary = 'NVML board power trapezoidal integration; first through last sample'
        util = [x['gpu_util_percent'] for x in r if x.get('gpu_util_percent') is not None]
        traffic={}
        for direction in ('rx','tx'):
            key=f'pcie_{direction}_kb_s'
            traffic[f'pcie_{direction}_integrated_kb']=sum((b['t']-a['t'])*(b[key]+a[key])/2 for a,b in zip(r,r[1:])) if len(r)>1 and all(x.get(key) is not None for x in r) else None
        return {**traffic,'pcie_boundary':'NVML device-wide RX/TX KB/s (20-ms hardware windows), sampled every 50 ms, trapezoidal integral in reported KB; not an exact cumulative byte counter or memcpy-only metric',
                'vram_used_peak_bytes':max((x['memory_used_bytes'] for x in r if x.get('memory_used_bytes') is not None),default=None),
                'board_joules': joules, 'energy_boundary': boundary, 'sample_count': len(r),
                'sample_seconds': r[-1]['t'] - r[0]['t'] if len(r) > 1 else None,
                'sample_first_monotonic': r[0]['t'] if r else None,
                'sample_last_monotonic': r[-1]['t'] if r else None,
                'nvml_gpu_util_mean_percent': sum(util) / len(util) if util else None,
                'gpu_busy_fraction': None, 'gpu_busy_note': 'Use experiments/profile-analysis/trace.py for kernel/memcpy interval union; NVML util is coarse',
                'error': self.error}

def cpu_tree(pid):
    """User+system CPU of a server and the children alive to be read."""
    try: procs = [psutil.Process(pid)] + psutil.Process(pid).children(recursive=True)
    except psutil.Error as error:
        print('PERF_CPU_TREE_UNREADABLE pid=%s error=%r' % (pid, error), flush=True)
        return None
    total = 0
    for p in procs:
        try:
            t = p.cpu_times()
            total += t.user + t.system
        except psutil.Error as error:
            # A member that exited during the cell keeps the CPU it had; say
            # which one is missing instead of dropping it silently.
            print('PERF_CPU_TREE_UNREADABLE pid=%s error=%r' % (p.pid, error), flush=True)
    return total

def prompts(n, length, shared=False, seed=20261101):
    rng = random.Random(seed)
    common = [rng.randrange(1000, 12000) for _ in range(length)]
    return [common[:-1] + [1000 + i] if shared else [rng.randrange(1000, 12000) for _ in range(length)] for i in range(n)]

def host_cpu_snapshot(args):
    """Bracket cells with a host counter, without assuming guest/host clock sync."""
    if os.getenv('PERF_HOST_CPU')!='1':return None
    identifier=str(time.time_ns());begin=time.monotonic()
    print('PERF_HOST_CPU '+identifier,flush=True)
    response=args.raw/f'host-cpu-{identifier}.json'
    while not response.exists():
        if time.monotonic()-begin>10:raise RuntimeError('Host QEMU CPU counter did not reply')
        time.sleep(.005)
    value=json.loads(response.read_text())
    if value.get('error'):raise RuntimeError(value['error'])
    assert value['id']==identifier
    value['guest_round_trip_seconds']=time.monotonic()-begin
    return value

def host_cpu_result(before,after,tokens):
    if before is None or after is None:return {'host_qemu_cpu_seconds_per_output_token':None}
    seconds=after['cpu_seconds']-before['cpu_seconds']
    assert seconds>=0 and before['pid']==after['pid']
    return {'host_qemu_cpu_seconds':seconds,
            'host_qemu_window_seconds':(after['host_sample_monotonic_ns']-before['host_sample_monotonic_ns'])/1e9,
            'host_qemu_cpu_seconds_per_output_token':seconds/tokens if tokens else None,
            'host_qemu_cpu_counter_before':before,'host_qemu_cpu_counter_after':after,
            'host_cpu_boundary':'physical QEMU process user+system CPU, includes guest server/client/kernel/monitor and KVM; excludes outer controller, other host processes and boot/warmup; includes bracketing rendezvous overhead'}

async def request(session, ids, output, backend, due):
    await asyncio.sleep(max(0, due - time.monotonic()))
    start = time.monotonic()
    body = {'model': MODEL if backend == 'trtllm' else 'perf', 'prompt': ids, 'max_tokens': output, 'temperature': 0,
            'stream': True, 'return_token_ids': True, 'stream_options': {'include_usage': True}}
    if backend == 'trtllm':
        body.pop('return_token_ids')
        body['detokenize'] = False
    body['ignore_eos'] = True
    times, token_ids, counts, usage = [], [], [], None
    error = None
    trace={};encode_start=time.thread_time_ns();payload=json.dumps(body)
    encode_cpu_ns=time.thread_time_ns()-encode_start;parse_cpu_ns=0
    try:
        async with session.post('http://127.0.0.1:8000/v1/completions', data=payload,
                headers={'Content-Type':'application/json'},trace_request_ctx=trace) as response:
            if response.status != 200: raise RuntimeError(f'HTTP {response.status}: ' + (await response.text())[:1000])
            # aiohttp iteration yields complete newline-delimited SSE lines.
            async for line in response.content:
                if not line.startswith(b'data: '): continue
                payload = line[6:].strip()
                if payload == b'[DONE]': break
                parse_start=time.thread_time_ns();d = json.loads(payload)
                parse_cpu_ns+=time.thread_time_ns()-parse_start
                if d.get('usage'): usage = d['usage']
                for c in d.get('choices', []):
                    lp = c.get('logprobs') or {}
                    tokens = c.get('token_ids') or lp.get('tokens') or []
                    if tokens:
                        times.append(time.monotonic()); counts.append(len(tokens)); token_ids.extend(tokens)
                    elif c.get('text'):
                        times.append(time.monotonic()); counts.append(None)
    except Exception as exc: error = repr(exc)
    done = time.monotonic()
    exact = bool(times) and all(c == 1 for c in counts)
    itls = [b - a for a, b in zip(times, times[1:])] if exact else []
    ntokens = (usage or {}).get('completion_tokens')
    if ntokens is None and counts and all(x is not None for x in counts): ntokens = sum(counts)
    if ntokens is None: error = error or 'No authoritative output token count'
    if ntokens != sum(x or 0 for x in counts): exact = False; itls = []
    return request_metrics({'due': due, 'sent': start, 'done': done,
            'client_dispatch_delay_seconds': start - due, 'itl_seconds': itls,
            'stream_event_times': times, 'stream_event_token_counts': counts,
            'exact_single_token_events': exact, 'output_tokens': ntokens, 'usage': usage,
            'error': error,'output_ids':token_ids,'client_json_encode_cpu_ns':encode_cpu_ns,'client_sse_json_parse_cpu_ns':parse_cpu_ns,
            'client_trace':trace},output)

async def serving(args):
    import aiohttp
    python = str(Path(os.sys.executable))
    if args.backend == 'vllm':
        cmd = [python, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
               '--served-model-name', 'perf', '--host', '127.0.0.1', '--port', '8000',
               '--dtype', 'bfloat16', '--max-model-len', '2048', '--max-num-seqs', '128',
               '--gpu-memory-utilization', '0.85', '--max-num-batched-tokens', os.getenv('PERF_TOKEN_BUDGET', '8192')]
        cmd += ['--profiler-config', json.dumps({'profiler':'torch','torch_profiler_dir':str(args.raw/'profile')})]
    elif args.backend == 'sglang':
        cmd = [python, '-m', 'sglang.launch_server', '--model-path', MODEL, '--served-model-name', 'perf',
               '--host', '127.0.0.1', '--port', '8000', '--dtype', 'bfloat16', '--context-length', '2048',
               '--mem-fraction-static', '0.85', '--max-running-requests', '128',
               '--chunked-prefill-size', os.getenv('PERF_TOKEN_BUDGET', '8192')]
        attention=os.getenv('PERF_ATTENTION', 'auto')
        if attention == 'xqa': cmd += ['--decode-attention-backend', 'trtllm_mha', '--page-size', '64']
        elif attention == 'triton': cmd += ['--attention-backend', 'triton']
    else:
        cmd = [str(Path(python).parent / 'trtllm-serve'), MODEL, '--host', '127.0.0.1', '--port', '8000',
               '--backend', 'pytorch', '--max_batch_size', '128', '--max_num_tokens', os.getenv('PERF_TOKEN_BUDGET', '8192'),
               '--max_seq_len', '2048', '--enable_chunked_prefill']
    save(args.out / 'server-command.json', cmd)
    with (args.out / 'server.log').open('w') as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
                unreachable = None
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f'Server exited {server.returncode} before readiness: {unreachable}; see server.log')
                    try:
                        async with session.get('http://127.0.0.1:8000/health', timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status == 200: break
                            unreachable = f'health returned HTTP {r.status}'
                    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                        unreachable = repr(error)
                    await asyncio.sleep(1)
                for ids in prompts(4, 128):
                    warm = await request(session, ids, 32, args.backend, time.monotonic())
                    if warm['error']: raise RuntimeError(warm['error'])
                rows = []
                profile_only=os.getenv('PERF_PROFILE_ONLY') == '1'
                shapes = [] if profile_only else [(32, 32), (128, 128), (512, 128)]
                for length, output in shapes:
                    for batch in (1, 4, 16, 64):
                        for repeat in range(3):
                            n = max(32, batch * 2)
                            inputs = prompts(n, length, seed=20261102+len(rows))
                            host_before=host_cpu_snapshot(args)
                            before = cpu_tree(server.pid)
                            client_cpu = time.process_time()
                            with Meter() as meter:
                                start = time.monotonic()
                                results = []
                                for offset in range(0, n, batch):
                                    due = time.monotonic()
                                    results += await asyncio.gather(*(request(session, ids, output, args.backend, due) for ids in inputs[offset:offset+batch]))
                                elapsed = time.monotonic() - start
                            row = summarize(results, elapsed, meter, before, cpu_tree(server.pid), time.process_time() - client_cpu,output)
                            row.update(host_cpu_result(host_before,host_cpu_snapshot(args),row['output_tokens']))
                            row.update(prompt_tokens=length, requested_output_tokens=output, batch=batch, repeat=repeat, load='closed-loop synchronized batches', prompt_seed=20261102+len(rows), prefix_state='unique random token IDs per cell; backend default prefix cache retained')
                            rows.append(row)
                            with (args.raw / 'requests.jsonl').open('a') as f:
                                f.write(json.dumps({'row': len(rows)-1, 'requests': results}) + '\n')
                            save(args.out / 'metrics.json', rows)
                            print('PERF_ROW', json.dumps(row), flush=True)
                # Fixed offered loads include all waiting time, with no client semaphore.
                for rate in (() if profile_only else (8, 32, 128)):
                    host_before=host_cpu_snapshot(args)
                    before = cpu_tree(server.pid); client_cpu = time.process_time();start = time.monotonic()
                    with Meter() as meter:
                        results = await asyncio.gather(*(request(session, ids, 128, args.backend, start+i/rate) for i, ids in enumerate(prompts(128, 128))))
                    row = summarize(results, time.monotonic()-start, meter, before, cpu_tree(server.pid), time.process_time()-client_cpu,128,rate)
                    row.update(host_cpu_result(host_before,host_cpu_snapshot(args),row['output_tokens']))
                    row.update(prompt_tokens=128, requested_output_tokens=128, offered_requests_per_second=rate, load='open-loop equally spaced arrivals')
                    rows.append(row)
                    with (args.raw / 'requests.jsonl').open('a') as f: f.write(json.dumps({'row':len(rows)-1,'requests':results})+'\n')
                    save(args.out / 'metrics.json', rows)
                if args.backend == 'vllm' or (args.backend == 'sglang' and profile_only):
                    # Profile separately: instrumented numbers never enter the latency matrix.
                    options={'output_dir':str(args.raw/'profile'),'activities':['CPU','GPU'],'with_stack':False} if args.backend=='sglang' else None
                    async with session.post('http://127.0.0.1:8000/start_profile',json=options) as r:
                        profile_started = r.status == 200
                    if profile_started:
                        await request(session, prompts(1, 128,seed=20262345)[0], 32, args.backend, time.monotonic())
                        async with session.post('http://127.0.0.1:8000/stop_profile') as r: await r.read()
                    save(args.out / 'profile-status.json', {'started': profile_started,'prompt_tokens':128,'output_tokens':32,'prompt_seed':20262345,'native_prefix_cache':'fresh prompt seed'})
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try: server.wait(timeout=30)
                except subprocess.TimeoutExpired: os.killpg(server.pid, signal.SIGKILL); server.wait()

def summarize(results, elapsed, meter, cpu0, cpu1, client_cpu, output, offered_rps=None):
    total = sum(r['output_tokens'] or 0 for r in results if not r['error'])
    itl = [v for r in results for v in r['itl_seconds']]
    energy = meter.summary()
    cpu = cpu1 - cpu0 if cpu0 is not None and cpu1 is not None else None
    row={'elapsed_seconds': elapsed, 'requests': len(results), 'output_tokens': total,
            'tokens_per_second': total / elapsed, 'requests_per_second': len(results) / elapsed,
            'drain_inclusive_output_tokens_per_second':total/elapsed,
            'itl_p50_seconds': percentile(itl, .5), 'itl_p99_seconds': percentile(itl, .99),
            'itl_observations': len(itl), 'exact_itl_requests': sum(r['exact_single_token_events'] for r in results),
            'errors': sum(bool(r['error']) for r in results), 'server_cpu_seconds': cpu,
            'server_cpu_seconds_per_output_token': cpu / total if cpu is not None and total else None,
            'client_cpu_seconds': client_cpu, 'energy': energy,
            'tokens_per_board_joule': total / energy['board_joules'] if energy['board_joules'] and total else None}
    row.update(contract_metrics(results,elapsed,output,offered_rps))
    return row

def eager(args):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    rows = []
    for length, output in ([(128, 128)] if args.backend == 'profile' else [(32, 32), (128, 128), (512, 128)]):
        for batch in ((1,) if args.backend == 'profile' else (1, 4, 16, 64)):
            x = torch.tensor(prompts(batch, length), device='cuda')
            def generate(measure=False):
                ids = x; past = None; stamps = []; result = []
                for step in range(output):
                    y = model(input_ids=ids, past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = y.past_key_values
                    ids = y.logits[:, -1].argmax(-1, keepdim=True)
                    # Copy only emitted IDs; includes CPU delivery and synchronization.
                    result.append(ids.cpu().tolist())
                    stamps.append(time.monotonic())
                return stamps, result
            with torch.inference_mode():
                generate()
                for repeat in range(3):
                    host_before=host_cpu_snapshot(args)
                    with Meter() as meter:
                        cpu = time.process_time(); start = time.monotonic()
                        stamps, result = generate()
                        elapsed = time.monotonic()-start
                    itl = [b-a for a,b in zip(stamps,stamps[1:])]
                    energy = meter.summary()
                    rows.append({'prompt_tokens': length, 'requested_output_tokens':output, 'batch':batch,'repeat':repeat,
                                 'elapsed_seconds':elapsed,'output_tokens':batch*output,'tokens_per_second':batch*output/elapsed,
                                 'ttft_seconds':stamps[0]-start,'itl_p50_seconds':percentile(itl,.5),'itl_p99_seconds':percentile(itl,.99),
                                 'cpu_seconds_per_output_token':(time.process_time()-cpu)/(batch*output),'energy':energy,
                                 'slo_goodput_tokens_per_second':batch*output/elapsed if stamps[0]-start<=1 and max(itl)<=.05 else 0,
                                 'tokens_per_board_joule':batch*output/energy['board_joules'] if energy['board_joules'] else None,
                                 'output_ids_raw':str(args.raw / 'eager-output.jsonl')})
                    rows[-1].update(host_cpu_result(host_before,host_cpu_snapshot(args),batch*output))
                    with (args.raw / 'eager-output.jsonl').open('a') as f:
                        f.write(json.dumps({'row':len(rows)-1,'output_ids':result})+'\n')
                    save(args.out / 'metrics.json', rows)
                    print('PERF_EAGER', length,batch,repeat,rows[-1]['tokens_per_second'],flush=True)
                if args.backend == 'profile' and batch == 1 and length == 128:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                        generate()
                    prof.export_chrome_trace(str(args.raw / 'eager-trace.json'))
    save(args.out / 'eager-boundary.json', {'dtype':'BF16 weights/activations; framework default reductions',
        'boundary':'warm Python model(input_ids) + greedy argmax + D2H IDs; eager attention; no HTTP or production scheduler',
        'correctness':'Actual emitted IDs retained; not qualified against FP32 L1 golden suite'})

if __name__ == '__main__':
    print('PERF_PYTHON_STARTED', flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    args = parser.parse_args()
    versions = {}
    for name in ('torch','transformers','vllm','sglang','tensorrt_llm','triton','flashinfer-python','nvidia-cuda-runtime','nvidia-cuda-nvcc'):
        try: versions[name] = md.version(name)
        except md.PackageNotFoundError: versions[name] = None
    save(args.out / 'environment.json', {'versions':versions,'python':os.sys.version,
         'cuda_home':os.getenv('CUDA_HOME'),
         'actual_nvcc':subprocess.run([os.getenv('CUDA_HOME','/usr/local/cuda')+'/bin/nvcc','--version'],capture_output=True,text=True).stdout if Path(os.getenv('CUDA_HOME','/usr/local/cuda')+'/bin/nvcc').is_file() else None,
         'kernel':os.uname().release, 'cpu':Path('/proc/cpuinfo').read_text().splitlines()[:28],
         'model_config':json.loads(Path(MODEL,'config.json').read_text()),
         'nvidia_smi':subprocess.run(['nvidia-smi','-q'],capture_output=True,text=True,timeout=90).stdout,
         'slo':{'ttft_seconds':1,'max_single_token_itl_seconds':.05},
         'percentiles':'nearest-rank, all observed requests/tokens; finite tails, no confidence interval implied'})
    print('PERF_ENVIRONMENT_RECORDED', flush=True)
    if args.backend == 'l1':
        from l1 import run
        run(args)
    elif args.backend == 'megakernel':
        from megakernel import run
        run(args)
    elif args.backend in ('eager','profile'): eager(args)
    elif os.getenv('PERF_SUITE') in ('path','offload','prefill','quality'):
        from pathbench import serving as path_serving
        asyncio.run(path_serving(args))
    else: asyncio.run(serving(args))
