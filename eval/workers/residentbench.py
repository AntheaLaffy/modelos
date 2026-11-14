#!/usr/bin/env python3
"""Existing llama.cpp, resident expert bank and lazy PLE; measurement only."""
import argparse
import asyncio
import ctypes
import json
import mmap
import os
from pathlib import Path
import re
import random
import resource
import signal
import subprocess
import threading
import time

import aiohttp
import psutil
from bench import Meter, save, percentile, host_cpu_snapshot, host_cpu_result
from flashbench import snapshot, delta
from quality import PROMPTS

BASE = Path('/tmp/modelos-perf')
URL = 'http://127.0.0.1:8091'
QA = [
    ('What is 17 + 28?', '45'), ('What is 9 times 7?', '63'),
    ('What is 144 divided by 12?', '12'), ('What is 100 minus 37?', '63'),
    ('How many minutes are in two hours?', '120'),
    ('What is the smallest prime number?', '2'),
    ('What is the square of 13?', '169'), ('What is 3 cubed?', '27'),
    ('What is 25 percent of 80?', '20'), ('What is 2 + 4 + 8 + 16?', '30'),
    ('How many sides does a hexagon have?', '6'),
    ('What is the next number: 2, 4, 8, 16?', '32'),
]


def pageout_table(pid):
    """Cold-cache measurement control, only this guest engine's PLE mappings."""
    class IOVec(ctypes.Structure):
        _fields_ = [('base', ctypes.c_void_p), ('length', ctypes.c_size_t)]
    rows = []
    for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
        if not line.endswith('00002-of-00002.gguf'):
            continue
        start, end = [int(x, 16) for x in line.split()[0].split('-')]
        rows.append((start, end))
    assert rows, 'No native PLE mapping found; cannot label cache cold'
    handle = os.pidfd_open(pid)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    results = []
    try:
        for start, end in rows:
            vector = IOVec(start, end - start)
            # x86_64 process_madvise, MADV_PAGEOUT. Never advise expert VMAs.
            value = libc.syscall(ctypes.c_long(440), ctypes.c_int(handle),
                                 ctypes.byref(vector), ctypes.c_size_t(1),
                                 ctypes.c_int(21), ctypes.c_uint(0))
            results.append(dict(start=start, end=end, advised_bytes=value,
                                errno=ctypes.get_errno() if value < 0 else 0))
            assert value >= 0, results
    finally:
        os.close(handle)
    return results


def residency(path, ranges):
    """mincore observes file pages without faulting them into memory."""
    page = mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    total = present = 0
    with path.open('rb') as stream:
        for offset, length in ranges:
            start = offset // page * page
            end = (offset + length + page - 1) // page * page
            count = (end - start) // page
            address = libc.mmap(None, end - start, 0, 2, stream.fileno(), start)
            assert address != ctypes.c_void_p(-1).value, ctypes.get_errno()
            vector = (ctypes.c_ubyte * count)()
            try:
                assert libc.mincore(address, end - start, vector) == 0, ctypes.get_errno()
                present += sum(v & 1 for v in vector)
                total += count
            finally:
                libc.munmap(address, end - start)
    return {'pages': total, 'resident_pages': present, 'page_bytes': page}


async def post(session, path, body):
    async with session.post(URL + path, json=body) as response:
        value = await response.json()
        assert response.status == 200, value
        return value


async def request(session, prompt, count):
    body = dict(prompt=prompt, n_predict=count, temperature=0, seed=42,
                ignore_eos=True, cache_prompt=False, stream=True,
                return_tokens=True)
    sent = time.monotonic()
    encode_start = time.thread_time_ns()
    payload = json.dumps(body)
    encode_cpu_ns = time.thread_time_ns() - encode_start
    parse_cpu_ns = 0
    events = []
    tokens = []
    text = ''
    final = None
    first_text = None
    async with session.post(URL + '/completion', data=payload, headers={'Content-Type': 'application/json'}) as response:
        assert response.status == 200, await response.text() if response.status != 200 else ''
        async for line in response.content:
            if not line.startswith(b'data: '):
                continue
            parse_start = time.thread_time_ns()
            value = json.loads(line[6:])
            parse_cpu_ns += time.thread_time_ns() - parse_start
            ids = value.get('tokens', [])
            content = value.get('content', '')
            now = time.monotonic()
            if ids or content:
                events.append(now)
            if content and first_text is None:
                first_text = now
            tokens.extend(ids)
            text += content
            if value.get('stop'):
                final = value
    done = time.monotonic()
    assert final and final['tokens_predicted'] == count, final
    return dict(sent=sent, done=done, ttft_seconds=events[0] - sent,
                first_text_seconds=first_text - sent if first_text else None,
                events=events, tokens=tokens, text=text, final=final,
                json_encode_cpu_ns=encode_cpu_ns, sse_parse_cpu_ns=parse_cpu_ns)


async def run(args):
    variant = os.getenv('PERF_RESIDENT_VARIANT', 'iq2')
    iq2 = variant == 'iq2'
    q2 = variant == 'q2'
    mixed = variant == 'mixed'
    quality_only = os.getenv('PERF_RESIDENT_QUALITY_ONLY') == '1'
    quant = iq2 or q2 or mixed
    cpu_moe = 12 if iq2 or (mixed and quality_only) else 6 if q2 else 4 if mixed else 44
    load_mode = os.getenv('PERF_RESIDENT_LOAD_MODE', 'mmap+mlock') if iq2 else 'mlock' if q2 or mixed else 'mmap'
    assert load_mode in ('mmap+mlock', 'mlock', 'mmap')
    root = Path('/tmp/offload')
    directory = 'IQ2_XS' if iq2 else 'Q2_0' if q2 else 'mixed' if mixed else 'Qwen3.8-Flash-Next-bf16'
    model = next(root.glob(directory + '/*00001*.gguf'))
    if quant and not quality_only and os.getenv('PERF_TOOL') != 'nsys':
        fio_root = BASE / 'fio-root'
        fio_env = dict(os.environ)
        fio_env['LD_LIBRARY_PATH'] = str(fio_root / 'usr/lib/x86_64-linux-gnu') + ':' + str(fio_root / 'usr/lib/x86_64-linux-gnu/ceph')
        ple = next(root.glob(directory + '/*00002*.gguf'))
        for depth in (1, 32):
            command = [str(fio_root / 'usr/bin/fio'), '--name=readonly-ple-randread',
                       '--filename=' + str(ple), '--readonly', '--rw=randread', '--bs=4k',
                       '--direct=1', '--ioengine=libaio', '--iodepth=' + str(depth),
                       '--size=4G', '--time_based', '--runtime=15', '--randrepeat=1',
                       '--group_reporting', '--output-format=json']
            result = subprocess.run(command, capture_output=True, text=True, env=fio_env)
            save(args.out / f'fio-qd{depth}.json', dict(command=command, returncode=result.returncode,
                 stderr=result.stderr, result=json.loads(result.stdout) if result.returncode == 0 else result.stdout))
            assert result.returncode == 0, result.stderr
    binary = BASE / 'llama/llama-b12032/llama-server'
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = str(binary.parent) + ':' + str(BASE / 'llama/cudart-llama-b12032-bin-ubuntu-cuda-12.8-x64') + ':' + env.get('LD_LIBRARY_PATH', '')
    if q2 or (mixed and not quality_only):
        env['GGML_CUDA_DISABLE_GRAPHS'] = '1'
    before_limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if quant:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    cmd = [str(binary), '-m', str(model), '-lm', load_mode,
           '--lazy-mode', 'off' if q2 or (mixed and not quality_only) else 'on', '-ngl', '99', '--n-cpu-moe', str(cpu_moe),
           '--no-repack', '--fit', 'off', '-c', '16384' if iq2 else '1024' if q2 else '4096' if mixed else '2048',
           '-np', '4' if iq2 else '1', '-b', '64' if q2 else '128' if mixed else '512', '-ub', '16' if q2 else '8' if mixed else '128',
           '-t', '12', '-tb', '12' if iq2 or mixed else '24', '-fa', 'on', '--host', '127.0.0.1',
           '--port', '8091', '--no-webui', '--metrics', '--no-warmup',
           '--jinja', '--chat-template-kwargs', '{"enable_thinking":false}']
    if q2:
        index = cmd.index('--n-cpu-moe')
        del cmd[index:index+2]
        cmd += ['--override-tensor', r'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=CPU,blk\.5\.ffn_(gate|down)_exps\.weight=CPU,^token_embd\.weight$=CUDA0', '--threads-http', '4']
    if mixed and not quality_only:
        # Four CPU expert layers + PLE = 31.474 GB; CUDA holds 32.809 GB.
        # Short contexts leave room for runtime allocations on both devices.
        cmd += ['--override-tensor', r'^token_embd\.weight$=CUDA0', '--threads-http', '4']
    if iq2 or (mixed and quality_only):
        if os.getenv('PERF_RESIDENT_REPACK', '1') == '1':
            cmd.remove('--no-repack')
        cache_mib = int(os.getenv('PERF_RESIDENT_CACHE_MIB', '1024'))
        assert cache_mib in (0, 1024)
        cmd += ['--moe-cache-mib', str(cache_mib)]
    save(args.out / 'server-command.json', cmd)
    nsys_mode = os.getenv('PERF_TOOL') == 'nsys'
    if nsys_mode:
        nsys = BASE / 'nsys/opt/nvidia/nsight-systems/2026.3.2/target-linux-x64/nsys'
        cmd = [str(nsys), 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
               '--cpuctxsw=none', '--cuda-graph-trace=node', '--force-overwrite=true',
               '-o', str(args.raw / 'resident-nsys'), *cmd]
        env['NSYS_TMPDIR'] = str(args.raw / 'nsys-temp')
        Path(env['NSYS_TMPDIR']).mkdir(exist_ok=True)
        save(args.out / 'profile-command.json', cmd)
    save(args.out / 'boundary.json', dict(date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         machine='g485 / modelos-vfio / RTX 5090 VFIO', variant=variant,
         guest_ram_mib=32768, guest_vcpus=24, meminfo=Path('/proc/meminfo').read_text(),
         memlock_before=before_limit, memlock_after=resource.getrlimit(resource.RLIMIT_MEMLOCK),
         no_swap=Path('/proc/swaps').read_text(),
         native_env={'GGML_CUDA_DISABLE_GRAPHS': env.get('GGML_CUDA_DISABLE_GRAPHS')},
         connection_policy='New loopback TCP connection per HTTP request (force_close); included in submission-start TTFT',
         expert_storage='file-backed locked CPU weights' if load_mode == 'mmap+mlock' else 'allocated CPU buffers; source-file mincore is not tensor-buffer residency',
         ttft_boundary='Before JSON HTTP submission through first generated token ID or nonempty content; first visible text also recorded',
         prompt_boundary='Native /completion raw token IDs; client tokenization outside request; no chat template',
         quality_boundary='Fixed public arithmetic QA, native /apply-template with thinking disabled, eight greedy tokens; first integer exact match is narrow task accuracy',
         cache_boundary='drop_caches in guest only; private ext4 QEMU cache=none; mlocked CPU experts and GPU weights retained'))
    with (args.out / 'server.log').open('w') as log, Meter() as lifetime_meter:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        perf = None
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200),
                                             connector=aiohttp.TCPConnector(force_close=True)) as session:
                unreachable = None
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f'llama-server exited ({proc.returncode}) before readiness: {unreachable}; inspect server.log')
                    try:
                        async with session.get(URL + '/health', timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status == 200:
                                break
                            unreachable = f'health returned HTTP {r.status}'
                    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                        unreachable = repr(error)
                    await asyncio.sleep(1)
                children = [p.pid for p in psutil.Process(proc.pid).children(recursive=True) if p.name() == 'llama-server'] if nsys_mode else [proc.pid]
                assert len(children) == 1, children
                pid = children[0]
                save(args.out / 'loaded.json', snapshot(pid))
                (args.out / 'loaded-smaps.txt').write_text(Path(f'/proc/{pid}/smaps').read_text())
                if nsys_mode:
                    (args.raw / 'guest-kallsyms.txt').write_text(Path('/proc/kallsyms').read_text())
                    perf_cmd = [str(BASE / 'perf-root/usr/bin/perf'), 'record', '--clockid', 'mono', '-e', 'cpu-clock',
                                '-F', '99', '--call-graph', 'dwarf,8192', '-p', str(pid),
                                '-o', str(args.raw / 'cpu.data')]
                    perf_env = dict(env)
                    perf_env['LD_LIBRARY_PATH'] = str(BASE / 'perf-root/usr/lib/x86_64-linux-gnu')
                    save(args.out / 'cpu-profile-command.json', perf_cmd)
                    perf_log = (args.out / 'cpu-profile.log').open('w')
                    perf = subprocess.Popen(perf_cmd, stdout=perf_log, stderr=subprocess.STDOUT, env=perf_env)
                inventory = BASE / 'q53-research/iq2-shard1-tensors.json'
                ranges = []
                if quant and not quality_only:
                    if iq2:
                        rows = json.loads(inventory.read_text())['tensors']
                        ranges = [(r['file_offset'], r['padded_bytes']) for r in rows
                                  if r['category'] == 'experts' and int(re.search(r'blk\.(\d+)', r['name'])[1]) < cpu_moe]
                        save(args.out / 'expert-residency-loaded.json', residency(model, ranges))
                    # Same-path, uncached token IDs. Only output>1 runs decode forwards.
                    for length in ((64, 512, 2048) if iq2 or mixed else (64, 512)):
                        encoded = await post(session, '/tokenize', {'content': 'Memory placement determines which weights move. ' * (length // 4 + 8), 'add_special': False})
                        ids = encoded['tokens'][:length]
                        assert len(ids) == length
                        for batch in ((1, 4) if iq2 else (1,)):
                            warmup = await asyncio.gather(*(request(session, ids, 2) for _ in range(batch)))
                            save(args.out / f'warmup-{length}-b{batch}.json', warmup)
                            rng = random.Random(20261102 + length * 10 + batch)
                            measured_ids = [rng.randrange(1000, 12000) for _ in range(length)]
                            for cache in ('cold-guest-page-cache', 'warm-repeat'):
                                cache_control = None
                                if cache.startswith('cold'):
                                    cache_control = pageout_table(pid) if iq2 else None
                                    os.sync()
                                    Path('/proc/sys/vm/drop_caches').write_text('3\n')
                                label = f'{length}-16-b{batch}-{cache}'
                                before_res = residency(model, ranges) if iq2 else None
                                table_ranges = [(0, next(root.glob(directory + '/*00002*.gguf')).stat().st_size)]
                                table_res = residency(next(root.glob(directory + '/*00002*.gguf')), table_ranges) if iq2 else None
                                hb = host_cpu_snapshot(args)
                                before = snapshot(pid)
                                before['process_cpu_times'] = psutil.Process(pid).cpu_times()._asdict()
                                peak = {'rss_bytes': 0}
                                stop = threading.Event()
                                def sample():
                                    while not stop.is_set():
                                        peak['rss_bytes'] = max(peak['rss_bytes'], psutil.Process(pid).memory_info().rss)
                                        stop.wait(.1)
                                monitor = threading.Thread(target=sample, daemon=True)
                                monitor.start()
                                with Meter() as meter:
                                    start = time.monotonic()
                                    start_ns = time.time_ns()
                                    records = await asyncio.gather(*(request(session, measured_ids, 16) for _ in range(batch)))
                                    end_ns = time.time_ns()
                                    elapsed = time.monotonic() - start
                                measurements = meter.summary()
                                stop.set()
                                monitor.join()
                                after = snapshot(pid)
                                after['process_cpu_times'] = psutil.Process(pid).cpu_times()._asdict()
                                result = dict(shape=[length, 16], batch=batch, cache=cache,
                                              elapsed_seconds=elapsed, output_tokens_per_second=batch * 16 / elapsed,
                                              prompt_tokens_per_second=batch * length / elapsed,
                                              ttft_p50_ms=percentile([r['ttft_seconds'] * 1000 for r in records], .5),
                                              traffic_start_realtime_ns=start_ns, traffic_end_realtime_ns=end_ns,
                                              records=records, before=before, after=after,
                                              counters=delta(before, after), meter=measurements, peak=peak,
                                              expert_file_page_residency_before=before_res,
                                              input_ids=measured_ids, table_pageout=cache_control,
                                              table_residency_before=table_res,
                                              expert_file_page_residency_after=residency(model, ranges) if iq2 else None,
                                              smaps=Path(f'/proc/{pid}/smaps').read_text())
                                result.update(host_cpu_result(hb, host_cpu_snapshot(args), batch * 16))
                                result['faults'] = {key: sum(t[key] for t in after['threads']) - sum(t[key] for t in before['threads'])
                                                   for key in ('minor_faults', 'major_faults')}
                                save(args.out / (label + '.json'), result)
                                print('RESIDENT_CASE', label, elapsed, result['output_tokens_per_second'], flush=True)
                quality = []
                for question, expected in QA:
                    user = 'Answer the question with just the integer, without explanation. ' + question
                    rendered = await post(session, '/apply-template', {'messages': [{'role': 'user', 'content': user}]})
                    prompt = rendered['prompt']
                    encoded = await post(session, '/tokenize', {'content': prompt, 'add_special': False, 'parse_special': True})
                    result = await request(session, encoded['tokens'], 8)
                    match = re.search(r'-?\d+', result['text'])
                    quality.append(dict(question=question, prompt=prompt, input_ids=encoded['tokens'], expected=expected,
                                        extracted=match[0] if match else None,
                                        correct=bool(match and match[0] == expected), result=result))
                    save(args.out / 'quality.json', dict(variant=variant, records=quality,
                         limits='Twelve easy deterministic arithmetic/fact QA items, eight greedy tokens after native chat rendering with thinking disabled. Not general reasoning accuracy.'))
                generated = []
                for text in PROMPTS:
                    rendered = await post(session, '/apply-template', {'messages': [{'role': 'user', 'content': text}]})
                    encoded = await post(session, '/tokenize', {'content': rendered['prompt'], 'add_special': False, 'parse_special': True})
                    result = await request(session, encoded['tokens'], 16)
                    generated.append(dict(prompt=text, rendered=rendered['prompt'], input_ids=encoded['tokens'], result=result))
                    save(args.out / 'generation-quality.json', dict(variant=variant, records=generated,
                         limits='Twelve fixed public English/Chinese prompts, sixteen greedy ignore-EOS tokens. Token agreement measures perturbation, not task accuracy.'))
        finally:
            save(args.out / 'server-exit-before-cleanup.json', {'returncode': proc.poll()})
            if perf is not None:
                if perf.poll() is None:
                    perf.send_signal(signal.SIGINT)
                perf.wait(timeout=30)
                save(args.out / 'cpu-profile-exit.json', {'returncode': perf.returncode})
                perf_log.close()
            if proc.poll() is None:
                if nsys_mode and 'pid' in locals():
                    os.kill(pid, signal.SIGTERM)
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=120 if nsys_mode else 30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    save(args.out / 'lifetime-nvml.json', dict(boundary='NVML sampled from before engine launch through engine cleanup; peak includes load and quality, not a request-only energy interval', metrics=lifetime_meter.summary()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
