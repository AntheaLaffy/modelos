#!/usr/bin/env python3
"""Measure the unchanged pinned Strata engine; raw data stays outside Git.

Matrix and quality use StrataEngine's native token-ID pipe (no TCP or
tokenizer in the timed interval). The separate upstream suite uses Strata's
unchanged HTTP Service and tools/strata_bench.py. Never compare the boundaries.
"""
import argparse
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def text_prompts(tok, length, clients, cell, preparer):
    """Exact total length after production chat rendering/tokenization."""
    from serve.server import openai_to_messages
    def encoded(text):
        request = {'messages': [{'role': 'user', 'content': text}], 'temperature': 0,
                   'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False}}
        messages, tools, kwargs = openai_to_messages(request)
        return preparer.encode_prompt(messages, tools, kwargs, store=False)
    sequence = tok.encode('Memory placement determines which weights move. '*(length+8))
    # The production HTTP frontend stops at its EOG IDs even when the native
    # engine's stop gate is disabled. Ask for enough real text to reach the
    # output gate, instead of patching the server or counting requested tokens.
    task = '\nTask: Write the integers from 1 to 1000 in order, one per line. Start at 1 now and continue without explanation.'
    result, used = [], set()
    for index in range(clients):
        for first in range(1000+cell*64+index*8, 1000+cell*64+index*8+64):
            if first in used:
                continue
            prefix = f'Request {first}. Context:\n'
            overhead = len(encoded(prefix+task))
            for adjustment in range(-8, 9):
                count = length-overhead+adjustment
                assert count > 0
                text = prefix+tok.decode(sequence[:count])+task
                if not text.isascii():
                    continue
                ids = encoded(text)
                if len(ids) == length:
                    result.append({'text': text, 'input_ids': ids})
                    used.add(first)
                    break
            else:
                continue
            break
        else:
            raise ValueError('could not construct exact-length canonical chat text')
    return result


def counters():
    fields = Path('/sys/block/vda/stat').read_text().split()
    mem = dict((k, int(v.split()[0]) * 1024) for k, v in
               (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines()))
    return {'disk_read_bytes': int(fields[2]) * 512,
            'disk_busy_ms': int(fields[9]), 'mem_available_bytes': mem['MemAvailable'],
            'mem_total_bytes': mem['MemTotal'], 'swap_total_bytes': mem['SwapTotal']}


class Meter:
    """Sample RSS and whole-board VRAM; do not equate either to expert bytes."""
    def __init__(self, pid):
        self.pid = pid
        self.stop = threading.Event()
        self.samples = []
        self.nv = ctypes.CDLL('/usr/lib/libnvidia-ml.so.1')
        assert self.nv.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        assert self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)) == 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        class Memory(ctypes.Structure):
            _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong),
                        ('used', ctypes.c_ulonglong)]
        while not self.stop.is_set():
            try:
                m = Memory()
                assert self.nv.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(m)) == 0
                status = Path(f'/proc/{self.pid}/status').read_text()
                match = re.search(r'^VmRSS:\s+(\d+)', status, re.M)
                if match is None:  # exited or OOM-killed between the proc reads
                    break
                rss = int(match[1]) * 1024
                self.samples.append({'time': time.monotonic(), 'rss_bytes': rss,
                                     'vram_used_bytes': m.used, **counters()})
            except (FileNotFoundError, AssertionError):
                break
            self.stop.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.nv.nvmlShutdown()

    def result(self):
        assert self.samples, 'no resource samples'
        return {'rss_peak_bytes': max(x['rss_bytes'] for x in self.samples),
                'vram_peak_bytes': max(x['vram_used_bytes'] for x in self.samples),
                'guest_available_min_bytes': min(x['mem_available_bytes'] for x in self.samples),
                'sample_period_s': 0.1}


def request(engine, ids, count, barrier=None, sampling=None):
    if barrier:
        barrier.wait()
    begin = time.monotonic()
    output, first = [], None
    for token in engine.generate(ids, count, sampling or {'temperature': 0, 'seed': 42}, threading.Event()):
        if token is not None:
            if first is None:
                first = time.monotonic()
            output.append(token)
    end = time.monotonic()
    assert len(output) == count, f'token gate: wanted {count}, got {len(output)}'
    return {'input_ids': ids, 'output_ids': output, 'ttft_s': first - begin,
            'elapsed_s': end - begin, 'started': begin, 'ended': end,
            'native': dict(engine.last), 'reused': engine.reused}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state', type=Path, default=Path('/workspaces/build/core-strata'))
    p.add_argument('--model', type=Path, default=Path('/model'))
    p.add_argument('--model-config', type=Path, help='prepared public GGUF paths and precision, no engine changes')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('http', 'http-quality', 'matrix', 'quality', 'upstream'), default='matrix')
    p.add_argument('--ram-budget', type=float)
    p.add_argument('--slot-context', type=int, default=65536)
    p.add_argument('--context', type=int, default=262144)
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('--activity', action='store_true', help='separate instrumented CUPTI account, not baseline latency')
    p.add_argument('--kernel-capture', action='store_true', help='CUPTI launch capture of the engine, not a performance run')
    p.add_argument('--engine-path', type=Path, help='separate source-built control/capture; never the packaged baseline')
    p.add_argument('--capture', action='store_true', help='segmented recorder, not a performance run')
    p.add_argument('--capture-window', action='store_true', help='pre/post image of one solo verify graph')
    p.add_argument('--window-target', choices=('first','decode','prefill-decode','mtp','rows'), default='first')
    p.add_argument('--prompt-ids', type=Path, help='matrix: one request with these input IDs (JSON list)')
    p.add_argument('--output-tokens', type=int, default=16)
    p.add_argument('--recorder', type=Path)
    p.add_argument('--initial-state', action='store_true')
    p.add_argument('--ssd-gbps', type=float, help='production planner override after measuring the local disk')
    p.add_argument('--unbuffered', type=int, choices=(0, 1), help='production STRATA_UNBUFFERED_LOAD override')
    p.add_argument('--prefill', type=int, help='production prompt chunk, one-variable control for the measured shape')
    p.add_argument('--resident-required', action='store_true', help='reject runtime expert-file reads')
    p.add_argument('--headroom-gib', type=float)
    p.add_argument('--shape', action='append', help='HTTP input:output:concurrency; shapes in one resident-control guest')
    p.add_argument('--length', type=int, choices=(64, 128, 2048), action='append')
    p.add_argument('--clients', type=int, choices=(1, 4), action='append')
    p.add_argument('--cache-mode', choices=('warm', 'both'), default='warm')
    p.add_argument('--reference-dir', type=Path)
    p.add_argument('--quality-kind', choices=('both', 'qa', 'generation'), default='both')
    a = p.parse_args()
    assert not a.capture_window or a.capture
    assert not a.initial_state or a.capture_window
    if a.activity:
        schedstats = Path('/proc/sys/kernel/sched_schedstats')
        assert schedstats.exists(), 'scheduler accounting unavailable in this stock kernel'
        schedstats.write_text('1\n')
        assert schedstats.read_text().strip() == '1'
    a.out.mkdir(parents=True, exist_ok=True)
    source = Path('/workspaces/modelos/baselines/strata')  # the pinned Strata source of the annotated engine
    sys.path[:0] = [str(source), str(source / 'tools')]
    import setup
    import strata_tokenizer as st
    from serve.server import StrataEngine, Service, ChatTemplate, MockEngine, serve

    component = a.state / 'image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13'
    executable = a.engine_path or component/'strata'
    assert executable.resolve().is_relative_to('/workspaces') and executable.is_file()
    if a.capture:
        assert a.engine_path and a.mode == 'matrix' and not a.activity
    precision = 'GPTQ NVFP4 experts, native dense, FP8 PLE; INT8 KV'
    if a.model_config:
        model_config = json.loads(a.model_config.read_text())
        assert model_config['kind'] == 'native-gguf'
        paths = {k:a.model/v for k,v in model_config['paths'].items()}
        assert all(v.resolve().is_relative_to(a.model) for v in paths.values())
        args = ['--pack', str(paths['pack']), '--native', str(paths['native']),
                '--expert-profile', str(source/'data/expert-profile.bin'), '--expert-cache', 'auto',
                '--prefill', 'auto', '--spec', '6', '--spec-min-p', '0.7', '--mtp', str(paths['mtp']),
                '--max-context', str(a.context), '--kv', 'int8']
        # Match setup.py: for multi-shard Unsloth models the engine discovers
        # the PLE tensor's shard itself from shard 1.
        if 'ple' in paths:
            args += ['--ple-gguf', str(paths['ple'])]
        precision = model_config['precision']
    else:
        paths = dict(pack=a.model/'pack', dense=a.model/'qwen-nvfp4-gptq-dense.gguf',
                     ple=a.model/'ple-fp8.gguf', embd=a.model/'token-embd-bf16.gguf',
                     mtp=a.model/'mtp', profile=source/'data/expert-profile.bin')
        args = setup.nvfp4_args(paths, a.context, 'int8', 'none')
    if a.prefill is not None:
        assert a.prefill > 0
        args[args.index('--prefill')+1] = str(a.prefill)
    # The BF16 reference's ignore_eos masks its EOG IDs. Production Strata's
    # request-scoped hard exclusions require batch disabled, even for C1.
    # Keep that quality boundary explicit rather than comparing different masks.
    if a.mode not in ('quality', 'http-quality'):
        args += ['--batch', str(a.slots), '--batch-max-context', str(a.slot_context), '--batch-mtp']
    if a.ram_budget is not None:
        args += ['--ram-budget', str(a.ram_budget)]
    if a.resident_required:
        args += ['--no-low-ram', '--resident-experts']
    if a.capture:
        # Recorder overhead is not PCIe bandwidth. Preserve the unobserved
        # production baseline's planner fraction instead of profiling a probe.
        args += ['--pcie-frac', '0.55']
    # Quality's BF16 reference ignores EOS. Keep all other production settings;
    # disabling the stop gate changes no arithmetic or kernel.
    if a.mode != 'upstream':
        # The engine accepts only nonnegative int32 IDs. This sentinel is
        # outside this pack's vocabulary, so it preserves ignore-EOS semantics.
        args += ['--eos-ids', '2147483647']
    env = dict(os.environ, LD_LIBRARY_PATH=f'{component}:/usr/lib',
               PYTHONDONTWRITEBYTECODE='1', STRATA_OFFLINE='1',
               STRATA_SLOT_COPY_DIRECT='1', STRATA_SLOT_COPY_BATCHSYNC='1',
               STRATA_SLOT_CKPT_MOVE='1', STRATA_QSA_SLOTS='1')
    if a.model_config:
        # GGUF's optional route-tail approximation must not drop top-10 work.
        env['STRATA_ROUTE_TAIL_SKIP'] = '0'
    if a.headroom_gib is not None:
        env['STRATA_RESIDENT_HEADROOM_GIB'] = str(a.headroom_gib)
    if a.ssd_gbps is not None:
        assert a.ssd_gbps > 0
        env['STRATA_SSD_GBPS'] = str(a.ssd_gbps)
    if a.unbuffered is not None:
        env['STRATA_UNBUFFERED_LOAD'] = str(a.unbuffered)
    save(a.out/'config.json', {'args': args, 'mode': a.mode, 'activity': a.activity,
         'boundary': 'production OpenAI HTTP/SSE with server tokenization' if a.mode.startswith('http') else
                     'loopback HTTP' if a.mode == 'upstream' else 'native token-ID pipe, no TCP',
         'precision': precision,
         'before_load': counters(), 'engine_modified': bool(a.engine_path),
         'executable': str(executable), 'capture': a.capture,
         'planner_ssd_gbps': a.ssd_gbps, 'unbuffered_load': a.unbuffered,
         'scheduler_stats_enabled': a.activity,
         'resident_required': a.resident_required, 'headroom_gib': a.headroom_gib,
         'fleet_options': {k: env[k] for k in ('STRATA_SLOT_COPY_DIRECT', 'STRATA_SLOT_COPY_BATCHSYNC',
                                              'STRATA_SLOT_CKPT_MOVE', 'STRATA_QSA_SLOTS')}})
    vocab = json.loads((paths['pack']/'tokenizer/vocab.json').read_text())
    tokens = [None] * len(vocab)
    for word, i in vocab.items():
        tokens[i] = word
    tok = st.Tokenizer(tokens, (paths['pack']/'tokenizer/merges.txt').read_text().split('\n'),
                       json.loads((paths['pack']/'tokenizer/token_type.json').read_text()))
    preparer = Service(MockEngine(tok, '', max_context=a.context), tok,
                       ChatTemplate(paths['pack']/'tokenizer/chat_template.jinja'))
    preparer.model_arch = 'qwen4exp'
    if a.mode in ('http', 'http-quality'):
        cells = []
        if a.mode == 'http':
            shapes = [tuple(map(int,s.split(':'))) for s in a.shape] if a.shape else [
                (length,16,clients) for length in (a.length or (64,2048)) for clients in (a.clients or (1,4))]
            for cell,(length,output,clients) in enumerate(shapes,1):
                assert length>0 and output>0 and clients in (1,4) and length+output<=a.context
                items=text_prompts(tok,length,clients,cell,preparer)
                for item in items:item['output_tokens']=output
                cells.append(items)
            manifest = {'kind': 'matrix', 'warmup': text_prompts(tok, 64, 1, 0, preparer), 'cells': cells}
        else:
            from serve.server import openai_to_messages
            assert a.reference_dir
            for name, count in (('quality.json', 8), ('generation-quality.json', 16)):
                if a.quality_kind == 'qa' and name != 'quality.json': continue
                if a.quality_kind == 'generation' and name != 'generation-quality.json': continue
                reference = json.loads((a.reference_dir/name).read_text())
                assert reference['variant'] == 'bf16'
                for ref in reference['records']:
                    text = ('Answer the question with just the integer, without explanation. '+ref['question']
                            if name == 'quality.json' else ref['prompt'])
                    req = {'messages': [{'role': 'user', 'content': text}], 'reasoning_effort': 'none',
                           'chat_template_kwargs': {'enable_thinking': False}}
                    messages, tools, kwargs = openai_to_messages(req)
                    ids = preparer.encode_prompt(messages, tools, kwargs, store=False)
                    assert ids == ref['input_ids'], 'production chat template differs from the BF16 reference'
                    settings = ref['result']['final']['generation_settings']
                    exclusions = [[x['token'], False if x['bias'] is None else x['bias']] for x in settings['logit_bias']]
                    cells.append([{'text': text, 'input_ids': ids, 'output_tokens': count,
                        'sampling': {'logit_bias': exclusions}, 'quality': True, 'file': name,
                        'expected': ref.get('expected'), 'reference_output_ids': ref['result']['tokens']}])
            manifest = {'kind': 'quality', 'warmup': [], 'cells': cells}
        save(a.out/'http-prompts.json', manifest)
        config = {'exe': str(executable), 'args': args, 'cwd': str(a.out),
            'log': str(a.out/'engine.log'), 'tokenizer': str(paths['pack']/'tokenizer'),
            'model_name': 'qwen3.8-flash-next', 'arch': 'qwen4exp',
            'api_key': 'modelos-local-benchmark',
            'sampling': {'temperature': 0, 'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1},
            'env': {k: env[k] for k in env if k.startswith('STRATA_') or k == 'LD_LIBRARY_PATH'}}
        if a.activity:
            config['env'].update(LD_PRELOAD=str(a.state/'strata-activity.so'),
                                 STRATA_ACTIVITY_FILE=str(a.out/'activity.csv'),
                                 STRATA_TIER_FILE=str(a.out/'tiers.csv'))
        save(a.out/'server-config.json', config)
        hooks = a.out/'hooks'
        hooks.mkdir()
        shutil.copyfile(a.out/'strata-http-hook.py', hooks/'sitecustomize.py')
        env.update(STRATA_OBSERVE_OUT=str(a.out),
                   PYTHONPATH=f'{hooks}:{a.out}:{source}')
        os.chdir(source)
        os.execvpe(sys.executable, [sys.executable, '-m', 'serve.server', '--engine', 'strata',
            '--config', str(a.out/'server-config.json'), '--host', '0.0.0.0', '--port', '8095'], env)
    if a.activity:
        env.update(LD_PRELOAD=str(a.state/'strata-activity.so'), STRATA_ACTIVITY_FILE=str(a.out/'activity.csv'),
                   STRATA_TIER_FILE=str(a.out/'tiers.csv'))
    if a.kernel_capture:
        kernels = a.out/'kernels'
        kernels.mkdir()
        (kernels/'phase').write_text('prefill')
        env.update(LD_PRELOAD=str(a.state/'kernel-capture.so'), MODELOS_KERNEL_CAPTURE=str(kernels))
    if a.capture:
        capture = a.out/'capture'
        capture.mkdir()
        env.update(LD_PRELOAD=str(a.recorder or a.state/'segmented-recorder/recorder.so'), MODELOS_IMAGE_CAPTURE=str(capture),
                   L1_TRACE_DELTA='1')
        if a.capture_window:
            env['MODELOS_STRATA_CAPTURE_WINDOW'] = '1'
            env['MODELOS_STRATA_WINDOW_TARGET'] = a.window_target
            if a.initial_state:env['MODELOS_STRATA_CAPTURE_MODEL_INITIAL']='1'
            if a.window_target in ('mtp','rows'):env['STRATA_MTP_PREFILL_SYNC']='1'
    engine = StrataEngine(str(executable), args, cwd=str(a.out),
                          log=str(a.out/'engine.log'), env=env)
    try:
        if a.resident_required:
            assert not re.search(r'(?:whole )?resident RAM mode does not fit',
                (a.out/'engine.log').read_text(errors='replace')), 'resident-only target did not fit'
        save(a.out/'loaded.json', {'info': engine.info, 'counters': counters(), 'slots': engine.batch})
        if a.mode == 'matrix':
            # Production Strata treats --batch 1 as the solo, batch-disabled path.
            assert engine.batch == (a.slots if a.slots>1 else 0), (engine.batch, a.slots)
            warm_ids = text_prompts(tok, 64, 1, 0, preparer)[0]['input_ids']
            save(a.out/'warmup.json', request(engine, warm_ids, 16))
            rows = []
            if a.prompt_ids:
                ids = json.loads(a.prompt_ids.read_text())
                record = request(engine, ids, a.output_tokens)
                save(a.out/'matrix.json', [{'prompt_tokens': len(ids), 'output_tokens_each': a.output_tokens,
                    'boundary': 'native token-ID pipe, no TCP; capture run', 'requests': [record]}])
                a.length = a.length or []
            for length in (a.length if a.length is not None else (64, 2048)):
                for clients in (a.clients or (1, 4)):
                    caches = ('guest-cache-drop', 'warm-fresh-prefix') if a.cache_mode == 'both' else ('warm-fresh-prefix',)
                    for cache in caches:
                        # A different first token in every request prevents native prefix reuse,
                        # including between the cold and warm cohorts. No fabricated token count.
                        sequence = tok.encode('Memory placement determines which weights move. ' * (length//4+8))
                        cell = ((int(length == 2048)*2 + int(clients == 4))*2
                                + int(cache == 'warm-fresh-prefix'))
                        inputs = [x['input_ids'] for x in text_prompts(tok, length, clients,
                            1+int(length == 2048)*2+int(clients == 4)
                            + (8 if cache == 'guest-cache-drop' else 0), preparer)]
                        assert all(len(x) == length for x in inputs)
                        if cache == 'guest-cache-drop':
                            os.sync()
                            Path('/proc/sys/vm/drop_caches').write_text('3\n')
                        if a.kernel_capture:(a.out/'kernels'/'phase').write_text(f'clients{clients}')
                        before = counters()
                        barrier = threading.Barrier(clients)
                        with Meter(engine.proc.pid) as meter:
                            with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as ex:
                                records = list(ex.map(lambda ids: request(engine, ids, 16, barrier), inputs))
                        after = counters()
                        if a.resident_required:
                            assert all(r['native'].get('file_blobs')==0 and r['native'].get('file_mb')==0
                                       for r in records), 'expert file reads violate resident placement'
                        elapsed = max(x['ended'] for x in records) - min(x['started'] for x in records)
                        disk_bytes = after['disk_read_bytes']-before['disk_read_bytes']
                        disk_busy_ms = after['disk_busy_ms']-before['disk_busy_ms']
                        # Per-thread DONE's cache_n is authoritative for batched requests.
                        row = {'prompt_tokens': length, 'output_tokens_each': 16, 'clients': clients,
                               'cache': cache, 'native_chat_prefix_reuse': [x['native'].get('reused') for x in records], 'boundary': 'native token-ID pipe, no TCP',
                               'output_tok_s': clients*16/elapsed,
                               'ttft_p50_s': statistics.median(x['ttft_s'] for x in records),
                               'ttft_max_s': max(x['ttft_s'] for x in records),
                               'cohort_elapsed_s': elapsed,
                               'cohort_disk_read_bytes': disk_bytes,
                               'cohort_disk_busy_ms': disk_busy_ms,
                               'disk_busy_read_MB_s': disk_bytes/(disk_busy_ms*1000) if disk_busy_ms else None,
                               'disk_wall_read_MB_s': disk_bytes/elapsed/1e6,
                               'read_rate_boundary': 'guest virtio read bytes / device busy time; wall rate includes compute; decimal MB/s',
                               'mean_disk_read_bytes_per_request': disk_bytes/clients,
                               'disk_scope': 'whole guest virtio disk; concurrent request share is a mean',
                               **meter.result(), 'requests': records}
                        rows.append(row)
                        save(a.out/'matrix.json', rows)
                        print('STRATA_CELL', length, clients, cache, row['output_tok_s'], row['ttft_p50_s'], flush=True)
        elif a.mode == 'quality':
            assert a.reference_dir, '--reference-dir supplies the existing BF16 prompts and tokens'
            for name, count in (('quality.json', 8), ('generation-quality.json', 16)):
                if a.quality_kind == 'qa' and name != 'quality.json':
                    continue
                if a.quality_kind == 'generation' and name != 'generation-quality.json':
                    continue
                reference = json.loads((a.reference_dir/name).read_text())
                assert reference['variant'] == 'bf16', 'quality reference must be BF16'
                rows = []
                for ref in reference['records']:
                    settings = ref['result']['final']['generation_settings']
                    assert settings['temperature'] == 0 and settings['ignore_eos']
                    exclusions = [[x['token'], False if x['bias'] is None else x['bias']]
                                  for x in settings['logit_bias']]
                    sampling = {'temperature': 0, 'seed': 42, 'logit_bias': exclusions}
                    result = request(engine, ref['input_ids'], count, sampling=sampling)
                    match = re.search(r'-?\d+', tok.decode(result['output_ids']))
                    rows.append({'input_ids': ref['input_ids'], 'result': result,
                                 'expected': ref.get('expected'),
                                 'reference_logit_bias': exclusions,
                                 'correct': bool(match and match[0] == ref.get('expected')),
                                 'reference_output_ids': ref['result']['tokens'],
                                 'exact': result['output_ids'] == ref['result']['tokens']})
                    save(a.out/name, {'records': rows, 'boundary': 'native token-ID pipe, no TCP',
                         'engine_batch_slots': engine.batch, 'clients': 1,
                         'limits': 'Same BF16 input IDs and hard EOG exclusions; continuous batch disabled for production bias API. Equality is sensitivity, integer QA is narrow accuracy.'})
                print('STRATA_QUALITY', name, sum(x['correct'] for x in rows),
                      sum(x['exact'] for x in rows), len(rows), flush=True)
        else:
            template = ChatTemplate(paths['pack']/'tokenizer/chat_template.jinja')
            svc = Service(engine, tok, template)
            svc.model_arch = 'qwen4exp'
            httpd = serve(svc, host='127.0.0.1', port=8095)
            try:
                subprocess.run([sys.executable, str(source/'tools/strata_bench.py'),
                                '--url', 'http://127.0.0.1:8095', '--runs', '1', '--clients', '4',
                                '--out', str(a.out/'upstream')], check=True)
                reports = list((a.out/'upstream').glob('*/results.json'))
                assert len(reports) == 1, reports
                native = json.loads(reports[0].read_text())['results']
                assert not native['failures'], native['failures']
                assert native['clients']['errors'] == 0, native['clients']
                assert all(x['tokens'] > 0 for x in native['clients']['rounds']), native['clients']
                save(a.out/'upstream-gate.json', {'boundary': 'unchanged strata_bench.py, loopback TCP',
                    'failed_requests': 0, 'skipped': native['skipped'],
                    'output_gate': 'positive native counted outputs in each C4 burst, zero request errors; variable EOS lengths'})
            finally:
                httpd.shutdown()
                httpd.server_close()
    finally:
        engine.close()
        save(a.out/'after.json', counters())
    (a.out/'COMPLETE').write_text('All requested token gates and measurements completed.\n')


if __name__ == '__main__':
    main()
