#!/usr/bin/env python3
"""Run the packaged engine's HTTP baseline or untimed token reference."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def chat_ids(text, preparer):
    """Input IDs of one user message after production chat rendering."""
    from serve.server import openai_to_messages
    request = {'messages': [{'role': 'user', 'content': text}], 'temperature': 0,
               'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False}}
    messages, tools, kwargs = openai_to_messages(request)
    return preparer.encode_prompt(messages, tools, kwargs, store=False)


def text_prompts(tok, length, clients, cell, preparer):
    """Exact total length after production chat rendering/tokenization."""
    def encoded(text):
        return chat_ids(text, preparer)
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
        self.errors = []
        self.nv = None
        self.handle = ctypes.c_void_p()
        self.nv_initialized = False
        try:
            self.nv = ctypes.CDLL('/usr/lib/libnvidia-ml.so.1')
            code = self.nv.nvmlInit_v2()
            self.nv_initialized = code == 0
            if code:
                self.errors.append(f'nvmlInit_v2 returned {code}')
            else:
                code = self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle))
                if code:
                    self.errors.append(f'nvmlDeviceGetHandleByIndex_v2 returned {code}')
                    self.handle = ctypes.c_void_p()
        except OSError as error:
            self.errors.append(f'load NVML: {error!r}')
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        class Memory(ctypes.Structure):
            _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong),
                        ('used', ctypes.c_ulonglong)]
        while not self.stop.is_set():
            try:
                vram = None
                if self.handle.value:
                    m = Memory()
                    code = self.nv.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(m))
                    if code:
                        error = f'nvmlDeviceGetMemoryInfo returned {code}'
                        if error not in self.errors:
                            self.errors.append(error)
                    else:
                        vram = m.used
                status = Path(f'/proc/{self.pid}/status').read_text()
                match = re.search(r'^VmRSS:\s+(\d+)', status, re.M)
                if match is None:  # exited or OOM-killed between the proc reads
                    break
                rss = int(match[1]) * 1024
                self.samples.append({'time': time.monotonic(), 'rss_bytes': rss,
                                     'vram_used_bytes': vram, **counters()})
            except OSError as error:
                self.errors.append(f'resource sampling pid {self.pid}: {error!r}')
                break
            self.stop.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if self.nv_initialized:
            code = self.nv.nvmlShutdown()
            if code:
                self.errors.append(f'nvmlShutdown returned {code}')

    def result(self):
        vram = [x['vram_used_bytes'] for x in self.samples if x['vram_used_bytes'] is not None]
        return {'rss_peak_bytes': max((x['rss_bytes'] for x in self.samples), default=None),
                'vram_peak_bytes': max(vram, default=None),
                'guest_available_min_bytes': min((x['mem_available_bytes'] for x in self.samples), default=None),
                'sample_period_s': 0.1, 'resource_errors': self.errors}


def request(engine, ids, count):
    begin = time.monotonic()
    output, first = [], None
    for token in engine.generate(ids, count, {'temperature': 0, 'seed': 42}, threading.Event()):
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
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('/model'))
    p.add_argument('--model-config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('http', 'http-quality', 'reference'), required=True)
    p.add_argument('--slot-context', type=int, default=65536)
    p.add_argument('--context', type=int, default=262144)
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('--prefill', type=int)
    p.add_argument('--resident-required', action='store_true', help='request resident experts and report actual file reads')
    p.add_argument('--headroom-gib', type=float)
    p.add_argument('--shape', action='append', help='input:output:concurrency')
    p.add_argument('--reference-dir', type=Path)
    p.add_argument('--fresh-prompts', action='store_true')
    p.add_argument('--samples', type=int, default=1)
    p.add_argument('--prompt-ids', type=Path, help='reference mode: measure these input IDs (JSON list)')
    p.add_argument('--prompt-text', type=Path, help='http mode: time this user message in every repeat, prompt cache off')
    p.add_argument('--prompt-corpus', type=Path, help='http mode: a JSONL of DIFFERENT chat-rendered prompts: one client = one cell per prompt (--samples of them), several clients = one cell of the first prompts; prompt cache off')
    p.add_argument('--agent-corpus', type=Path, help='http mode: recorded agent turns (eval/traces/agent_swesmith.py): '
                   'each turn its session messages through the chat API, one at a time, at Strata\'s serve '
                   'defaults: its conversation cache on, no batch slots, the route tail skip at its default')
    p.add_argument('--warmup-text', type=Path, help='http mode: JSON {text}: the warmup request (a prompt outside the corpus)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(a.source), str(a.source / 'tools')]
    import strata_tokenizer as st
    from serve.server import StrataEngine, Service, ChatTemplate, MockEngine, openai_to_messages

    model = json.loads(a.model_config.read_text())
    files = {k: a.model / v for k, v in model['paths'].items()}
    args = ['--pack', str(files['pack']), '--native', str(files['native']),
            '--expert-profile', str(a.source / 'data/expert-profile.bin'), '--expert-cache', 'auto',
            '--prefill', str(a.prefill) if a.prefill is not None else 'auto',
            '--spec', '6', '--spec-min-p', '0.7', '--mtp', str(files['mtp']),
            '--max-context', str(a.context), '--kv', 'int8']
    if 'ple' in files:
        args += ['--ple-gguf', str(files['ple'])]
    if not a.agent_corpus and (a.mode == 'http-quality' or a.fresh_prompts or a.prompt_text or a.prompt_corpus):
        # Public option: evaluate each full prompt, with the reference's EOG exclusions.
        args += ['--prompt-cache', '0']
    if a.mode != 'http-quality' and not a.agent_corpus:
        args += ['--batch', str(a.slots), '--batch-max-context', str(a.slot_context), '--batch-mtp']
    if a.resident_required:
        args += ['--no-low-ram', '--resident-experts']
    # The engine's int32 sentinel disables EOG stopping for the requested output count.
    args += ['--eos-ids', '2147483647']
    env = dict(os.environ, LD_LIBRARY_PATH=f'{a.engine.parent}:/usr/lib',
               PYTHONDONTWRITEBYTECODE='1', STRATA_OFFLINE='1',
               STRATA_SLOT_COPY_DIRECT='1', STRATA_SLOT_COPY_BATCHSYNC='1',
               STRATA_SLOT_CKPT_MOVE='1', STRATA_QSA_SLOTS='1', STRATA_ROUTE_TAIL_SKIP='0')
    if a.agent_corpus:
        # Strata's serve defaults: the route tail skip is its own decision.
        env.pop('STRATA_ROUTE_TAIL_SKIP')
    if a.headroom_gib is not None:
        env['STRATA_RESIDENT_HEADROOM_GIB'] = str(a.headroom_gib)
    save(a.out / 'config.json', {'args': args, 'mode': a.mode, 'precision': model['precision'],
         'boundary': 'production OpenAI HTTP/SSE with server tokenization' if a.mode.startswith('http') else 'native token-ID pipe, no TCP',
         'before_load': counters(), 'executable': str(a.engine),
         'resident_required': a.resident_required, 'headroom_gib': a.headroom_gib, 'fresh_prompts': a.fresh_prompts,
         'engine_environment': {k: v for k, v in env.items() if k.startswith('STRATA_')}})
    vocab = json.loads((files['pack'] / 'tokenizer/vocab.json').read_text())
    tokens = [None] * len(vocab)
    for word, index in vocab.items():
        tokens[index] = word
    tok = st.Tokenizer(tokens, (files['pack'] / 'tokenizer/merges.txt').read_text().split('\n'),
                       json.loads((files['pack'] / 'tokenizer/token_type.json').read_text()))
    preparer = Service(MockEngine(tok, '', max_context=a.context), tok,
                       ChatTemplate(files['pack'] / 'tokenizer/chat_template.jinja'), model_name=model['repo'])
    preparer.model_arch = model.get('arch')
    shapes = [tuple(map(int, shape.split(':'))) for shape in (a.shape or [])]
    if a.mode.startswith('http'):
        cells = []
        if a.agent_corpus:
            from serve.server import openai_to_messages
            for line in a.agent_corpus.read_text().splitlines():
                row = json.loads(line)
                request = {'messages': row['messages'], 'temperature': 0, 'reasoning_effort': 'none',
                           'chat_template_kwargs': {'enable_thinking': False}}
                messages, tools, kwargs = openai_to_messages(request)
                cells.append([{'text': row['text'], 'messages': row['messages'], 'case_id': row['case_id'],
                               'input_ids': preparer.encode_prompt(messages, tools, kwargs, store=False),
                               'output_tokens': row['output_tokens']}])
            manifest = {'kind': 'matrix', 'warmup': text_prompts(tok, 64, 1, 0, preparer),
                        'cells': cells, 'fresh_prompts': False}
        elif a.mode == 'http':
            for cell, (length, output, clients) in enumerate(shapes, 1):
                if a.prompt_corpus:
                    def raw(t, pre='<|im_start|>user\n', post='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'):
                        return t[len(pre):-len(post)] if t.startswith(pre) and t.endswith(post) else t
                    texts = [raw(json.loads(l)['text']) for l in a.prompt_corpus.read_text().splitlines() if l.strip()]
                    if clients == 1:
                        for text in texts[:a.samples]:
                            cells.append([{'text': text, 'input_ids': chat_ids(text, preparer), 'output_tokens': output}])
                    else:
                        cells.append([{'text': t, 'input_ids': chat_ids(t, preparer), 'output_tokens': output} for t in texts[:clients]])
                    continue
                if a.prompt_text:
                    text = a.prompt_text.read_text()
                    ids = chat_ids(text, preparer)
                    cells.append([{'text': text, 'input_ids': ids, 'output_tokens': output}
                                  for _ in range(clients)])
                    continue
                for sample in range(a.samples if a.fresh_prompts else 1):
                    items = text_prompts(tok, length, clients, cell*a.samples+sample, preparer)
                    for item in items:
                        item['output_tokens'] = output
                    cells.append(items)
            warm = text_prompts(tok, 64, 1, 0, preparer)
            if a.warmup_text:
                wt = json.loads(a.warmup_text.read_text())['text']
                wt = wt[len('<|im_start|>user\n'):-len('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')] if wt.startswith('<|im_start|>user\n') else wt
                warm = [{'text': wt, 'input_ids': chat_ids(wt, preparer)}]
            manifest = {'kind': 'matrix', 'warmup': warm,
                        'cells': cells, 'fresh_prompts': a.fresh_prompts}
        else:
            for name in ('quality.json', 'generation-quality.json'):
                reference = json.loads((a.reference_dir / name).read_text())
                for ref in reference['records']:
                    text = ('Answer the question with just the integer, without explanation. ' + ref['question']
                            if name == 'quality.json' else ref['prompt'])
                    req = {'messages': [{'role': 'user', 'content': text}], 'reasoning_effort': 'none',
                           'chat_template_kwargs': {'enable_thinking': False}}
                    messages, tools, kwargs = openai_to_messages(req)
                    ids = preparer.encode_prompt(messages, tools, kwargs, store=False)
                    settings = ref['result']['final']['generation_settings']
                    exclusions = [[x['token'], False if x['bias'] is None else x['bias']] for x in settings['logit_bias']]
                    cells.append([{'text': text, 'input_ids': ids, 'output_tokens': len(ref['result']['tokens']),
                        'sampling': {'logit_bias': exclusions}, 'quality': True, 'file': name,
                        'expected': ref.get('expected'), 'reference_output_ids': ref['result']['tokens'],
                        'reference_input_match': ids == ref['input_ids']}])
            manifest = {'kind': 'quality', 'warmup': [], 'cells': cells}
        manifest['model'] = model['repo']
        save(a.out / 'http-prompts.json', manifest)
        config = {'exe': str(a.engine), 'args': args, 'cwd': str(a.out),
            'log': str(a.out / 'engine.log'), 'tokenizer': str(files['pack'] / 'tokenizer'),
            'model_name': model['repo'], 'arch': model.get('arch'),
            'api_key': 'modelos-local-benchmark',
            'sampling': {'temperature': 0, 'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1},
            'env': {k: v for k, v in env.items() if k.startswith('STRATA_') or k == 'LD_LIBRARY_PATH'}}
        save(a.out / 'server-config.json', config)
        hooks = a.out / 'hooks'
        hooks.mkdir()
        shutil.copyfile(a.out / 'observe.py', hooks / 'sitecustomize.py')
        env.update(STRATA_OBSERVE_OUT=str(a.out), PYTHONPATH=f'{hooks}:{a.out}:{a.source}')
        os.chdir(a.source)
        os.execvpe(sys.executable, [sys.executable, '-m', 'serve.server', '--engine', 'strata',
            '--config', str(a.out / 'server-config.json'), '--host', '0.0.0.0', '--port', '8095'], env)
    engine = StrataEngine(str(a.engine), args, cwd=str(a.out), log=str(a.out / 'engine.log'), env=env)
    try:
        log = (a.out / 'engine.log').read_text(errors='replace')
        save(a.out / 'loaded.json', {'info': engine.info, 'counters': counters(), 'slots': engine.batch,
            'resident_fit_observed': not bool(re.search(r'(?:whole )?resident RAM mode does not fit', log))})
        warm_ids = text_prompts(tok, 64, 1, 0, preparer)[0]['input_ids']
        save(a.out / 'warmup.json', request(engine, warm_ids, 16))
        for length, output, clients in shapes:
            if a.prompt_ids:
                ids = json.loads(a.prompt_ids.read_text())
                items = [dict(text=tok.decode(ids), input_ids=ids)]
            else:
                items = text_prompts(tok, length, clients, 8, preparer)
            rows = []
            for item in items:
                record = request(engine, item['input_ids'], output)
                rows.append(dict(text=item['text'], input_ids=item['input_ids'],
                    output_ids=record['output_ids'], output_text=tok.decode(record['output_ids']),
                    ttft_s=record['ttft_s'], elapsed_s=record['elapsed_s'], native=record['native']))
            save(a.out / 'oracle.json', {'records': rows, 'shape': [length, output, clients],
                'boundary': 'Original packaged worker; native token-ID pipe, untimed source reference only'})
    finally:
        engine.close()
        save(a.out / 'after.json', counters())
    (a.out / 'COMPLETE').write_text('Requested output counts completed.\n')


if __name__ == '__main__':
    main()
