"""Observability only, loaded as sitecustomize by the unchanged Strata CLI.

The timed /v1 handler, tokenizer and engine are production implementations.
The private observer endpoint brackets counters outside the client interval.
"""
import atexit
import functools
import json
import os
import re
from pathlib import Path
import signal
import sys
import threading
import time

OUT = Path(os.environ['STRATA_OBSERVE_OUT'])
LOCK = threading.Lock()
TLS = threading.local()
HISTORY = []
STATE = {}


def expert_file_counter():
    text=(OUT/'engine.log').read_text(errors='replace')
    values=re.findall(r'since the start RAM \d+ blobs, files \d+ blobs ([\d.]+) MB read',text)
    return (float(values[-1]) if values else None,len(values))


def save(name, value):
    p = OUT/name
    t = p.with_suffix('.new')
    t.write_text(json.dumps(value)+'\n')
    t.replace(p)


def tasks(pid):
    result = {}
    for p in Path(f'/proc/{pid}/task').glob('*/schedstat'):
        try:
            result[p.parent.name] = list(map(int, p.read_text().split()))
        except OSError:
            pass
    return result


def install(g):
    from bench import Meter, counters
    engine_class = g['StrataEngine']
    original_init = engine_class.__init__

    @functools.wraps(original_init)
    def initialized(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        config=json.loads((OUT/'config.json').read_text())
        if config.get('resident_required'):
            log=(OUT/'engine.log').read_text(errors='replace')
            assert not re.search(r'(?:whole )?resident RAM mode does not fit',log), 'resident-only target did not fit; no disk-expert benchmark accepted'
        STATE['engine'] = self
        save('loaded.json', {'info': self.info, 'counters': counters(), 'slots': self.batch})
    engine_class.__init__ = initialized
    original_generate = engine_class.generate

    @functools.wraps(original_generate)
    def generate(self, ids, count, *args, **kwargs):
        record = {'input_ids': list(ids), 'requested': count, 'output_ids': [],
                  'begin_ns': time.monotonic_ns(), 'token_ns': [], 'advance_wall_ns': 0, 'advance_cpu_ns': 0}
        iterator = original_generate(self, ids, count, *args, **kwargs)
        try:
            while True:
                start, cpu = time.monotonic_ns(), time.thread_time_ns()
                try:
                    token = next(iterator)
                except StopIteration:
                    break
                finally:
                    record['advance_wall_ns'] += time.monotonic_ns()-start
                    record['advance_cpu_ns'] += time.thread_time_ns()-cpu
                if token is not None:
                    stamp = time.monotonic_ns()
                    record.setdefault('first_ns', stamp)
                    record['token_ns'].append(stamp)
                    record['output_ids'].append(token)
                yield token
        finally:
            iterator.close()
            record.update(end_ns=time.monotonic_ns(), native=dict(self.last))
            if hasattr(TLS, 'record'):
                TLS.record['engine'].append(record)
    engine_class.generate = generate
    original_push = g['Detokenizer'].push
    def push(self, token):
        depth = getattr(TLS, 'codec_depth', 0)
        TLS.codec_depth = depth+1
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            return original_push(self, token)
        finally:
            TLS.codec_depth = depth
            if not depth and hasattr(TLS, 'record'):
                TLS.record['detokenizer_wall_ns'] += time.monotonic_ns()-start
                TLS.record['detokenizer_cpu_ns'] += time.thread_time_ns()-cpu
    g['Detokenizer'].push = push
    service_class = g['Service']
    original_service = service_class.__init__

    @functools.wraps(original_service)
    def service(self, engine, tokenizer, *args, **kwargs):
        original_service(self, engine, tokenizer, *args, **kwargs)
        for name in ('encode', 'encode_marked', 'decode'):
            method = getattr(tokenizer, name, None)
            if method is None:
                continue
            def observed(*a, _method=method, _name=name, **k):
                depth = getattr(TLS, 'codec_depth', 0)
                TLS.codec_depth = depth+1
                start, cpu = time.monotonic_ns(), time.thread_time_ns()
                try:
                    return _method(*a, **k)
                finally:
                    TLS.codec_depth = depth
                    if not depth and hasattr(TLS, 'record'):
                        field = 'detokenizer' if _name == 'decode' else 'tokenizer'
                        TLS.record[field+'_wall_ns'] += time.monotonic_ns()-start
                        TLS.record[field+'_cpu_ns'] += time.thread_time_ns()-cpu
            setattr(tokenizer, name, observed)
    service_class.__init__ = service
    original_handler = g['make_handler']

    def handler(*args, **kwargs):
        cls = original_handler(*args, **kwargs)
        original_post = cls.do_POST

        def post(self):
            if self.path == '/__modelos_observe':
                command = json.loads(self._body())
                if command['op'] == 'begin':
                    with LOCK:
                        STATE['index'] = len(HISTORY)
                    STATE['before'] = counters()
                    STATE['expert_file_before'],STATE['expert_file_records'] = expert_file_counter()
                    STATE['tasks'] = tasks(STATE['engine'].proc.pid)
                    STATE['meter'] = Meter(STATE['engine'].proc.pid).__enter__()
                    STATE['begin_ns'] = time.monotonic_ns()
                    self._json(200, {'guest_ns': STATE['begin_ns']})
                elif command['op'] == 'end':
                    deadline = time.monotonic()+5
                    while True:
                        with LOCK:
                            records = list(HISTORY[STATE['index']:])
                        tier_value,tier_records=expert_file_counter()
                        if (len(records) >= command['requests'] and
                            tier_records >= STATE['expert_file_records']+command['requests']) or time.monotonic() > deadline:
                            break
                        time.sleep(.01)
                    meter = STATE.pop('meter')
                    meter.__exit__()
                    after = counters()
                    delta = {k: after[k]-STATE['before'][k] for k in ('disk_read_bytes', 'disk_busy_ms')}
                    self._json(200, {'records': records, 'counters_delta': delta,
                        'expert_file_MB_before':STATE['expert_file_before'],
                        'expert_file_MB_after':tier_value,
                        'expert_file_records_observed':tier_records-STATE['expert_file_records'],
                        'resources': meter.result(), 'guest_begin_ns': STATE['begin_ns'],
                        'guest_end_ns': time.monotonic_ns(), 'tasks_before': STATE['tasks'],
                        'tasks_after': tasks(STATE['engine'].proc.pid)})
                elif command['op'] == 'done':
                    STATE['complete'] = bool(command['success'])
                    self._json(200, {'stopping': True})
                    threading.Timer(.2, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
                else:
                    self._json(400, {'error': 'unknown observer operation'})
                return
            if self.path != '/v1/chat/completions':
                return original_post(self)
            record = {'begin_ns': time.monotonic_ns(), 'engine': [],
                      'tokenizer_wall_ns': 0, 'tokenizer_cpu_ns': 0,
                      'detokenizer_wall_ns': 0, 'detokenizer_cpu_ns': 0,
                      'socket_write_wall_ns': 0, 'socket_write_cpu_ns': 0, 'socket_bytes': 0}
            TLS.record = record
            original_writer = self.wfile
            class Writer:
                def __getattr__(self, name):
                    return getattr(original_writer, name)
                def write(self, data):
                    start, cpu = time.monotonic_ns(), time.thread_time_ns()
                    try:
                        result = original_writer.write(data)
                        record['socket_bytes'] += result or 0
                        return result
                    finally:
                        record['socket_write_wall_ns'] += time.monotonic_ns()-start
                        record['socket_write_cpu_ns'] += time.thread_time_ns()-cpu
            self.wfile = Writer()
            cpu = time.thread_time_ns()
            try:
                return original_post(self)
            finally:
                self.wfile = original_writer
                record.update(end_ns=time.monotonic_ns(), handler_cpu_ns=time.thread_time_ns()-cpu)
                with LOCK:
                    HISTORY.append(record)
                    with (OUT/'http-requests.jsonl').open('a') as f:
                        f.write(json.dumps(record)+'\n')
                del TLS.record
        cls.do_POST = post
        return cls
    g['make_handler'] = handler


def enter(frame, event, arg):
    if event == 'call' and frame.f_code.co_name == 'main' and frame.f_code.co_filename.endswith('/serve/server.py'):
        sys.setprofile(None)
        install(frame.f_globals)


def finished():
    if STATE.get('complete'):
        (OUT/'COMPLETE').write_text('Production HTTP/SSE client and native token gates completed.\n')


atexit.register(finished)
sys.setprofile(enter)
