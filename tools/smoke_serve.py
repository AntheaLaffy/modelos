#!/usr/bin/env python3
"""Check an existing HTTP serving endpoint using only the standard library."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import math
import sys
from threading import Barrier, Lock
import time
from urllib.parse import urlsplit

LIMIT = 4 << 20
PROMPT = 'What is two plus two? Reply with the single digit answer.'


def require(condition, message):
    if not condition:
        raise ValueError(message)


class HTTPStatus(ValueError):
    def __init__(self, path, status, text):
        super().__init__(f'{path}: HTTP {status}: {text}')
        self.status = status


@contextmanager
def request(url, path, timeout, body=None, method=None, headers=None, ok=(200,)):
    address = urlsplit(url)
    connection = (HTTPSConnection if address.scheme == 'https' else HTTPConnection)(
        address.hostname, address.port, timeout=timeout)
    try:
        connection.request(method or ('GET' if body is None else 'POST'), path,
                           body=None if body is None else json.dumps(body).encode(),
                           headers={'Content-Type': 'application/json', 'Connection': 'close', **(headers or {})})
        with connection.getresponse() as reply:
            if reply.status not in ok:
                raise HTTPStatus(path, reply.status, reply.read(1024).decode('utf-8', 'replace'))
            yield reply
    finally:
        connection.close()


def read_body(reply):
    body = reply.read(LIMIT + 1)
    require(len(body) <= LIMIT, 'Response exceeds 4 MiB')
    require(reply.length in (None, 0), 'HTTP response ended before Content-Length')
    return body.decode('utf-8')


def read_json(reply):
    require(reply.headers.get_content_type() == 'application/json', 'Expected application/json')
    return json.loads(read_body(reply))


def events(reply):
    """Read complete UTF-8 SSE events, independently of HTTP chunk boundaries."""
    require(reply.headers.get_content_type() == 'text/event-stream', 'Expected text/event-stream')
    data, size = [], 0
    while True:
        raw = reply.readline(LIMIT + 1)
        size += len(raw)
        require(size <= LIMIT, 'SSE exceeds 4 MiB')
        if not raw:
            require(reply.length in (None, 0), 'HTTP response ended before Content-Length')
            require(not data, 'SSE event lacks a blank-line delimiter')
            return
        require(raw.endswith(b'\n'), 'Unterminated SSE line')
        line = raw.decode('utf-8').removesuffix('\n').removesuffix('\r')
        if not line:
            if data:
                yield '\n'.join(data)
                data = []
        elif line.startswith('data:') or line == 'data':
            value = line.partition(':')[2]
            data.append(value.removeprefix(' '))


def choice(row):
    require(isinstance(row, dict) and 'error' not in row, 'Invalid completion object')
    choices = row.get('choices')
    require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
            'Expected exactly one completion choice')
    selected = choices[0]
    require(selected.get('index') == 0, 'Invalid choice index')
    return selected


def completion(reply):
    row = read_json(reply)
    selected = choice(row)
    require(row.get('object') == 'chat.completion', 'Invalid completion type')
    message = selected.get('message', {})
    text, calls = message.get('content'), message.get('tool_calls')
    reason = selected.get('finish_reason')
    require(isinstance(text, str) or (reason == 'tool_calls' and text is None and calls), 'Missing completion text')
    require(reason in ('stop', 'length', 'tool_calls'), 'Missing completion finish reason')
    return dict(text=text or '', finish_reason=reason, **(dict(tool_calls=calls) if calls else {}))


def stream(reply, disconnect=False, usage=False, marks=None):
    """Parse an SSE completion; `usage` requires the trailing usage chunk, `marks` collects content arrival times."""
    text, reason, done, identity, counts = '', None, False, None, None
    for data in events(reply):
        require(not done, 'SSE data after [DONE]')
        if data == '[DONE]':
            require(reason is not None, 'SSE ended without a finish reason')
            done = True
            continue
        row = json.loads(data)
        if usage and reason is not None and isinstance(row, dict) and row.get('choices') == []:
            counts = row.get('usage')
            require(isinstance(counts, dict) and type(counts.get('completion_tokens')) is int
                    and counts['completion_tokens'] >= 0,
                    'Invalid SSE usage chunk')
            continue
        selected = choice(row)
        require(row.get('object') == 'chat.completion.chunk' and isinstance(row.get('id'), str)
                and bool(row['id']), 'Invalid SSE chunk identity')
        identity = identity or row['id']
        require(row['id'] == identity, 'SSE chunk id changed')
        require(reason is None, 'SSE choice after finish reason')
        delta = selected.get('delta')
        require(isinstance(delta, dict), 'Missing SSE delta')
        content = delta.get('content', '')
        require(isinstance(content, str), 'Invalid SSE content')
        text += content
        if marks is not None and content:
            marks.append(time.monotonic())
        reason = selected.get('finish_reason')
        require(reason in (None, 'stop', 'length', 'tool_calls'), 'Invalid SSE finish reason')
        if disconnect and content:
            require(reason is None, 'Stream finished before client disconnect')
            return dict(text=text, disconnected=True)
    require(done, 'SSE lacks [DONE]')
    require(not disconnect, 'Stream ended before client disconnect')
    require(counts is not None or not usage, 'SSE lacks the requested usage chunk')
    return dict(text=text, finish_reason=reason, **(dict(usage=counts) if usage else {}))


def chat(args, model, marks=None, **overrides):
    """Send one chat completion; an override of None omits that field."""
    body = dict(model=model, messages=[dict(role='user', content=args.prompt)],
                max_tokens=args.max_tokens, temperature=0, stream=False)
    body.update(overrides)
    disconnect = body.pop('disconnect', False)
    body = {key: value for key, value in body.items() if value is not None}
    with request(args.url, '/v1/chat/completions', args.timeout, body) as reply:
        if not body['stream']:
            return completion(reply)
        return stream(reply, disconnect, 'stream_options' in body, marks)


def percentile(values, share):
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(share * len(ordered)) - 1)], 3) if ordered else None


def active_requests(args):
    with request(args.url, '/metrics', args.timeout) as reply:
        rows = [line.split() for line in read_body(reply).splitlines() if line.startswith('modelos_active_requests')]
    require(rows, '/metrics lacks modelos_active_requests')
    return sum(float(row[-1]) for row in rows)


def soak(args, ids):
    """Drive concurrent streams over every registered model for --soak-seconds, then check drained state."""
    lock, counter = Lock(), iter(range(1 << 62))
    models = {name: dict(completed=0, failed=0, disconnected=0) for name in ids}
    ttft, tpot, tokens, problems = [], [], [0], dict(server_errors=0, hangs=0)
    deadline = time.monotonic() + args.soak_seconds

    def one(name, number):
        if (number // len(ids)) % 5 == 4:  # abort every fifth visit to each model
            chat(args, name, stream=True, disconnect=True, max_tokens=256,
                 messages=[dict(role='user', content='Count from one to one hundred, one number per line.')])
            return 'disconnected'
        marks, start = [], time.monotonic()
        result = chat(args, name, marks=marks, stream=True, stream_options=dict(include_usage=True))
        count = result['usage']['completion_tokens']
        with lock:
            tokens[0] += count
            if marks:
                ttft.append((marks[0] - start) * 1000)
                if count > 1 and len(marks) > 1:
                    tpot.append((marks[-1] - marks[0]) * 1000 / (count - 1))
        return 'completed'

    def worker():
        while time.monotonic() < deadline:
            number = next(counter)
            name = ids[number % len(ids)]
            try:
                outcome = one(name, number)
            except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as error:
                with lock:
                    outcome = 'failed'
                    problems['hangs'] += isinstance(error, TimeoutError)
                    problems['server_errors'] += isinstance(error, HTTPStatus) and error.status >= 500
            with lock:
                models[name][outcome] += 1

    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    futures = [pool.submit(worker) for _ in range(args.concurrency)]
    _, pending = wait(futures, timeout=args.soak_seconds + 2 * args.timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    elapsed = time.monotonic() - started
    problems['hangs'] += len(pending)
    leaked = None
    for _ in range(max(1, int(args.timeout))):
        try:
            leaked = active_requests(args)
        except (OSError, HTTPException, ValueError) as error:
            leaked = str(error)
        if leaked == 0:
            break
        time.sleep(1)
    failed = sum(row['failed'] for row in models.values())
    starved = [name for name, row in models.items() if not row['completed']]
    summary = dict(seconds=round(elapsed, 3), concurrency=args.concurrency, models=models,
                   ttft_ms={f'p{q}': percentile(ttft, q / 100) for q in (50, 95, 99)},
                   tpot_ms={f'p{q}': percentile(tpot, q / 100) for q in (50, 95, 99)},
                   tokens=tokens[0], tokens_per_second=round(tokens[0] / elapsed, 3),
                   active_requests_after_drain=leaked, **problems)
    bad = [text for text, flag in ((f'{failed} failed requests', failed), (f'{problems["hangs"]} hangs', problems['hangs']),
                                   (f'{problems["server_errors"]} HTTP 5xx', problems['server_errors']),
                                   (f'active requests after drain: {leaked}', leaked != 0),
                                   (f'no completion for {starved}', starved)) if flag]
    return summary, '; '.join(bad)


def verify(args):
    checks = []

    def check(name, operation):
        row = dict(check=name, pass_=False)
        checks.append(row)
        try:
            row['result'] = operation()
            row['pass_'] = True
            return row['result']
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as error:
            row['error'] = str(error)
            raise ValueError(f'{name}: {error}') from error

    def probe(path):
        with request(args.url, path, args.timeout) as reply:
            body = read_body(reply)
            require(body.strip(), f'{path}: empty body')
            return body

    def generate(**overrides):
        return chat(args, selected, **overrides)

    production = []

    def capability(name, operation):
        # A 4xx refusal means the server does not offer the feature (skip); anything else must work.
        row = dict(capability=name)
        production.append(row)
        try:
            row.update(operation() or {}, status='pass')
        except HTTPStatus as failure:
            row.update(status='skip' if 400 <= failure.status < 500 else 'fail', error=str(failure))
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError) as failure:
            row.update(status='fail', error=str(failure))

    def preflight():
        headers = {'Origin': 'https://client.example', 'Access-Control-Request-Method': 'POST',
                   'Access-Control-Request-Headers': 'content-type,authorization'}
        with request(args.url, '/v1/chat/completions', args.timeout, method='OPTIONS', headers=headers,
                     ok=(200, 204)) as reply:
            reply.read(1024)
            require(reply.headers.get('Access-Control-Allow-Origin') in ('*', headers['Origin']),
                    'Preflight does not allow the requested origin')
            allowed = {value.strip().lower() for value in
                       reply.headers.get('Access-Control-Allow-Headers', '').split(',')}
            require('authorization' in allowed, 'Preflight must explicitly allow Authorization')
            require('content-type' in allowed or '*' in allowed,
                    'Preflight does not allow Content-Type')
        with request(args.url, '/v1/chat/completions', args.timeout,
                     dict(model=selected, messages=[dict(role='user', content=args.prompt)],
                          max_tokens=args.max_tokens, temperature=0), headers={'Origin': headers['Origin']}) as reply:
            require(reply.headers.get('Access-Control-Allow-Origin') in ('*', headers['Origin']),
                    'Completion response does not allow the requested origin')
            completion(reply)

    def tool_round_trip():
        tool = dict(type='function', function=dict(name='add', description='Add two integers', parameters=dict(
            type='object', properties=dict(a=dict(type='integer'), b=dict(type='integer')), required=['a', 'b'])))
        question = dict(role='user', content='Use the add tool for 2 and 2.')
        with request(args.url, '/v1/chat/completions', args.timeout, dict(
                model=selected, messages=[question], tools=[tool], max_tokens=args.max_tokens, temperature=0)) as reply:
            row = read_json(reply)
        first = choice(row)
        message = first.get('message')
        require(isinstance(message, dict) and (isinstance(message.get('content'), str)
                or isinstance(message.get('tool_calls'), list)), 'Tool request returned neither text nor tool calls')
        require(not message.get('tool_calls') or first.get('finish_reason') == 'tool_calls',
                'Tool calls lack finish reason tool_calls')
        calls = message.get('tool_calls') or [dict(id='call_1', type='function',
                                              function=dict(name='add', arguments='{"a": 2, "b": 2}'))]
        reply = generate(messages=[question, dict(role='assistant', content=None, tool_calls=calls),
                                   dict(role='tool', tool_call_id=calls[0]['id'], content='4')], tools=[tool])
        return dict(model_called_tool=bool(message.get('tool_calls')), finish_reason=reply['finish_reason'])

    def coherent(result):
        require(result['text'].strip() and args.expect in result['text'],
                f'Expected {args.expect!r} in nonempty output: {result["text"]!r}')
        return result

    error, soaked = None, {}
    try:
        for path in ('/healthz', '/readyz', '/metrics'):
            check(path, lambda path=path: probe(path))

        registry = []

        def discover():
            with request(args.url, '/v1/models', args.timeout) as reply:
                row = read_json(reply)
            require(isinstance(row, dict) and row.get('object') == 'list', 'Invalid registry list')
            entries = row.get('data')
            require(isinstance(entries, list) and entries, 'Empty registry')
            ids = [entry.get('id') for entry in entries if isinstance(entry, dict)]
            require(all(isinstance(value, str) and value.strip() for value in ids) and ids,
                    'Invalid registry ids')
            require(args.model is None or args.model in ids, 'Requested id is absent from registry')
            registry.extend(ids)
            return args.model or ids[0]

        selected = check('/v1/models', discover)
        baseline = check('completion', lambda: coherent(generate()))
        check('stream', lambda: coherent(generate(stream=True)))

        def stopped():
            # Reuse a suffix actually produced by greedy decoding, without a fixture.
            stop = baseline['text'][len(baseline['text']) // 2:]
            result = generate(stop=[stop])
            require(result['finish_reason'] == 'stop' and result['text'] == baseline['text'].partition(stop)[0],
                    f'Stop sequence was ignored or leaked: {result!r}')
            return dict(result, stop=stop)

        check('stop', stopped)

        def concurrent():
            start = Barrier(args.concurrency)

            def send(_):
                start.wait()
                return coherent(generate())

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                return list(pool.map(send, range(args.concurrency)))

        check('concurrent', concurrent)
        # A long continuation leaves time to close after the first content delta.
        check('disconnect', lambda: generate(stream=True, disconnect=True, max_tokens=256,
              messages=[dict(role='user', content='Count from one to one hundred, one number per line.')]))
        check('completion_after_disconnect', lambda: coherent(generate()))
        if args.production:
            part = lambda text: [dict(type='text', text=text)]
            for name, operation in (
                    ('cors_preflight', preflight),
                    ('max_tokens_omitted', lambda: generate(max_tokens=None)),
                    ('content_parts', lambda: coherent(generate(messages=[dict(role='user', content=part(args.prompt))]))),
                    ('stream_usage', lambda: dict(usage=generate(stream=True, stream_options=dict(include_usage=True))['usage'])),
                    ('enable_thinking', lambda: generate(chat_template_kwargs=dict(enable_thinking=True)) and None),
                    ('tool_round_trip', tool_round_trip),
                    ('sampling', lambda: generate(temperature=0.8, top_p=0.9) and None)):
                capability(name, operation)
        if args.soak_seconds:
            summary, problem = soak(args, registry)
            soaked.update(summary)
            require(not problem, f'soak: {problem}')
    except ValueError as failure:
        error = str(failure)
    finally:
        for path in ('/healthz', '/readyz'):
            try:
                check('final' + path, lambda path=path: probe(path))
            except ValueError as failure:
                error = error or str(failure)
    failed = [row['capability'] for row in production if row['status'] == 'fail']
    error = error or (f'production capabilities failed: {", ".join(failed)}' if failed else None)
    return dict(pass_=error is None, checks=checks, **(dict(production=production) if args.production else {}),
                **(dict(soak=soaked) if soaked else {}), **(dict(error=error) if error else {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', help='Existing HTTP(S) server origin, e.g. http://127.0.0.1:8000')
    parser.add_argument('--model', help='Registered id; defaults to the first registry entry')
    parser.add_argument('--timeout', type=float, default=60, help='Socket timeout in seconds (default: 60)')
    parser.add_argument('--concurrency', type=int, help='Simultaneous requests (default: 2, or 4 with --soak-seconds)')
    parser.add_argument('--production', action='store_true',
                        help='Also exercise production OpenAI client patterns (CORS, content parts, usage, tools, sampling)')
    parser.add_argument('--soak-seconds', type=float, default=0,
                        help='Stream concurrently over every registered model for N seconds, then verify drained state')
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--prompt', default=PROMPT)
    parser.add_argument('--expect', default='4', help='Required literal substring in answers (default: 4)')
    args = parser.parse_args(argv)
    args.concurrency = args.concurrency or (4 if args.soak_seconds else 2)
    try:
        address = urlsplit(args.url)
        address.port
        require(address.scheme in ('http', 'https') and address.hostname and not address.username
                and not address.password and address.path in ('', '/') and not address.query and not address.fragment,
                'URL must be an HTTP(S) origin without credentials, query or fragment')
        require(math.isfinite(args.timeout) and args.timeout > 0 and args.concurrency >= 2
                and math.isfinite(args.soak_seconds) and args.soak_seconds >= 0
                and 0 < args.max_tokens <= 0xffffffff and args.prompt.strip() and args.expect,
                'Use a positive finite timeout, concurrency >= 2, positive u32 token limit and nonempty prompt/expect')
    except ValueError as error:
        parser.error(str(error))
    try:
        result = verify(args)
        print(json.dumps(result, ensure_ascii=True))
        return 0 if result['pass_'] else 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
