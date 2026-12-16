#!/usr/bin/env python3
"""Check an existing HTTP serving endpoint using only the standard library."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import math
import sys
from threading import Barrier
from urllib.parse import urlsplit

LIMIT = 4 << 20
PROMPT = 'What is two plus two? Reply with the single digit answer.'


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def request(url, path, timeout, body=None):
    address = urlsplit(url)
    connection = (HTTPSConnection if address.scheme == 'https' else HTTPConnection)(
        address.hostname, address.port, timeout=timeout)
    try:
        connection.request('GET' if body is None else 'POST', path,
                           body=None if body is None else json.dumps(body).encode(),
                           headers={'Content-Type': 'application/json', 'Connection': 'close'})
        with connection.getresponse() as reply:
            if reply.status != 200:
                raise ValueError(f'{path}: HTTP {reply.status}: {reply.read(1024).decode("utf-8", "replace")}')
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
    text = selected.get('message', {}).get('content')
    reason = selected.get('finish_reason')
    require(isinstance(text, str), 'Missing completion text')
    require(reason in ('stop', 'length'), 'Missing completion finish reason')
    return dict(text=text, finish_reason=reason)


def stream(reply, disconnect=False):
    text, reason, done, identity = '', None, False, None
    for data in events(reply):
        require(not done, 'SSE data after [DONE]')
        if data == '[DONE]':
            require(reason is not None, 'SSE ended without a finish reason')
            done = True
            continue
        row = json.loads(data)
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
        reason = selected.get('finish_reason')
        require(reason in (None, 'stop', 'length'), 'Invalid SSE finish reason')
        if disconnect and content:
            require(reason is None, 'Stream finished before client disconnect')
            return dict(text=text, disconnected=True)
    require(done, 'SSE lacks [DONE]')
    require(not disconnect, 'Stream ended before client disconnect')
    return dict(text=text, finish_reason=reason)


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
        body = dict(model=selected, messages=[dict(role='user', content=args.prompt)],
                    max_tokens=args.max_tokens, temperature=0, stream=False)
        body.update(overrides)
        disconnect = body.pop('disconnect', False)
        with request(args.url, '/v1/chat/completions', args.timeout, body) as reply:
            return stream(reply, disconnect) if body['stream'] else completion(reply)

    def coherent(result):
        require(result['text'].strip() and args.expect in result['text'],
                f'Expected {args.expect!r} in nonempty output: {result["text"]!r}')
        return result

    error = None
    try:
        for path in ('/healthz', '/readyz', '/metrics'):
            check(path, lambda path=path: probe(path))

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
    except ValueError as failure:
        error = str(failure)
    finally:
        for path in ('/healthz', '/readyz'):
            try:
                check('final' + path, lambda path=path: probe(path))
            except ValueError as failure:
                error = error or str(failure)
    return dict(pass_=error is None, checks=checks, **(dict(error=error) if error else {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url', help='Existing HTTP(S) server origin, e.g. http://127.0.0.1:8000')
    parser.add_argument('--model', help='Registered id; defaults to the first registry entry')
    parser.add_argument('--timeout', type=float, default=60, help='Socket timeout in seconds (default: 60)')
    parser.add_argument('--concurrency', type=int, default=2, help='Simultaneous requests (default: 2)')
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--prompt', default=PROMPT)
    parser.add_argument('--expect', default='4', help='Required literal substring in answers (default: 4)')
    args = parser.parse_args(argv)
    try:
        address = urlsplit(args.url)
        address.port
        require(address.scheme in ('http', 'https') and address.hostname and not address.username
                and not address.password and address.path in ('', '/') and not address.query and not address.fragment,
                'URL must be an HTTP(S) origin without credentials, query or fragment')
        require(math.isfinite(args.timeout) and args.timeout > 0 and args.concurrency >= 2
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
