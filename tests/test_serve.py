"""Readiness probes preserve subprocess exit diagnostics."""
import asyncio
from contextlib import contextmanager
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

from tools.serve import drain, wait_ready
from tools.smoke_serve import completion, events, read_body, request, stream


@contextmanager
def readiness_server(reply, body=b'', metrics_status=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(metrics_status if self.path == '/metrics' and metrics_status is not None else reply())
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/readyz'
        finally:
            server.shutdown()
            thread.join()


class ServeReadinessTests(unittest.TestCase):
    def test_exit_during_probe_keeps_code_and_bounded_log_tail(self):
        for status, timeout, exit_probe in ((503, 60, 1), (503, 0.001, 1), (200, 60, 1),
                                           (200, 60, 2), (503, 0.001, 2)):
            with self.subTest(status=status, timeout=timeout, exit_probe=exit_probe), tempfile.TemporaryDirectory() as temporary:
                log = Path(temporary) / 'eval-boot.log'
                with log.open('wb') as output, subprocess.Popen([
                    sys.executable, '-c',
                    "import sys; sys.stdin.read(); sys.stdout.buffer.write(b'old boot output\\n' + b'x' * 8192 + b'\\nboot failure \\xff\\n'); sys.exit(7)"],
                    stdin=subprocess.PIPE, stdout=output, stderr=output) as process:
                    probes = []

                    def reply():
                        probes.append(1)
                        if len(probes) < exit_probe:
                            return 200
                        process.stdin.close()
                        process.wait(timeout=5)
                        return status

                    with readiness_server(reply, b'modelos_instances{state="ready"} 1\n') as url:
                        with self.assertRaises(RuntimeError) as caught:
                            asyncio.run(asyncio.wait_for(wait_ready(process, url, timeout, log), 3))
                    message = str(caught.exception)
                    self.assertIn('VM exited before readiness (return code 7)', message)
                    self.assertIn(str(log), message)
                    self.assertIn('boot failure \ufffd', message)
                    self.assertNotIn('old boot output', message)
                    self.assertLess(len(message), 4500)

    def test_failed_or_truncated_metrics_cannot_establish_readiness(self):
        ready = b'modelos_instances{state="ready"} 1\n'
        with tempfile.TemporaryDirectory() as temporary, subprocess.Popen([
                sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as process:
            try:
                log = Path(temporary) / 'eval-boot.log'
                for status, body in ((503, ready), (404, ready), (200, ready + b' ' * (4 << 20))):
                    with self.subTest(status=status, size=len(body)), readiness_server(
                            lambda: 200, body, metrics_status=status) as url:
                        with self.assertRaisesRegex(RuntimeError, 'Model readiness timeout'):
                            asyncio.run(wait_ready(process, url, 0.001, log))
                with readiness_server(lambda: 200, ready) as url:
                    asyncio.run(wait_ready(process, url, 1, log))
                self.assertIsNone(process.poll())
            finally:
                process.stdin.close()
                process.wait(timeout=5)

    def test_already_exited_without_log_still_reports_code(self):
        with tempfile.TemporaryDirectory() as temporary, subprocess.Popen([
            sys.executable, '-c', 'raise SystemExit(3)']) as process:
            process.wait(timeout=5)
            log = Path(temporary) / 'missing.log'
            with self.assertRaises(RuntimeError) as caught:
                asyncio.run(wait_ready(process, 'http://127.0.0.1:1/readyz', 60, log))
            self.assertIn('return code 3', str(caught.exception))
            self.assertIn('Log unavailable:', str(caught.exception))

    def test_live_process_becomes_ready_or_times_out(self):
        with tempfile.TemporaryDirectory() as temporary, subprocess.Popen([
            sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as process:
            try:
                log = Path(temporary) / 'eval-boot.log'
                statuses = iter((503, 200, 503))
                with readiness_server(lambda: next(statuses, 503), b'modelos_instances{state="ready"} 1\n', metrics_status=200) as url:
                    asyncio.run(asyncio.wait_for(wait_ready(process, url, 60, log), 3))
                    with self.assertRaisesRegex(RuntimeError, 'Model readiness timeout; see '):
                        asyncio.run(wait_ready(process, url, 0.001, log))
                for body, expected, error in (
                        (b'modelos_instances{state="activating"} 1\n', 1, 'Model readiness timeout'),
                        (b'modelos_instances{state="ready"} 1\n', 3, 'Model readiness timeout'),
                        (b'modelos_instances{state="ready"} 1\nmodelos_instances{state="failed"} 2\n', 3, '2 of 3 models failed')):
                    with readiness_server(lambda: 200, body) as url, self.assertRaisesRegex(RuntimeError, error):
                        asyncio.run(wait_ready(process, url, 1, log, expected))
                with readiness_server(lambda: 200, b'modelos_instances{state="ready"} 3\n') as url:
                    asyncio.run(wait_ready(process, url, 1, log, 3))
                self.assertIsNone(process.poll())
            finally:
                process.stdin.close()
                process.wait(timeout=5)


@contextmanager
def wire_reply(body, media='text/event-stream', length=None):
    """Exercise the real HTTP chunk decoder over a socket with fragmented UTF-8."""
    client, peer = socket.socketpair()
    with client, peer:
        client.settimeout(3)
        chunks = b''.join(f'{len(body[i:i+7]):x}\r\n'.encode() + body[i:i+7] + b'\r\n'
                          for i in range(0, len(body), 7))
        wire = (f'HTTP/1.1 200 OK\r\nContent-Type: {media}\r\nTransfer-Encoding: chunked\r\n\r\n'.encode()
                + chunks + b'0\r\n\r\n')
        if length is not None:
            wire = f'HTTP/1.1 200 OK\r\nContent-Type: {media}\r\nContent-Length: {length}\r\n\r\n'.encode() + body

        def send():
            try:
                peer.sendall(wire)
                peer.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        sender = threading.Thread(target=send)
        sender.start()
        try:
            with HTTPResponse(client) as reply:
                reply.begin()
                yield reply
        finally:
            client.shutdown(socket.SHUT_RDWR)
            sender.join(timeout=3)


def sse_chunk(content='', reason=None):
    return ('data: ' + json.dumps(dict(id='reply-1', object='chat.completion.chunk',
            choices=[dict(index=0, delta=dict(content=content), finish_reason=reason)]), ensure_ascii=False)
            + '\n\n').encode()


class ServeSmokeTests(unittest.TestCase):
    def test_content_length_must_be_satisfied_even_with_complete_content(self):
        row = dict(object='chat.completion', choices=[dict(index=0, message=dict(content='4'), finish_reason='stop')])
        cases = [
            (b'healthy', 'text/plain', read_body),
            (json.dumps(row).encode(), 'application/json', completion),
            (sse_chunk('4') + sse_chunk(reason='stop') + b'data: [DONE]\n\n', 'text/event-stream', stream),
        ]
        for body, media, decode in cases:
            with self.subTest(media=media):
                with wire_reply(body, media, length=len(body)) as reply:
                    self.assertTrue(decode(reply))
                with wire_reply(body, media, length=len(body) + 7) as reply:
                    with self.assertRaisesRegex(ValueError, 'Content-Length'):
                        decode(reply)

    def test_stream_uses_http_chunks_and_sse_delimiters_independently(self):
        body = b': heartbeat\r\n\r\n' + sse_chunk('四') + sse_chunk(reason='stop') + b'data: [DONE]\n\n'
        with wire_reply(body) as reply:
            self.assertEqual(stream(reply), dict(text='四', finish_reason='stop'))
        with wire_reply(b'data: {\r\ndata: "value": 4}\r\n\r\n') as reply:
            self.assertEqual([json.loads(event) for event in events(reply)], [dict(value=4)])

    def test_stream_rejects_truncation_duplicate_termination_and_bad_content(self):
        valid = sse_chunk('4') + sse_chunk(reason='stop') + b'data: [DONE]\n\n'
        cases = [
            (sse_chunk('4'), 'lacks'),
            (sse_chunk('4') + b'data: [DONE]\n\n', 'without a finish'),
            (valid + b'data: [DONE]\n\n', 'after'),
            (valid + sse_chunk('extra'), 'after'),
            (sse_chunk(reason='stop') + sse_chunk('extra'), 'after finish'),
            (b'data: {}\n', 'blank-line'),
            (b'data: {}', 'Unterminated'),
            (b'data: not-json\n\n', 'Expecting value'),
            (sse_chunk('4').replace(b'reply-1', b'reply-2') + valid, 'id changed'),
        ]
        for body, message in cases:
            with self.subTest(message=message), wire_reply(body) as reply:
                with self.assertRaisesRegex(ValueError, message):
                    stream(reply)
        with wire_reply(b'data: \xff\n\n') as reply:
            with self.assertRaises(UnicodeDecodeError):
                stream(reply)
        with wire_reply(valid, 'application/json') as reply:
            with self.assertRaisesRegex(ValueError, 'text/event-stream'):
                stream(reply)

    def test_disconnect_returns_before_a_terminal_event(self):
        with wire_reply(sse_chunk() + sse_chunk('one')) as reply:
            self.assertEqual(stream(reply, disconnect=True), dict(text='one', disconnected=True))
        with wire_reply(sse_chunk('one', 'stop')) as reply:
            with self.assertRaisesRegex(ValueError, 'before client disconnect'):
                stream(reply, disconnect=True)

    def test_stream_usage_requires_a_nonnegative_integer_token_count(self):
        for count in (0, 2, -1, True, False, None, 2.5, '2'):
            body = (sse_chunk('4') + sse_chunk(reason='stop') + b'data: '
                    + json.dumps(dict(choices=[], usage=dict(completion_tokens=count))).encode()
                    + b'\n\ndata: [DONE]\n\n')
            with self.subTest(count=count), wire_reply(body) as reply:
                if type(count) is int and count >= 0:
                    self.assertEqual(stream(reply, usage=True)['usage']['completion_tokens'], count)
                else:
                    with self.assertRaisesRegex(ValueError, 'Invalid SSE usage chunk'):
                        stream(reply, usage=True)

    def test_json_completion_requires_text_and_a_terminal_reason(self):
        row = dict(object='chat.completion', choices=[dict(index=0, message=dict(content='4'), finish_reason='stop')])
        with wire_reply(json.dumps(row).encode(), 'application/json') as reply:
            self.assertEqual(completion(reply), dict(text='4', finish_reason='stop'))
        for change in (dict(message={}), dict(finish_reason=None)):
            altered = dict(row, choices=[dict(row['choices'][0], **change)])
            with wire_reply(json.dumps(altered).encode(), 'application/json') as reply:
                with self.assertRaises(ValueError):
                    completion(reply)

    def test_json_completion_accepts_tool_calls_with_empty_content(self):
        call = [dict(id='call_1', type='function', function=dict(name='add', arguments='{}'))]
        for content in (None, ''):
            row = dict(object='chat.completion', choices=[dict(index=0, finish_reason='tool_calls',
                       message=dict(content=content, tool_calls=call))])
            with wire_reply(json.dumps(row).encode(), 'application/json') as reply:
                self.assertEqual(completion(reply), dict(text='', finish_reason='tool_calls', tool_calls=call))

    def test_http_status_is_not_hidden(self):
        with readiness_server(lambda: 503) as url:
            with self.assertRaisesRegex(ValueError, '/readyz: HTTP 503'):
                with request(url.rsplit('/', 1)[0], '/readyz', 1):
                    self.fail('503 accepted')
        with readiness_server(lambda: 200) as url:
            with request(url.rsplit('/', 1)[0], '/readyz', 1) as reply:
                self.assertEqual(read_body(reply), '')

    def test_cli_reports_failure_and_still_checks_final_health(self):
        script = str(Path(__file__).resolve().parents[1] / 'tools/smoke_serve.py')
        with readiness_server(lambda: 503) as url:
            run = subprocess.run([sys.executable, script, url.rsplit('/', 1)[0]],
                                 capture_output=True, text=True, timeout=5)
        self.assertEqual((run.returncode, run.stderr), (1, ''))
        result = json.loads(run.stdout)
        self.assertFalse(result['pass_'])
        self.assertEqual([row['check'] for row in result['checks']], ['/healthz', 'final/healthz', 'final/readyz'])
        self.assertTrue(all(not row['pass_'] and 'HTTP 503' in row['error'] for row in result['checks']))
        for extra in (['--timeout', 'nan'], ['--concurrency', '1'], ['--expect', '']):
            run = subprocess.run([sys.executable, script, 'http://127.0.0.1:1', *extra],
                                 capture_output=True, text=True, timeout=5)
            self.assertEqual(run.returncode, 2)


@contextmanager
def serving_endpoint(leak=False, broken=None, cors=None, ids=('a', 'b'), response_origin='*', completion_tokens=2):
    """A small OpenAI-style endpoint; `leak` pins an active request, `broken` answers 500 for that model."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def send(self, status, body=b'', media='application/json', **headers):
            self.send_response(status)
            self.send_header('Content-Type', media)
            self.send_header('Content-Length', str(len(body)))
            if self.command != 'OPTIONS' and self.headers.get('Origin') and response_origin is not None:
                self.send_header('Access-Control-Allow-Origin', response_origin)
            for key, value in headers.items():
                self.send_header(key.replace('_', '-'), value)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send(204, **(cors if cors is not None else dict(
                Access_Control_Allow_Origin='*', Access_Control_Allow_Headers='Authorization, *')))

        def do_GET(self):
            if self.path == '/v1/models':
                self.send(200, json.dumps(dict(object='list', data=[dict(id=name) for name in ids])).encode())
            else:
                self.send(200, b'modelos_active_requests %d\n' % leak, 'text/plain')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if body['model'] == broken:
                return self.send(500, b'boom')
            reason = 'stop'
            if not body.get('stream'):
                message = dict(role='assistant', content='' if body.get('stop') else '4')
                return self.send(200, json.dumps(dict(object='chat.completion', choices=[
                    dict(index=0, message=message, finish_reason=reason)])).encode())
            rows = [sse_chunk('4'), sse_chunk('4'), sse_chunk(reason='stop')]
            if body.get('stream_options'):
                rows.append(b'data: ' + json.dumps(dict(choices=[], usage=dict(completion_tokens=completion_tokens))).encode() + b'\n\n')
            payload = b''.join(rows) + b'data: [DONE]\n\n'
            try:
                self.send(200, payload, 'text/event-stream')
            except OSError:
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}'
        finally:
            server.shutdown()
            thread.join()


class ServeProductionTests(unittest.TestCase):
    def run_smoke(self, url, *extra):
        script = str(Path(__file__).resolve().parents[1] / 'tools/smoke_serve.py')
        run = subprocess.run([sys.executable, script, url, '--timeout', '3', *extra],
                             capture_output=True, text=True, timeout=60)
        return run.returncode, json.loads(run.stdout)

    def test_production_capabilities_are_recorded_and_baseline_is_unchanged(self):
        with serving_endpoint() as url:
            code, plain = self.run_smoke(url)
            self.assertEqual((code, 'production' in plain, 'soak' in plain), (0, False, False))
            code, result = self.run_smoke(url, '--production')
        self.assertEqual(code, 0, result)
        self.assertEqual({row['status'] for row in result['production']}, {'pass'})
        self.assertEqual(len(result['production']), 7)

    def test_preflight_validates_origin_and_requested_headers(self):
        cases = [
            ('*', 'Authorization, *', True),
            ('https://client.example', 'CONTENT-TYPE, aUtHoRiZaTiOn', True),
            ('*', 'authorization,content-type', True),
            ('*', None, False),
            ('*', '*', False),
            ('*', 'content-type', False),
            ('*', 'authorization', False),
            ('https://other.example', 'authorization, content-type', False),
            (None, 'authorization, content-type', False),
        ]
        for origin, headers, allowed in cases:
            cors = {key: value for key, value in dict(
                Access_Control_Allow_Origin=origin, Access_Control_Allow_Headers=headers).items()
                if value is not None}
            with self.subTest(origin=origin, headers=headers), serving_endpoint(cors=cors) as url:
                code, result = self.run_smoke(url, '--production')
                preflight = next(row for row in result['production'] if row['capability'] == 'cors_preflight')
                self.assertEqual((code, preflight['status']), (0, 'pass') if allowed else (1, 'fail'), result)
                self.assertTrue(all(row['pass_'] for row in result['checks']))

    def test_invalid_usage_fails_production_and_soak_without_counting_tokens(self):
        for count in (-1, True):
            with self.subTest(count=count), serving_endpoint(completion_tokens=count) as url:
                code, result = self.run_smoke(url, '--production', '--soak-seconds', '1')
                usage = next(row for row in result['production'] if row['capability'] == 'stream_usage')
                self.assertEqual((code, usage['status']), (1, 'fail'), result)
                self.assertIn('Invalid SSE usage chunk', usage['error'])
                self.assertTrue(all(row['pass_'] for row in result['checks']))
                self.assertEqual(result['soak']['tokens'], 0)
                self.assertTrue(all(row['failed'] and not row['completed']
                                    for row in result['soak']['models'].values()))

    def test_cors_checks_the_completion_response_after_successful_preflight(self):
        for origin, allowed in (('*', True), ('https://client.example', True),
                                (None, False), ('https://other.example', False)):
            with self.subTest(origin=origin), serving_endpoint(response_origin=origin) as url:
                code, result = self.run_smoke(url, '--production')
                preflight = next(row for row in result['production'] if row['capability'] == 'cors_preflight')
                self.assertEqual((code, preflight['status']), (0, 'pass') if allowed else (1, 'fail'), result)
                self.assertTrue(all(row['pass_'] for row in result['checks']))
                if not allowed:
                    self.assertIn('Completion response does not allow the requested origin', preflight['error'])
        with serving_endpoint(response_origin=None) as url:
            code, result = self.run_smoke(url)
        self.assertEqual(code, 0, result)

    def test_soak_reports_percentiles_for_every_model_and_fails_on_leak_or_5xx(self):
        for count in (2, 5, 10):
            ids = [f'entry-{i}' for i in range(count)]
            with self.subTest(count=count), serving_endpoint(ids=ids) as url:
                code, result = self.run_smoke(url, '--soak-seconds', '1')
                soak = result['soak']
                self.assertEqual((code, soak['concurrency'], soak['active_requests_after_drain']), (0, 4, 0), result)
                self.assertEqual(set(soak['models']), set(ids))
                self.assertTrue(all(row['completed'] and row['disconnected'] and not row['failed']
                                    for row in soak['models'].values()), soak)
                self.assertTrue(soak['tokens'] and soak['ttft_ms']['p99'] is not None and soak['tpot_ms']['p50'] is not None)
        with serving_endpoint(leak=True) as url:
            code, result = self.run_smoke(url, '--soak-seconds', '1', '--timeout', '1')
        self.assertEqual(code, 1)
        self.assertIn('active requests after drain', result['error'])
        with serving_endpoint(broken='b') as url:
            code, result = self.run_smoke(url, '--soak-seconds', '1')
        self.assertEqual(code, 1)
        self.assertGreater(result['soak']['server_errors'], 0)
        self.assertIn('HTTP 5xx', result['error'])


class ServeModelDisksTests(unittest.TestCase):
    def test_receipt_attaches_boot_and_model_disks_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ('boot.raw', 'flash-parts.raw', 'pack.raw'):
                (tmp / name).write_bytes(b'')
            serve = str(Path(__file__).resolve().parents[1] / 'tools/serve.py')
            for extra, expected in ((dict(model_disks=[dict(path='flash-parts.raw'), dict(path='pack.raw')]), 1),
                                    (dict(model_disks=[dict(path='pack.raw')]), 1),
                                    (dict(model_disks=[dict(path='pack.raw')] * 3, models=[0, 1], graphs=[2]), 3)):
                receipt = tmp / 'image.json'
                receipt.write_text(json.dumps(dict(disk='boot.raw', **extra)))
                run = subprocess.run([sys.executable, serve, '--image', str(receipt), '--dry-run'], capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result['expected_models'], expected)
                self.assertEqual([row['path'] for row in result['model_disks']], [str(tmp / row['path']) for row in extra['model_disks']])
            run = subprocess.run([sys.executable, serve, '--image', str(receipt), '--model-disk', str(tmp / 'pack.raw'), '--dry-run'], capture_output=True, text=True, timeout=30)
            self.assertEqual(json.loads(run.stdout)['expected_models'], 1, run.stderr)

    def test_receipt_without_boot_disk_is_explained(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / 'image.json'
            receipt.write_text(json.dumps(dict(disk=None, model_disks=[])))
            serve = str(Path(__file__).resolve().parents[1] / 'tools/serve.py')
            run = subprocess.run([sys.executable, serve, '--image', str(receipt), '--dry-run'], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 1)
            self.assertIn('names no boot disk', run.stderr)


class ServeShutdownTests(unittest.TestCase):
    def test_drain_waits_for_open_connection_then_cancels_hung_one(self):
        async def scenario():
            server = await asyncio.start_server(lambda r, w: None, '127.0.0.1', 0)
            done, hung = asyncio.create_task(asyncio.sleep(0.2)), asyncio.create_task(asyncio.sleep(60))
            await drain(server, {done}, 5)
            self.assertTrue(done.done() and not done.cancelled())
            await drain(server, {hung}, 0.1)
            self.assertTrue(hung.cancelled())
        asyncio.run(scenario())

    def test_missing_qemu_fails_with_json_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'boot.raw').write_bytes(b'')
            serve = str(Path(__file__).resolve().parents[1] / 'tools/serve.py')
            run = subprocess.run([sys.executable, serve, '--image', str(Path(tmp) / 'boot.raw'), '--evidence-root', tmp],
                                 capture_output=True, text=True, timeout=30, env=dict(PATH=tmp))
            self.assertEqual(run.returncode, 1)
            self.assertIn('qemu-system-x86_64 is not on PATH', json.loads(run.stderr)['error'])
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['boot.raw'])
