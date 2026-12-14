"""Readiness probes preserve subprocess exit diagnostics."""
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from tools.serve import wait_ready


@contextmanager
def readiness_server(reply):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(reply())
            self.send_header('Content-Length', '0')
            self.end_headers()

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
        for status, timeout in ((503, 60), (503, 0.001), (200, 60)):
            with self.subTest(status=status, timeout=timeout), tempfile.TemporaryDirectory() as temporary:
                log = Path(temporary) / 'eval-boot.log'
                with log.open('wb') as output, subprocess.Popen([
                    sys.executable, '-c',
                    "import sys; sys.stdin.read(); sys.stdout.buffer.write(b'old boot output\\n' + b'x' * 8192 + b'\\nboot failure \\xff\\n'); sys.exit(7)"],
                    stdin=subprocess.PIPE, stdout=output, stderr=output) as process:
                    def reply():
                        process.stdin.close()
                        process.wait(timeout=5)
                        return status

                    with readiness_server(reply) as url:
                        with self.assertRaises(RuntimeError) as caught:
                            asyncio.run(asyncio.wait_for(wait_ready(process, url, timeout, log), 3))
                    message = str(caught.exception)
                    self.assertIn('VM exited before readiness (return code 7)', message)
                    self.assertIn(str(log), message)
                    self.assertIn('boot failure \ufffd', message)
                    self.assertNotIn('old boot output', message)
                    self.assertLess(len(message), 4500)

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
                with readiness_server(lambda: next(statuses)) as url:
                    asyncio.run(asyncio.wait_for(wait_ready(process, url, 60, log), 3))
                    with self.assertRaisesRegex(RuntimeError, 'Model readiness timeout; see '):
                        asyncio.run(wait_ready(process, url, 0.001, log))
                self.assertIsNone(process.poll())
            finally:
                process.stdin.close()
                process.wait(timeout=5)
