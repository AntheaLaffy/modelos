"""Watchdog interruption retains incident evidence and stops recovery."""
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


class WatchdogTests(unittest.TestCase):
    def test_probe_paths_require_leading_slash(self):
        for option in ('--health-path', '--ready-path'):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as temporary:
                run = subprocess.run([sys.executable, str(ROOT / 'tools/watchdog.py'), 'http://127.0.0.1:1',
                                      option, 'healthz', '--samples', '1', '--evidence-root', temporary],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn('must start with /', run.stderr)
                self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_url_query_or_fragment_is_rejected_before_probing(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(200 if self.path == '/' else 503)
                self.send_header('Content-Length', '0')
                self.end_headers()

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temporary, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for suffix in ('#dashboard', '?view=status', '#', '?'):
                    with self.subTest(suffix=suffix):
                        evidence = Path(temporary) / 'evidence'
                        run = subprocess.run([
                            sys.executable, str(ROOT / 'tools/watchdog.py'),
                            f'http://127.0.0.1:{server.server_port}{suffix}',
                            '--samples', '1', '--failures', '1', '--dry-run', '--evidence-root', str(evidence)],
                            capture_output=True, text=True, timeout=5)
                        self.assertEqual(run.returncode, 2, run.stdout)
                        self.assertIn('without query or fragment', run.stderr)
                        self.assertFalse(evidence.exists())
                        self.assertEqual(requests, [])
            finally:
                server.shutdown()
                thread.join()

    def test_short_health_body_counts_as_failure_and_retains_recovery_exit(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', '8')
                self.end_headers()
                self.wfile.write(b'ok')
                self.close_connection = True

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temporary, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                run = subprocess.run([
                    sys.executable, str(ROOT / 'tools/watchdog.py'), f'http://127.0.0.1:{server.server_port}',
                    '--samples', '3', '--interval', '0.01', '--failures', '2', '--evidence-root', temporary,
                    '--restart-command', shlex.join([sys.executable, '-c', 'raise SystemExit(7)'])],
                    capture_output=True, text=True, timeout=10)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual((run.returncode, run.stderr), (1, ''))
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            self.assertEqual([row['consecutive_failures'] for row in rows], [1, 2, 3])
            self.assertTrue(all(not row['healthy'] for row in rows))
            for row in rows:
                for probe in row['probes'].values():
                    self.assertIsNone(probe['status'])
                    self.assertIn('Content-Length', probe['error'])
            incidents = list(Path(temporary).glob('watchdog-*/incident.json'))
            self.assertEqual(len(incidents), 1)
            incident = json.loads(incidents[0].read_text())
            self.assertEqual(incident['recovery_returncode'], 7)
            self.assertEqual(incident['sample'], 2)

    def test_interrupted_recovery_retains_incident(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            handler = partial(SimpleHTTPRequestHandler, directory=temporary)
            with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    for number in (signal.SIGINT, signal.SIGTERM):
                        with self.subTest(signal=number):
                            evidence = root / number.name
                            command = shlex.join([sys.executable, '-c',
                                'import os,time; print(os.getpid(),flush=True); time.sleep(60)'])
                            process = subprocess.Popen([
                                sys.executable, str(ROOT / 'tools/watchdog.py'),
                                f'http://127.0.0.1:{server.server_port}', '--failures', '1',
                                '--restart-command', command, '--restart-timeout', '30',
                                '--evidence-root', str(evidence)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                            try:
                                deadline = time.monotonic() + 10
                                while time.monotonic() < deadline:
                                    logs = list(evidence.glob('watchdog-*/recovery.log'))
                                    if logs and logs[0].read_text().strip():
                                        break
                                    if process.poll() is not None:
                                        self.fail(f'Watchdog exited before recovery: {process.communicate()}')
                                    time.sleep(0.01)
                                else:
                                    self.fail('Recovery did not start')
                                recovery_pid = int(logs[0].read_text())
                                process.send_signal(number)
                                stdout, stderr = process.communicate(timeout=10)
                                self.assertEqual(process.returncode, 128 + number, (stdout, stderr))
                                with self.assertRaises(ProcessLookupError):
                                    os.kill(recovery_pid, 0)
                                incident = json.loads((logs[0].parent / 'incident.json').read_text())
                                self.assertEqual(incident['recovery_error'], 'Recovery interrupted')
                                self.assertEqual(incident['recovery_argv'], shlex.split(command))
                                self.assertFalse(incident['healthy'])
                                self.assertTrue((logs[0].parent / 'health.json').is_file())
                            finally:
                                if process.poll() is None:
                                    process.send_signal(signal.SIGTERM)
                                process.communicate(timeout=10)
                finally:
                    server.shutdown()
                    thread.join()
