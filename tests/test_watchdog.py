"""Watchdog interruption retains incident evidence and stops recovery."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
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
