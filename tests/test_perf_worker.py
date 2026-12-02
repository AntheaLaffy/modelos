"""Performance worker lifecycle with real client processes and a guest substitute."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

from eval import perf


class PerfWorker(unittest.TestCase):
    def test_client_lifetime_and_terminal_receipt(self):
        # The same owned client must end before the guest releases its resources,
        # on success, client failure, guest failure, and the run20 termination path.
        for scenario in ('success', 'client-error', 'guest-error', 'signal', 'launch-error', 'init-error'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                job = Path(directory)
                cfg = dict(engine='vllm', python=sys.executable, payload=['server'],
                           replay='trace', oracle_provenance='fixture', artifacts=[])
                (job / 'inputs.json').write_text(json.dumps(dict(perf=cfg)))
                client = job / 'client.py'
                client.write_text(
                    "import json,os,subprocess,sys,time\nfrom pathlib import Path\n"
                    "job=Path(sys.argv[1])\n"
                    "descendant=subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)'])\n"
                    "(job/'pids.json').write_text(json.dumps([os.getpid(),descendant.pid]))\n"
                    + ("raise SystemExit(2)\n" if scenario == 'init-error' else '')
                    + "(job/'client-ready.json').write_text('{}')\n"
                    "while not (job/'client-start.json').exists(): time.sleep(.01)\n"
                    + ("time.sleep(600)\n" if scenario in ('guest-error', 'signal') else '')
                    + "(job/'client-done.json').write_text(json.dumps("
                    + repr(dict(pass_=scenario != 'client-error', error='named client failure')
                           if scenario == 'client-error' else dict(pass_=True, complete=5))
                    + "))\n"
                    + ("raise SystemExit(3)\n" if scenario == 'client-error' else ''))
                events = []
                test = self

                def assert_reaped():
                    for pid in json.loads((job / 'pids.json').read_text()):
                        with test.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)

                class Guest:
                    host = 'guest'
                    pid = 4242
                    record = dict(vhost_threads=['4243'])
                    run_dir = job / 'guest'

                    def __enter__(self):
                        test.assertTrue((job / 'client-ready.json').exists())
                        events.append('launch')
                        if scenario == 'launch-error':
                            raise RuntimeError('named launch failure')
                        return self

                    def __exit__(self, *args):
                        assert_reaped()
                        events.append('guest-released')

                    def verify(self):
                        events.append('verify')

                    def poll(self):
                        if (job / 'client-start.json').exists():
                            if scenario == 'guest-error':
                                return 7
                            if scenario == 'signal':
                                os.kill(os.getpid(), signal.SIGTERM)
                        return None

                batch_client = perf._batch_client
                previous = {number: signal.getsignal(number)
                            for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
                try:
                    with patch.object(perf, '_batch_client',
                                      side_effect=lambda *a: batch_client(*a, client=client)), \
                         patch.object(perf, 'launch', return_value=Guest()), \
                         patch.object(perf, 'served_model', return_value='selected-model'), \
                         patch.object(perf, 'vendor', return_value=0x10de):
                        self.assertEqual(perf.guest(job), int(scenario != 'success'),
                                         (job / 'perf-done.json').read_text())
                finally:
                    for number, handler in previous.items():
                        signal.signal(number, handler)
                assert_reaped()
                result = json.loads((job / 'perf-done.json').read_text())
                self.assertEqual(result['pass_'], scenario == 'success')
                self.assertEqual(result['vendor_after'], '0x10de')
                if scenario == 'success':
                    self.assertEqual(result['complete'], 5)
                    start = json.loads((job / 'client-start.json').read_text())
                    self.assertEqual(start['served_model'], 'selected-model')
                    self.assertEqual(start['qemu_pids'], [4242, 4243])
                elif scenario == 'client-error':
                    self.assertIn('named client failure', result['error'])
                elif scenario == 'signal':
                    self.assertIn('terminated by signal', result['error'])
                if scenario not in ('launch-error', 'init-error'):
                    self.assertEqual(events[-1], 'guest-released')
                if scenario == 'init-error':
                    self.assertEqual(events, [])


if __name__ == '__main__':
    unittest.main()
