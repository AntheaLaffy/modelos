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
                    + "while not (job/'guest-launched').exists(): time.sleep(.01)\n"
                    + "assert not (job/'client-start.json').exists()\n"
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
                    for pid in json.loads((job / 'pids.json').read_text()) if (job / 'pids.json').exists() else []:
                        with test.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)

                class Guest:
                    host = 'guest'
                    pid = 4242
                    record = dict(vhost_threads=['4243'])
                    run_dir = job / 'guest'

                    def __enter__(self):
                        (job / 'guest-launched').touch()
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
                    self.assertEqual(events, ['launch', 'verify', 'guest-released'])

    def test_production_client_reads_the_final_route_after_initialization(self):
        import time
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            shim = job / 'client.py'
            shim.write_text(
                "import runpy,sys,types\n"
                f"sys.path.insert(0,{str(Path(perf.__file__).resolve().parents[1])!r})\n"
                "from eval import cold\n"
                "benchmark=types.ModuleType('sglang.benchmark')\n"
                "benchmark.one_batch_server=types.SimpleNamespace()\n"
                "sys.modules['sglang']=types.ModuleType('sglang')\n"
                "sys.modules['sglang.benchmark']=benchmark\n"
                "sys.modules['torch']=types.SimpleNamespace(__version__='fixture')\n"
                "sys.modules['requests']=types.SimpleNamespace(post=lambda *a,**k:None)\n"
                "cold.run_client=lambda job,cfg,activation:dict(pass_=True,model=cfg['model'],route=cfg['http_endpoint'])\n"
                f"runpy.run_path({str(Path(perf.__file__).with_name('perf_client.py'))!r},run_name='__main__')\n")
            cfg = dict(python=sys.executable, engine='modelos', model='before-boot',
                       cold_sample=True, http_endpoint='/generate')
            class Guest:
                pid = 42
                record = dict(vhost_threads=[])
                run_dir = job
                def poll(self): return None
            # Old receipts cannot release a fresh child or supply its result.
            for name in ('client-ready.json', 'client-start.json', 'client-done.json'):
                (job / name).write_text('{}')
            with perf._batch_client(job, cfg, 'client.log', client=shim) as child:
                self.assertFalse((job / 'client-start.json').exists())
                retained = list(job.glob('client-before-*/*.json'))
                self.assertEqual(len(retained), 3)
                self.assertTrue(all(path.read_text() == '{}' for path in retained))
                deadline = time.monotonic() + 5
                while not (job / 'client-ready.json').exists():
                    self.assertIsNone(child.poll(), (job / 'client.log').read_text())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                cfg.update(model='selected-model', http_endpoint='/generate/7')
                perf.save(job / 'job.json', cfg)
                result = perf._client_result(job, Guest(), 'http://guest:8000',
                                             'selected-model', child, 'client.log')
            self.assertEqual(result, dict(pass_=True, model='selected-model', route='/generate/7'))

    def test_scene_imports_overlap_boot_and_routes_are_filled_before_start(self):
        import http.client
        for scenario in ('success', 'boot-error', 'signal'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                job = Path(directory)
                corpus = job / 'corpus.jsonl'
                corpus.write_text('{}\n')
                cfg = dict(engine='modelos', python=sys.executable, corpus=str(corpus),
                           closed_shapes=[['128/1', 1]], closed_repeats=1, artifacts=[],
                           scene=dict(model='selected-model'))
                (job / 'inputs.json').write_text(json.dumps(dict(perf=cfg, build=dict(disk='disk'))))
                client = job / 'client.py'
                client.write_text(
                    "import json,os,sys,time\nfrom pathlib import Path\n"
                    "job=Path(sys.argv[1])\n(job/'pid').write_text(str(os.getpid()))\n"
                    "while not (job/'guest-launched').exists(): time.sleep(.01)\n"
                    "assert not (job/'client-start.json').exists()\n"
                    "(job/'client-ready.json').write_text('{}')\n"
                    "while not (job/'client-start.json').exists(): time.sleep(.01)\n"
                    "cfg=json.loads((job/'job.json').read_text())\n"
                    "assert cfg['http_endpoint']=='/generate/7',cfg\n"
                    "assert cfg['model']=='selected-model',cfg\n"
                    "assert cfg['closed_shapes']==[['128/1',1]],cfg\n"
                    "(job/'client-done.json').write_text(json.dumps(dict(pass_=True)))\n")
                events = []
                test = self

                class Guest:
                    host = 'guest'
                    pid = 4242
                    record = dict(vhost_threads=[])
                    run_dir = job / 'guest'

                    def __enter__(self):
                        # The child waits for launch before publishing ready: serial initialization deadlocks.
                        self.run_dir.mkdir()
                        (self.run_dir / 'eval-boot.log').write_text('SERVE_READY port=8000')
                        (job / 'guest-launched').touch()
                        events.append('launched')
                        if scenario == 'boot-error':
                            raise RuntimeError('named boot failure')
                        return self

                    def __exit__(self, *args):
                        if (job / 'pid').exists():
                            with test.assertRaises(ProcessLookupError):
                                os.kill(int((job / 'pid').read_text()), 0)
                        events.append('released')

                    def poll(self):
                        if scenario == 'signal':
                            os.kill(os.getpid(), signal.SIGTERM)
                        return None

                class Connection:
                    status = 200
                    def __init__(self, *a, **k): pass
                    def request(self, method, path, **k): self.path = path
                    def getresponse(self): return self
                    def read(self):
                        return json.dumps(dict(control_plane=True) if self.path == '/modelos_stats'
                            else dict(models=[dict(id='selected-model', state='ready', instance=7, live=0)])).encode()
                    def close(self): pass

                batch_client = perf._batch_client
                previous = {number: signal.getsignal(number)
                            for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
                try:
                    with patch.object(perf, '_batch_client', side_effect=lambda *a: (events.append('client-started') or batch_client(*a, client=client))), \
                         patch.object(perf, 'launch', return_value=Guest()), \
                         patch.object(perf, 'requested_role_memory', return_value=32768), \
                         patch.object(http.client, 'HTTPConnection', Connection), \
                         patch.object(perf, 'vendor', return_value=0x10de):
                        self.assertEqual(perf.guest(job), int(scenario != 'success'), (job / 'perf-done.json').read_text())
                finally:
                    for number, handler in previous.items():
                        signal.signal(number, handler)
                result = json.loads((job / 'perf-done.json').read_text())
                self.assertEqual(result['pass_'], scenario == 'success', result)
                if (job / 'pid').exists():
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int((job / 'pid').read_text()), 0)
                self.assertEqual(events, ['client-started', 'launched'] if scenario == 'boot-error'
                                 else ['client-started', 'launched', 'released'])


if __name__ == '__main__':
    unittest.main()
