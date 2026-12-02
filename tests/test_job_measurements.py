"""The job controller owns measured workers, their leases and terminal results."""
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from eval import job


class JobMeasurements(unittest.TestCase):
    def test_performance_lifecycle_and_cold_samples_use_the_job_controller(self):
        for mode in ('perf', 'cpu-only', 'lifecycle', 'cold', 'receipt-error', 'exit-error'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'eval').mkdir()
                jobs = root / 'jobs'
                output = jobs / 'measurement'
                output.mkdir(parents=True)
                lock = root / 'gpu.lock'
                events = root / 'events.jsonl'
                # The guest seam is a real disposable process. It observes the
                # inherited GPU lease and emits the same worker receipt contract.
                (root / 'eval/perf.py').write_text(textwrap.dedent(f'''
                    import fcntl,json,os,sys
                    from pathlib import Path
                    output=Path(sys.argv[1])
                    inputs=json.loads((output/'inputs.json').read_text())
                    cfg=inputs.get('perf') or inputs['lifecycle']
                    assert 'cold_start' not in cfg
                    with open({str(lock)!r},'a') as lease:
                        try:
                            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            locked=False
                        except BlockingIOError:
                            locked=True
                        assert locked == (cfg.get('profile')!='cpu-only')
                    row=dict(pass_=not cfg.get('receipt_error'),complete=5)
                    if cfg.get('receipt_error'): row['error']='named measurement failure'
                    if cfg.get('cold_sample'):
                        row['cold_start']=dict(qemu_to_first_ns=42)
                    with open({str(events)!r},'a') as stream:
                        stream.write(json.dumps(dict(pid=os.getpid(),directory=str(output)))+'\\n')
                    (output/'perf-done.json').write_text(json.dumps(row))
                    raise SystemExit(7 if cfg.get('exit_error') else 0)
                    '''))
                cfg = dict(engine='modelos', artifacts=[])
                if mode == 'cpu-only': cfg['profile'] = 'cpu-only'
                if mode == 'cold': cfg['cold_start'] = dict(samples=2)
                if mode == 'receipt-error': cfg['receipt_error'] = True
                if mode == 'exit-error': cfg['exit_error'] = True
                inputs = dict(suite='gpu' if mode == 'lifecycle' else 'perf',
                              build={}, boundary='fixture', **{
                                  'lifecycle' if mode == 'lifecycle' else 'perf': cfg})
                (output / 'inputs.json').write_text(json.dumps(inputs))
                (output / 'oracle.json').write_text('{}')
                (output / 'loadgen').touch()
                failed = mode in ('receipt-error', 'exit-error')
                with patch.object(job, 'REPO', root), patch.object(job, 'BASE', jobs), \
                     patch.dict(job.paths, gpu_lock=lock), patch('signal.signal'):
                    self.assertEqual(job.run(output), int(failed))
                receipt = json.loads((output / 'done.json').read_text())
                self.assertEqual(receipt['pass_'], not failed)
                launched = [json.loads(line) for line in events.read_text().splitlines()]
                self.assertEqual(len(launched), 2 if mode == 'cold' else 1)
                for worker in launched:
                    with self.assertRaises(ProcessLookupError): os.kill(worker['pid'], 0)
                if failed:
                    self.assertIn('error', receipt)
                    self.assertTrue((output / 'perf-done.json').exists())
                elif mode == 'cold':
                    samples = receipt['measurements']['cold_start']
                    self.assertEqual([row['sample'] for row in samples], [0, 1])
                    self.assertEqual([row['qemu_to_first_ns'] for row in samples], [42, 42])
                    self.assertEqual(json.loads((output / 'cold-start.json').read_text())['samples'], samples)
                else:
                    key = 'lifecycle' if mode == 'lifecycle' else 'measurements'
                    self.assertEqual(receipt[key]['complete'], 5)


if __name__ == '__main__':
    unittest.main()
