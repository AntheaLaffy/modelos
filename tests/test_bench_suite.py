"""Exercise hourly scheduling and failure isolation without a device."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from eval.bench import suite


class HourlySuite(unittest.TestCase):
    def batch(self, *, dry=False, failure=None, elapsed=False, part='RQ2'):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            evidence = root/'eval/bench/evidence'
            evidence.mkdir(parents=True)
            for filename in ('libsmctrl-function-r2', 'ktransformers-v0.7.2-architecture', 'xsched-function-r3'):
                (evidence/(filename+'.json')).write_text(json.dumps(dict(
                    native_function_pass=True, supported=True, exit=0)))
            jobs = [dict(names=[name], limit_s=60, window_s=None,
                         vendor=name.startswith('baseline'), timing=dict(setup_s=None))
                    for name in ('independent-a', 'independent-b', 'baseline-a', 'baseline-b')]
            launched = []

            def run(item, cfg, out, deadline, build):
                name = item['names'][0]
                launched.append(name)
                if name == 'baseline-a' or (failure == 'independent' and name == 'independent-a'):
                    if failure == 'exception':
                        raise RuntimeError('submission failed')
                    return dict(exitcode=1, censored=failure == 'timeout',
                                error='timeout' if failure == 'timeout' else 'exit 1',
                                missing_outputs=['ttft_p50_ms'])
                return dict(exitcode=0, censored=False, missing_outputs=[])

            def provision(repo, configs, out, fetch):
                return [dict(path='missing.bin', error='absent')] if (
                    failure == 'inputs' and configs[0][0] == 'baseline-a') else []

            def dry_run(args, **kwargs):
                if failure == 'interrupt' and args.experiment == 'baseline-a':
                    raise KeyboardInterrupt('batch deadline')
                if failure == 'dry' and args.experiment == 'baseline-a':
                    raise SystemExit('invalid input')
                self.assertTrue(args.dry_run)
                return 0

            for owner, name, replacement in (
                (suite, 'ROOT', root), (suite, 'ONCE', root/'once'),
                (suite, 'receipts', lambda *args: {}),
                (suite, 'plan', lambda history: ({'RQ1' if part.startswith('RQ1') else part: jobs}, [])),
                (suite, 'scene', lambda name: {}),
                (suite, 'prepare', lambda *args, **kwargs: {}),
                (suite, 'run_job', run),
                (suite, 'figure_inputs', lambda *args: None),
                (suite, 'figure_numbers', lambda *args: None),
                (suite.bench, 'manifest', lambda: {j['names'][0]: {} for j in jobs}),
                (suite.bench, 'cmd_run', dry_run)):
                stack.enter_context(patch.object(owner, name, replacement))
            stack.enter_context(patch('eval.bench.inputs.provision', provision))
            stack.enter_context(patch.object(suite.subprocess, 'check_output', return_value='fixture-commit'))
            stack.enter_context(patch.dict(os.environ, RUNNER_NAME='modelos-g485'))
            stack.enter_context(patch('builtins.print'))
            if elapsed:
                stack.enter_context(patch.object(suite.time, 'monotonic', side_effect=[0]+[1800]*50))
            out = root/'out'
            stack.enter_context(patch.object(sys, 'argv', ['suite', '--out', str(out), '--part', part]
                                              + (['--dry-run'] if dry else [])))
            self.assertEqual(suite.main(), 1)
            report = json.loads((out/'suite.json').read_text())
            self.assertFalse(report['batch_complete'])
            return report, launched

    def test_failure_keeps_every_pending_baseline_and_independent_point(self):
        for failure in ('exit', 'timeout', 'exception', 'inputs', 'dry'):
            with self.subTest(failure=failure):
                report, launched = self.batch(failure=failure)
                jobs = report['parts']['RQ2']['jobs']
                self.assertEqual([j['points'][0] for j in jobs],
                                 ['baseline-a', 'baseline-b', 'independent-a', 'independent-b'])
                self.assertTrue(jobs[0]['error'])
                self.assertTrue(jobs[0]['missing_outputs'])
                self.assertEqual(launched[-3:], ['baseline-b', 'independent-a', 'independent-b'])
                self.assertTrue(all(j['exitcode'] == 0 for j in jobs[1:]))
                self.assertEqual(report['total_hard_bound_s'], 1800)

    def test_dry_run_continues_after_one_preflight_failure_without_booting(self):
        report, launched = self.batch(dry=True, failure='dry')
        self.assertEqual(launched, [])
        self.assertFalse(report['gpu_started'])
        self.assertEqual([j.get('status') for j in report['parts']['RQ2']['jobs'][1:]], ['resolved']*3)

    def test_rotating_small_points_run_independently(self):
        report, launched = self.batch(part='RQ1-small', failure='independent')
        jobs = report['parts']['RQ1']['planned_jobs']
        self.assertEqual([j['names'] for j in jobs[-2:]], [['independent-a'], ['independent-b']])
        self.assertEqual(launched[-2:], ['independent-a', 'independent-b'])
        self.assertTrue(report['parts']['RQ1']['jobs'][-2]['error'])
        self.assertEqual(report['parts']['RQ1']['jobs'][-1]['exitcode'], 0)

    def test_exhausted_window_never_submits_a_guest(self):
        report, launched = self.batch(elapsed=True)
        self.assertEqual(launched, [])
        self.assertTrue(all(j['status'] == 'part_budget_exhausted' and j['missing_outputs']
                            for j in report['parts']['RQ2']['jobs']))

    def test_timeout_during_preflight_saves_failure_and_stops_submission(self):
        report, launched = self.batch(failure='interrupt')
        self.assertEqual(launched, [])
        jobs = report['parts']['RQ2']['jobs']
        self.assertTrue(jobs[0]['censored'])
        self.assertIn('batch deadline', jobs[0]['error'])
        self.assertTrue(jobs[0]['missing_outputs'])
        self.assertTrue(all(j['status'] == 'part_budget_exhausted' for j in jobs[1:]))

    def test_run_job_records_exit_and_timeout_and_releases_processes(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root/'results').mkdir()
                (root/'jobs').mkdir()

                def submit(args, **kwargs):
                    args.output.mkdir()
                    if timeout:
                        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)',
                                                  str(args.output)], start_new_session=True)
                        (args.output/'sleeper.pid').write_text(str(child.pid))
                        time.sleep(60)
                    return 7

                with patch.object(suite, 'ROOT', root), patch.object(suite, 'ONCE', root/'once'), \
                     patch.dict(suite.paths, jobs=root/'jobs'), \
                     patch.object(suite.subprocess, 'check_output', return_value='fixture-commit'), \
                     patch.object(suite.bench, 'manifest', return_value={'fixture': {}}), \
                     patch.object(suite.bench, 'cmd_run', submit):
                    item = dict(names=['fixture'], limit_s=11 if timeout else 30, vendor=not timeout)
                    result = suite.run_job(item,
                                           {}, root, time.monotonic()+30, root/'build')
                    if not timeout:
                        again = suite.run_job(item, {}, root, time.monotonic()+30, root/'build')
                        self.assertEqual(again['status'], 'baseline_already_attempted')
                self.assertTrue(result['missing_outputs'])
                self.assertTrue(result['error'])
                self.assertEqual(result['censored'], timeout)
                if timeout:
                    self.assertLess(result['elapsed_s'], 5)
                    pidfiles = list((root/'jobs').glob('*/sleeper.pid'))
                    self.assertEqual(len(pidfiles), 1)
                    for pidfile in pidfiles:
                        stat = Path('/proc')/pidfile.read_text()/'stat'
                        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == 'Z')
                else:
                    self.assertEqual(result['exitcode'], 7)

    def test_rotation_offsets_lab_and_preserves_large_model_mapping(self):
        workflow = (suite.ROOT/'.github/workflows/device-bench.yml').read_text()
        start = workflow.index('          if [ -z "$PART" ]')
        end = workflow.index('          echo "SUITE_PART=', start)
        script = workflow[start:end]
        parts = ['RQ1-small', 'RQ1-large', 'RQ4', 'RQ2', 'RQ3', 'RQ5-M1']
        pairs = []
        for hour in range(6):
            pair = []
            for device, offset in (('modelos-g485', 0), ('modelos-lab', 3)):
                run = subprocess.run(['bash', '-c', script+'\nprintf "%s" "$PART"'],
                    env=dict(os.environ, PART='hourly', DEVICE=device,
                             created=f'2026-12-04T{hour:02}:00:00Z', GITHUB_ENV='/dev/null'),
                    text=True, capture_output=True, check=True)
                expected = parts[(hour+offset) % 6]
                if device == 'modelos-lab' and expected == 'RQ1-large':
                    expected = 'RQ1-small'
                self.assertEqual(run.stdout, expected)
                pair.append(run.stdout)
            self.assertNotEqual(*pair)
            pairs.append(pair)
        self.assertEqual(len({p for pair in pairs[:3] for p in pair}), 6)

    def test_wrapper_retains_failed_receipt_and_enforces_total_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root/'bin'
            binary.mkdir()
            timeout = binary/'timeout'
            timeout.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$TIMEOUT_ARGS"\nshift 3\nexec "$@"\n')
            python = binary/'python3'
            python.write_text('#!/bin/bash\nwhile [ "$1" != --out ]; do shift; done\n'
                              'mkdir -p "$2"\nprintf \'{"complete": false}\\n\' > "$2/suite.json"\nexit 1\n')
            for path in (timeout, python):
                path.chmod(0o755)
            output = root/'github-output'
            env = dict(os.environ, PATH=str(binary)+':'+os.environ['PATH'],
                       TIMEOUT_ARGS=str(root/'timeout-args'), GITHUB_OUTPUT=str(output),
                       MODELOS_EVIDENCE=str(root/'evidence'), OUT=str(root/'results'),
                       GITHUB_RUN_ID='fixture', GITHUB_RUN_ATTEMPT='1', RUNNER_NAME='fixture')
            run = subprocess.run(['bash', str(suite.ROOT/'eval/ci/device-bench.sh'), 'RQ2'], env=env)
            self.assertEqual(run.returncode, 1)
            self.assertEqual((root/'timeout-args').read_text().splitlines()[:3],
                             ['--signal=TERM', '--kill-after=10s', '1790s'])
            entries = dict(line.split('=', 1) for line in output.read_text().splitlines())
            self.assertEqual(json.loads(Path(entries['result']).read_text()), dict(complete=False))
            self.assertTrue((Path(entries['receipt'])/'suite/suite.json').is_file())


if __name__ == '__main__':
    unittest.main()
