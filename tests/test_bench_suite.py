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
    def batch(self, *, dry=False, failure=None, elapsed=False, part='RQ2', caps=None, runner='modelos-g485', extra_baselines=(), consume=False, expected=1):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            evidence = root/'eval/bench/evidence'
            evidence.mkdir(parents=True)
            for filename in ('libsmctrl-function-r2', 'ktransformers-v0.7.2-architecture', 'xsched-function-r3'):
                (evidence/(filename+'.json')).write_text(json.dumps(dict(
                    native_function_pass=True, supported=True, exit=0)))
            jobs = [dict(names=[name], limit_s=60, window_s=None,
                         vendor=name.startswith('baseline'), timing=dict(setup_s=None))
                    for name in ('independent-a', 'independent-b', 'baseline-a', 'baseline-b', *extra_baselines)]
            if caps:
                for item, cap in zip(jobs, caps):
                    item['limit_s'] = cap
            launched, now = [], [0]

            def run(item, cfg, out, deadline, build):
                name = item['names'][0]
                launched.append(name)
                if consume: now[0] += consume.get(name, item['limit_s']) if isinstance(consume, dict) else item['limit_s']
                if name == 'baseline-a' or (failure == 'independent' and name == 'independent-a'):
                    if failure == 'exception':
                        raise RuntimeError('submission failed')
                    return dict(exitcode=1, censored=failure == 'timeout',
                                error='timeout' if failure == 'timeout' else 'exit 1',
                                missing_outputs=['ttft_p50_ms'])
                return dict(exitcode=0, censored=False, missing_outputs=[], job=str(root/name))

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
                (suite, 'scene', lambda name: {} if name.startswith('baseline') else dict(engine='modelos')),
                (suite.bench, 'manifest', lambda: {j['names'][0]: {} for j in jobs}),
                (suite, 'prepare', lambda *args, **kwargs: {}),
                (suite, 'run_job', run),
                (suite, 'figure_inputs', lambda r, *args: r['missing_outputs'].append('unfilled figure outside the selected jobs')),
                (suite, 'figure_numbers', lambda *args: None),
                (suite.bench, 'cmd_run', dry_run)):
                stack.enter_context(patch.object(owner, name, replacement))
            stack.enter_context(patch('eval.bench.inputs.provision', provision))
            stack.enter_context(patch.object(suite.subprocess, 'check_output', return_value='fixture-commit'))
            stack.enter_context(patch.dict(os.environ, RUNNER_NAME=runner))
            stack.enter_context(patch('builtins.print'))
            stack.enter_context(patch('eval.m2_model_idle.audit_w3', return_value=dict(figure_numbers=[])))
            if consume: stack.enter_context(patch.object(suite.time, 'monotonic', side_effect=lambda: now[0]))
            if elapsed:
                stack.enter_context(patch.object(suite.time, 'monotonic', side_effect=[0]+[1800]*50))
            out = root/'out'
            stack.enter_context(patch.object(sys, 'argv', ['suite', '--out', str(out), '--part', part]
                                              + (['--dry-run'] if dry else [])))
            self.assertEqual(suite.main(), 0 if dry and failure is None else expected)
            report = json.loads((out/'suite.json').read_text())
            self.assertEqual(report['batch_complete'], not dry and expected == 0)
            self.assertFalse(report['complete'])
            return report, launched
    def test_failure_keeps_every_pending_baseline_and_independent_point(self):
        for failure in ('exit', 'timeout', 'exception', 'inputs', 'dry'):
            with self.subTest(failure=failure):
                report, launched = self.batch(failure=failure)
                jobs = report['parts']['RQ2']['jobs']
                self.assertEqual([j['points'][0] for j in jobs],
                                 ['independent-a', 'independent-b', 'baseline-a', 'baseline-b'])
                self.assertTrue(jobs[2]['error'] and jobs[2]['missing_outputs'])
                self.assertEqual([n for n in launched if n != 'baseline-a'], ['independent-a', 'independent-b', 'baseline-b'])
                self.assertTrue(all(j['exitcode'] == 0 for j in jobs[:2]+jobs[3:]))
                self.assertEqual(report['total_hard_bound_s'], 1800)
    def test_dry_run_continues_after_one_preflight_failure_without_booting(self):
        for failure in ('dry', None):
            report, launched = self.batch(dry=True, failure=failure)
            self.assertEqual(launched, [])
            self.assertFalse(report['gpu_started'] or report['complete'])
            self.assertIn('Dry run resolves configurations; no new measurements produced', report['missing_outputs'])
            self.assertEqual([j.get('status') for j in report['parts']['RQ2']['jobs'] if failure is None or j['points'] != ['baseline-a']], ['resolved']*(3 if failure else 4))
    def test_rotating_small_points_run_independently(self):
        report, launched = self.batch(part='RQ1-small', failure='independent')
        jobs = report['parts']['RQ1']['planned_jobs']
        self.assertEqual([j['names'][0] for j in jobs], ['independent-a', 'independent-b', 'baseline-a', 'baseline-b'])
        self.assertEqual(launched, ['independent-a', 'independent-b', 'baseline-a', 'baseline-b'])
        self.assertTrue(report['parts']['RQ1']['jobs'][0]['error'])
        self.assertEqual(report['parts']['RQ1']['jobs'][1]['exitcode'], 0)
        self.assertEqual(report['parts']['RQ1']['deferred_jobs'], [])
    def test_rq1_reserves_full_caps_and_records_deferred_baselines(self):
        report, launched = self.batch(part='RQ1-small', caps=[510, 690, 1200, 1200], consume=True, expected=0)
        self.assertEqual(launched, ['independent-a', 'independent-b'])
        self.assertEqual(len(report['parts']['RQ1']['deferred_jobs']), 2)
        names = ['rq1-count-2-modelos', 'rq1-count-8-modelos', 'rq1-rate-0_125-modelos']
        history = {n: [dict(id='job-'+str(i), commit='old', values={'pass': i < 3},
                           censored=False, missing_outputs=[])] for n, i in zip(names, (1, 2, 9))}
        item = dict(names=names, limit_s=510, window_s=10, vendor=False)
        with patch.object(suite.subprocess, 'check_output', return_value='new'), \
             patch.object(suite.subprocess, 'run', return_value=type('Run', (), {'returncode': 1})()), \
             patch.object(suite, 'timing', return_value={}):
            selected, _ = suite.hourly_jobs('RQ1-small', {'RQ1': [item]}, history)
            self.assertEqual(selected[0]['names'], names[:1])
            history[names[0]].append(dict(id='job-10', values={'pass': False}))
            selected, _ = suite.hourly_jobs('RQ1-small', {'RQ1': [item]}, history)
            self.assertEqual(selected[0]['names'], names[1:2])
    def test_rq4_reserves_full_caps_and_reports_unlaunched_controls(self):
        report, launched = self.batch(part='RQ4', caps=[540, 900, 1200, 1200], consume=True, expected=0)
        part = report['parts']['RQ4']
        self.assertEqual(launched, ['independent-a', 'independent-b'])
        self.assertEqual([j['limit_s'] for j in part['planned_jobs']], [540, 900])
        self.assertEqual([j['names'][0] for j in part['deferred_jobs']], ['baseline-a', 'baseline-b'])
        self.assertEqual(part['hard_bound_s'], 1800)
    def test_rq5_lab_runs_native_before_controls(self):
        report, launched = self.batch(part='RQ5-M1', runner='modelos-lab')
        self.assertEqual(launched, ['independent-a', 'independent-b', 'baseline-a', 'baseline-b'])
        self.assertTrue(report['gpu_started'])
        self.assertEqual([Path(p).name for p in report['parts']['RQ5-M1']['native_counter_sources']],
                         ['independent-a', 'independent-b'])
    def test_rq5_routes_27b_controls_to_lab_and_preserves_flash_on_g485(self):
        for runner, model in (('modelos-lab', '27b'), ('modelos-g485', 'flash')):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, RUNNER_NAME=runner), \
                 patch.object(suite, 'timing', return_value=dict(setup_s=None)), \
                 patch.object(suite, 'once_marker', return_value=Path('/not-an-attempt')):
                jobs, _ = suite.plan({})
                control = 'rq5-'+model+'-linux-image-sample20'
                selected, _ = suite.hourly_jobs('RQ5-M1', jobs, {})
                self.assertEqual([(j['names'], j['limit_s']) for j in selected], [([control], 1740)])
                cfg = suite.prepare(selected[0], Path(directory), real_traffic=True)
                self.assertEqual(cfg, suite.scene(control))
                selected, _ = suite.hourly_jobs('RQ5-M1', jobs, {control: [dict(values={'pass': True}, censored=False, missing_outputs=[])]})
                self.assertEqual(selected[0]['names'], ['rq5-'+model+'-modelos-sample20'])
                self.assertEqual([w['label'] for w in suite.prepare(selected[0], Path(directory), real_traffic=True)['scene']['windows']], selected[0]['names'])
    def test_exhausted_window_never_submits_a_guest(self):
        report, launched = self.batch(elapsed=True)
        self.assertEqual(launched, [])
        self.assertTrue(all(j['status'] in ('part_budget_exhausted', 'deferred_full_baseline_cap') and j['missing_outputs']
                            for j in report['parts']['RQ2']['jobs']))
    def test_timeout_during_preflight_saves_failure_and_stops_submission(self):
        report, launched = self.batch(failure='interrupt')
        self.assertEqual(launched, ['independent-a', 'independent-b'])
        jobs = report['parts']['RQ2']['jobs']
        self.assertTrue(jobs[2]['censored'] and jobs[2]['missing_outputs'])
        self.assertIn('batch deadline', jobs[2]['error'])
        self.assertEqual(jobs[3]['status'], 'deferred_full_baseline_cap')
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
                     patch.object(suite.bench, 'scene_path', return_value=root/'fixture.json'), \
                     patch.object(suite, 'scene', return_value={}), \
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
        parts = ['RQ4', 'RQ5-M1', 'RQ2', 'RQ1-small', 'RQ1-large']
        pairs = []
        for hour in range(5):
            pair = []
            for device, offset in (('modelos-g485', 0), ('modelos-lab', 2)):
                run = subprocess.run(['bash', '-c', script+'\nprintf "%s" "$PART"'],
                    env=dict(os.environ, PART='hourly', DEVICE=device,
                             created=f'2026-12-04T{hour:02}:00:00Z', GITHUB_ENV='/dev/null'),
                    text=True, capture_output=True, check=True)
                epoch_hour = int(suite.datetime(2026, 12, 4, tzinfo=suite.timezone.utc).timestamp()) // 3600
                expected = parts[(epoch_hour+hour+offset) % 5]
                if device == 'modelos-lab' and expected == 'RQ1-large':
                    expected = 'RQ1-small'
                self.assertEqual(run.stdout, expected)
                pair.append(run.stdout)
            self.assertNotEqual(*pair)
            pairs.append(pair)
        self.assertEqual(len({p for pair in pairs for p in pair}), 5)
        self.assertNotIn('RQ3', [p for pair in pairs for p in pair])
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

    def test_rq2_reclaims_early_failure_time_for_deferred_baselines(self):
        report, launched = self.batch(caps=[210, 300, 1200, 1200], consume={'baseline-a': 50})
        self.assertEqual(launched, ['independent-a', 'independent-b', 'baseline-a', 'baseline-b'])
        self.assertEqual(report['parts']['RQ2']['deferred_jobs'], [])
        self.assertEqual(len(report['parts']['RQ2']['planned_jobs']), 4)
    def test_missing_controls_lead_repeated_native_attempts(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, RUNNER_NAME='modelos-lab'), \
             patch.object(suite, 'timing', return_value={}), \
             patch.object(suite, 'once_marker', return_value=Path('/not-an-attempt')):
            jobs, _ = suite.plan({})
            baseline = {'w2-27b-1x-rate-0.125': [dict(scene='w2-27b-vllm-mtp', values={'pass': True}, censored=False, missing_outputs=[])]}
            first, _ = suite.hourly_jobs('RQ4', jobs, baseline)
            self.assertEqual(first[0]['selection'], 'agentx-27b-vllm-sample20')
            self.assertEqual(len(first), 2)
            control = dict(next(j for j in jobs['RQ4'] if j['names'] == ['agentx-27b-vllm-sample20']), selection='w2-27b-1x-rate-1')
            cfg = suite.prepare(control, Path(directory), real_traffic=True)
            self.assertEqual([w['label'] for w in cfg['lifecycle']['windows']], [control['selection']])
            self.assertEqual(cfg['lifecycle']['models'], suite.scene(control['names'][0])['lifecycle']['models'])
            self.assertEqual(sum(j['limit_s'] for j in first), 1740)
            history = suite.receipts([dict(parts={'RQ4': dict(jobs=[dict(points=j['names'], selection=j['selection'], job='job-1', exitcode=1, missing_outputs=['failed']) for j in first])})])
            later, _ = suite.hourly_jobs('RQ4', jobs, history)
            self.assertFalse({j.get('selection', j['names'][0]) for j in first} & {j.get('selection', j['names'][0]) for j in later})
            self.assertEqual(later[0]['names'], ['agentx-27b-vllm-sessions20'])
            cfg = suite.prepare(later[0], Path(directory), real_traffic=True)
            self.assertEqual(cfg['corpus'], suite.scene(later[0]['names'][0])['corpus'])
    def test_budget_pair_has_one_execution_path_in_rq3(self):
        with patch.object(suite, 'timing', return_value={}), \
                patch.dict(os.environ, RUNNER_NAME='modelos-g485'):
            jobs, _ = suite.plan({})
        budget = [j for j in jobs['RQ3'] if j['names'][0].startswith('rq3-budget-')]
        self.assertEqual([j['names'][0] for j in budget],
                         ['rq3-budget-large-off-sample20', 'rq3-budget-large-on-sample20'])
        self.assertEqual(sum(j['limit_s'] for j in budget), 840)
        self.assertTrue(all(j['window_s'] is None for j in budget))
        self.assertFalse(any('rq3-budget-' in name for j in jobs['RQ1'] for name in j['names']))
        self.assertEqual([(j['names'][0], j['limit_s']) for j in suite.hourly_jobs('RQ2', jobs, {})[0][:2]], [('activation-27b-vllm-sleep1-sample20', 1200), ('cold-start-27b-modelos-sample20', 210)])
        self.assertTrue(suite.once_marker('cold-start-27b-sglang-sample20').stem.startswith('cold-start-27b-sglang-sample20-declared-disk'))


class StageFigures(unittest.TestCase):
    def extract(self, root, part, jobs, configs):
        report = dict(commit='stage-commit', parts={part: dict(jobs=jobs, planned_jobs=[])}, reused=[])
        with patch.object(suite, 'receipts', return_value={}), patch.object(suite, 'scene', side_effect=configs.__getitem__):
            suite.figure_numbers(report)
        output = root/'results/bench/stages.json'
        output.parent.mkdir(parents=True)
        output.write_text(json.dumps(report))
        from eval.bench.paper_summary import render
        return report['figure_numbers'], render(root)[0]
    def test_rq1_breakdown_keeps_model_request_and_window_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = 'rq1-large-count-2-modelos-sample20'
            folder = root/'job'
            folder.mkdir()
            raw = folder/'window-0-observed.jsonl'
            observed = [dict(case_id='repeated', request_index=i, model_id=model, complete=i != 2)
                for i, model in enumerate(('dense', 'moe', 'dense'))]
            raw.write_text(''.join(json.dumps(r)+'\n' for r in observed))
            phases = [dict(case_id='repeated', request_index=i, source=str(raw),
                queue_ns=i*10**9, activation_ns=0, prefill_ns=(i+1)*10**9,
                decode_ns=None if i == 2 else 10**9) for i in range(3)]
            phases.append(dict(phases[0], source=str(folder/'window-1-observed.jsonl'), queue_ns=999*10**9))
            (folder/'perf-done.json').write_text(json.dumps(dict(
                windows=[dict(label=name, measurements=dict(requests=3, complete=2))],
                request_breakdown=phases, request_phase_boundary='recorded owner intervals')))
            cfg = dict(engine='modelos', corpus='mixed.jsonl', scene=dict(model_names={
                'dense': 'Qwen3.8-27B-NVFP4', 'moe': 'Qwen3.8-Flash-Next'}))
            rows, document = self.extract(root, 'RQ1', [dict(points=[name], job=str(folder))], {name: cfg})
            dense = next(r for r in rows if r['point'] == 'rq1-large-count-2-27b')
            flash = next(r for r in rows if r['point'] == 'rq1-large-count-2-flash')
            self.assertEqual(dense['metrics']['queue_s']['p99'], 2)
            self.assertEqual(dense['metrics']['queue_s']['n'], 2)
            self.assertEqual(dense['metrics']['decode_s']['n'], 1)
            self.assertEqual(dense['requests'], dict(offered=2, complete=1))
            self.assertEqual(flash['metrics']['queue_s']['p99'], 1)
            self.assertEqual(flash['metrics']['activation_s']['p99'], 0)
            self.assertEqual(flash['metrics']['activation_s']['boundary'], 'recorded owner intervals')
            self.assertEqual(flash['commit'], 'stage-commit')
            self.assertEqual(flash['metrics']['queue_s']['source'], str(folder/'perf-done.json'))
            self.assertIn('| RQ1 breakdown | 8 | 0 | 8 |', document)
    def test_rq2_profiles_fill_both_models_and_keep_zeroes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs, configs = [], {}
            for model in ('27b', 'flash'):
                name = 'activation-modelos-'+model
                folder = root/name
                folder.mkdir()
                profile = {action+'_'+stage+'_ns': i*10**9 for action in ('park', 'wake')
                    for i, stage in enumerate(('submit', 'copy', 'map', 'fence', 'ready'))}
                (folder/'perf-done.json').write_text(json.dumps(dict(activation=dict(
                    samples=[dict(wake_profile=profile), dict(initial=True, wake_profile={'wake_submit_ns': 999*10**9})],
                    parks=[dict(park_profile=profile)], phase_boundary='overlapping owner intervals'))))
                configs[name] = dict(engine='modelos', corpus=model+'.jsonl')
                jobs.append(dict(points=[name], job=str(folder)))
            rows, document = self.extract(root, 'RQ2', jobs, configs)
            self.assertIn('| RQ2 stage CDF | 20 | 0 | 24 |', document)
            for row in rows:
                for action in ('park', 'wake'):
                    self.assertEqual(row['metrics'][action+'_submit_s']['p99'], 0)
                    self.assertEqual(row['metrics'][action+'_submit_s']['n'], 1)
                    self.assertEqual(row['metrics'][action+'_ready_s']['p99'], 4)


class Rq3Figures(unittest.TestCase):
    def report(self, root, observations):
        jobs, planned = [], []
        for name, data, vendor in observations:
            folder = root/name
            folder.mkdir()
            raw = data.pop('raw', [])
            (folder/'perf-done.json').write_text(json.dumps(data))
            if raw:
                (folder/'observed.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw))
            jobs.append(dict(points=[name], job=str(folder), exitcode=0, censored=False, missing_outputs=[]))
            planned.append(dict(names=[name], vendor=vendor))
        return dict(commit='receipt-commit', parts={'RQ3': dict(jobs=jobs, planned_jobs=planned)}, reused=[])
    def extract(self, report):
        with patch.object(suite, 'receipts', return_value={}):
            suite.figure_numbers(report)
        return {r['point']: r for r in report['figure_numbers']}
    def test_chat_tail_and_agent_throughput_keep_their_own_boundaries(self):
        def replay(chat, total, completed, span):
            return dict(measurements=dict(requests=10, complete=10, ttft_p50_ms=total,
                ttft_p99_ms=total, models=[dict(model_id='rq3-chat', requests=5,
                    due_to_first_p50_ms=chat/2, due_to_first_p99_ms=chat),
                    dict(model_id='rq3-agent', requests=5, complete=completed)]),
                raw=[dict(case_id='agent', model_id='rq3-agent', done_offset_ns=span*10**9)])
        with tempfile.TemporaryDirectory() as temporary:
            name = 'rq3-chat-flash-on-sample20'
            report = self.report(Path(temporary), [(name, replay(5, 500, 5, 60), False),
                ('rq3-mps-priority-flash-sample20', replay(3, 900, 4, 40), True)])
            row = self.extract(report)[name]
            self.assertEqual(row['metrics']['chat_ttft_ms']['p99'], 5)
            self.assertEqual(row['metrics']['agent_requests_per_hour']['value'], 300)
            selected = row['strongest_baseline']
            self.assertEqual(selected['chat_ttft_ms']['measurement']['p99'], 3)
            self.assertEqual(selected['chat_ttft_ms']['selection_statistic'], 'p99')
            self.assertEqual(selected['agent_requests_per_hour']['measurement']['value'], 360)
            self.assertEqual(selected['agent_requests_per_hour']['commit'], 'receipt-commit')
    def test_native_priority_and_preemption_arms_are_matching_controls(self):
        def replay(chat):
            return dict(measurements=dict(requests=10, complete=10,
                models=[dict(model_id='rq3-chat', requests=5, due_to_first_p99_ms=chat)]))
        with tempfile.TemporaryDirectory() as temporary:
            name = 'rq3-chat-flash-on-sample20'
            report = self.report(Path(temporary), [(name, replay(5), False),
                ('rq3-chat-flash-no-priority-sample20', replay(10), False),
                ('rq3-chat-flash-no-preemption-sample20', replay(20), False)])
            row = self.extract(report)[name]
            self.assertEqual(row['strongest_baseline']['chat_ttft_ms']['point'],
                             'rq3-chat-flash-no-priority-sample20')
    def test_original_mps_roles_export_chat_and_independent_agent_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            name = 'rq3-mps-priority-chat-agent'
            report = self.report(Path(temporary), [(name, dict(measurements=dict(
                requests=10, complete=10, models=[dict(model_id='rq3-chat-06b', requests=5,
                due_to_first_p99_ms=20), dict(model_id='rq3-agent-27b', requests=5, complete=4)]),
                raw=[dict(done_offset_ns=60*10**9)]), True)])
            row = self.extract(report)[name]
            self.assertEqual(row['metrics']['chat_ttft_ms']['p99'], 20)
            self.assertEqual(row['metrics']['agent_requests_per_hour']['value'], 240)
    def test_a_partial_window_survives_a_worker_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            name = 'rq3-pages-27b-on-sample20'
            report = self.report(Path(temporary), [(name, dict(error='worker interrupted'), False)])
            job = report['parts']['RQ3']['jobs'][0]
            folder = Path(job['job'])
            (folder/'inputs.json').write_text(json.dumps(dict(perf=dict(scene=dict(windows=[dict(label=name)])))))
            (folder/'window-0.json').write_text(json.dumps(dict(requests=5, complete=1,
                partial=True, tpot_p50_ms=12, tpot_p99_ms=12)))
            job.update(exitcode=1, censored=True, error='worker interrupted', missing_outputs=['unfinished requests'])
            row = self.extract(report)[name]
            self.assertEqual(row['metrics']['tpot_ms']['p50'], 12)
            self.assertTrue(row['partial'])
            self.assertTrue(row['censored'])
            self.assertEqual(row['missing_outputs'], ['unfinished requests'])
            self.assertEqual(row['metrics']['tpot_ms']['source'], str(folder/'window-0.json'))
    def test_off_controls_do_not_cross_mechanisms(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = self.report(Path(temporary), [(name, dict(measurements=dict(requests=5,
                complete=5, tpot_p50_ms=value, tpot_p99_ms=value)), False) for name, value in (
                    ('rq3-copy-27b-off-sample20', 100), ('rq3-copy-27b-on-sample20', 50),
                    ('rq3-faults-27b-off-sample20', 1))])
            row = self.extract(report)['rq3-copy-27b-on-sample20']
            selected = row['strongest_baseline']['tpot_ms']
            self.assertEqual(selected['point'], 'rq3-copy-27b-off-sample20')
            self.assertEqual(selected['measurement']['p50'], 100)
    def test_budget_and_physical_memory_keep_their_original_commits(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = self.report(Path(temporary), [])
            report['runner'] = 'modelos-lab'
            rows = [dict(part=part, scene=name, point=name, model='27b', commit='measured-commit',
                job='original-job', source='original-perf.json', corpus='original-corpus.jsonl',
                boundary='original boundary', metrics={'tpot_ms': dict(p50=12, p99=14, n=5)})
                for part, name in (('RQ1', 'rq3-budget-large-on-sample20'),
                                   ('RQ2', 'activation-modelos-27b'))]
            history = [dict(runner='other-runner', figure_numbers=[dict(rows[0], commit='other')]),
                       dict(runner='modelos-lab', figure_numbers=rows)]
            baseline = dict(rows[1], scene='activation-27b-vllm-sleep1-sample20',
                point='activation-27b-vllm-sleep1-sample20', corpus='other-original-corpus.jsonl',
                commit='baseline-commit')
            history[-1]['baselines'] = [baseline]
            with patch.object(suite, 'receipts', return_value={}):
                suite.figure_numbers(report, history)
            related = report['parts']['RQ3']['related_sources']
            self.assertEqual(len(related), 2)
            self.assertEqual({r['related_mechanism'] for r in related}, {'vram_budget', 'os_physical_memory'})
            self.assertTrue(all(r['commit'] == 'measured-commit' for r in related))
            self.assertTrue(all(r['source'] == 'original-perf.json' for r in related))
            physical = next(r for r in related if r['related_mechanism'] == 'os_physical_memory')
            selected = physical['strongest_baseline']['tpot_ms']
            self.assertEqual(selected['commit'], 'baseline-commit')
            self.assertFalse(selected['same_corpus'])
    def test_a_repaired_failed_baseline_gets_one_new_attempt_marker(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertNotEqual(suite.once_marker('agentx-27b-vllm-sample20', 'w2-27b-1x-rate-1'), suite.once_marker('agentx-27b-vllm-sample20', 'w2-27b-1x-rate-2'))
            name = 'rq5-27b-linux-image-sample20'
            original = root/(name+'.json')
            original.write_text(json.dumps(dict(commit='original-attempt')))
            with patch.object(suite, 'ONCE', root), \
                    patch.object(suite.subprocess, 'check_output', return_value='scene-fix\n') as revision, \
                    patch.object(suite.subprocess, 'run', return_value=SimpleNamespace(returncode=1)):
                repaired = suite.once_marker(name)
                self.assertIn('eval/guest.py', revision.call_args.args[0])
                self.assertNotIn('eval/bench/suite.py', revision.call_args.args[0])
                self.assertEqual((repaired.name, revision.call_args.args[0][-2:]), (name+'-scene-fix.json', ['eval/source_control.py', 'eval/linux_image.py']))
                repaired.write_text('{}')
                self.assertEqual(suite.once_marker(name), repaired)
                self.assertEqual(json.loads(original.read_text())['commit'], 'original-attempt')
            with patch.object(suite, 'ONCE', root), \
                    patch.object(suite.subprocess, 'check_output', return_value='scene-fix\n'), \
                    patch.object(suite.subprocess, 'run', return_value=SimpleNamespace(returncode=0)):
                self.assertEqual(suite.once_marker(name), original)


if __name__ == '__main__':
    unittest.main()
