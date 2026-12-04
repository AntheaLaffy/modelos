"""RQ2 queue ownership, request preservation and original receipt export."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.bench import suite
from eval.lifecycle import recorded_together


class RQ2Baselines(unittest.TestCase):
    def test_success_is_reused_across_campaigns_and_runners_have_one_owner(self):
        name = 'cold-start-27b-llamacpp-sample20'
        receipt = dict(id='original-llama', commit='original', values={'pass': True},
                       censored=False, missing_outputs=[])
        for runner in ('modelos-g485', 'modelos-lab'):
            with self.subTest(runner=runner), patch.dict(os.environ, RUNNER_NAME=runner), patch.object(suite, 'timing', return_value={}):
                jobs, reused = suite.plan({name: [receipt]})
                vendors = [j['names'][0] for j in jobs['RQ2'] if j['vendor']]
                self.assertNotIn(name, vendors)
                self.assertEqual([r['receipt'] for r in reused if r['scene'] == name], ['original-llama'])
                self.assertEqual('cold-start-27b-sglang-sample20' in vendors, runner == 'modelos-lab')
                if runner == 'modelos-lab':
                    self.assertEqual(set(vendors), {'cold-start-27b-sglang-sample20', 'activation-27b-vllm-sleep1-long-sample20', 'activation-27b-vllm-sleep2-long-sample20'})
        with tempfile.TemporaryDirectory() as root, patch.object(suite, 'ONCE', Path(root)):
            marker = suite.once_marker('activation-27b-vllm-sleep1-sample20')
            self.assertEqual(marker.parent.name, 'rq2-wiring-20261204')
            marker.parent.mkdir(); marker.write_text('{}')
            self.assertTrue(marker.exists())
            self.assertFalse(suite.passed('activation-27b-vllm-sleep1-sample20', {}))

    def test_strata_n1_keeps_every_turn_and_uses_the_native_session_order(self):
        name = 'agentx-flash-strata-sessions20'
        original = suite.scene(name)
        rows = [json.loads(line) for line in Path(suite.absolute(original['corpus'])).read_text().splitlines()]
        with tempfile.TemporaryDirectory() as root:
            cfg = suite.prepare(dict(names=[name], vendor=True), Path(root), real_traffic=True)
            actual = [json.loads(line) for line in Path(cfg['corpus']).read_text().splitlines()]
        self.assertEqual(actual, suite.session_rows(suite.absolute(original['corpus']), 1))
        for before, after in zip(rows, actual):
            self.assertEqual({k: v for k, v in before.items() if k not in ('client', 'after')},
                             {k: v for k, v in after.items() if k not in ('client', 'after')})
        self.assertEqual(len(actual), len(rows))
        self.assertEqual(cfg['whole_run_timeout_s'], original['whole_run_timeout_s'])
        self.assertEqual(cfg['lifecycle']['models'], original['lifecycle']['models'])

    def test_failed_long_replay_retains_the_measured_first_wake_without_mixing_clocks(self):
        with tempfile.TemporaryDirectory() as root:
            job = Path(root); (job/'lifecycle').mkdir()
            cfg = dict(bench=dict(experiment='activation-27b-vllm-sleep1-long-sample20'),
                       lifecycle=dict(recorded_replay=True, corpus='original.jsonl',
                           models=[dict(model_id='27b', port=8000, served_model='perf', engine='vllm')]))
            (job/'lifecycle/transitions.jsonl').write_text(json.dumps(dict(operation='activate', model_id='27b', start_ns=100, end_ns=3000100))+'\n')
            def client(*args, **kwargs):
                (job/'requests.json').write_text(json.dumps(dict(complete=1, requests=5)))
                (job/'requests-observed.jsonl').write_text(json.dumps(dict(model_id='27b', case_id='original-first', complete=True, ttft_ms=12.5, first_token_monotonic_ns=900000000000))+'\n')
                return type('Run', (), dict(returncode=1))()
            with patch('eval.lifecycle.subprocess.run', side_effect=client), patch('eval.lifecycle.control', return_value={}):
                with self.assertRaisesRegex(RuntimeError, 'Recorded mixed replay client failed'):
                    recorded_together(job, cfg, dict(base='http://guest:8000'))
            row = json.loads((job/'lifecycle/activation.json').read_text())['samples'][0]
            self.assertEqual(row['activation_to_first_ns'], 12500000)
            self.assertEqual(row['control_to_ready_ns'], 3000000)
            self.assertEqual(row['case_id'], 'original-first')

    def test_flash_receipt_model_and_decision_comparisons_keep_the_original_workloads(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            native = root/'native'; native.mkdir()
            parked = root/'old-flash/lifecycle'; parked.mkdir(parents=True)
            (parked/'idle-cost.jsonl').write_text(''.join(json.dumps(dict(park_target_ns=n))+'\n' for n in (2000000, 6000000)))
            (native/'perf-done.json').write_text(json.dumps(dict(activation=dict(samples=[dict(completed=True, activate_to_first_token_ns=700000000)]))))
            old = dict(id='old-flash', commit='original-flash', values=dict(**{'pass': False}, measurements=dict(lifecycle=[dict(completed=True, activation_to_first_ns=31000000000)])))
            report = dict(commit='current', reused=[],
                          parts=dict(RQ2=dict(jobs=[dict(points=['activation-modelos-flash'], job=str(native))], planned_jobs=[])))
            with patch.object(suite, 'receipts', return_value={'activation-strata-fresh': [old]}), patch.dict(suite.paths, jobs=root):
                suite.figure_numbers(report)
            baseline = report['baselines'][0]
            self.assertEqual((baseline['model'], baseline['metrics']['deactivate_to_inactive_s']['p50'], baseline['metrics']['deactivate_to_inactive_s']['n']), ('flash', .002, 2))
            best = report['figure_numbers'][0]['strongest_baseline']['activate_to_first_token_s']
            self.assertEqual(best['measurement']['p50'], 31)
            self.assertEqual(best['commit'], 'original-flash')
            self.assertIs(best['same_corpus'], False)
            self.assertIn('lifecycle-flash-five-prompts', best['corpus'])
