"""Receipt selection tests; no device or suite runner is needed."""
import json
from pathlib import Path
import tempfile
import unittest

from eval.bench.paper_summary import collect, comparable, export, inventory, order, render


class PaperSummaryTests(unittest.TestCase):
    def receipt(self, job='1000000000000000000', **changes):
        row = dict(part='RQ1', scene='rq1-count-2-modelos', point='rq1-count-2-modelos',
            model='mixed', corpus='bench/corpora/rq1-count-2.jsonl',
            commit='recorded-commit', job='/jobs/bench-count-'+job,
            requests=dict(offered=25, complete=25), slo=dict(scale=1),
            metrics=dict(slo_attainment=dict(value=0, n=25, unit='fraction', boundary='due-time SLO')))
        row.update(changes)
        return row

    def write(self, root, name, document):
        path = root/'results/bench'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))

    def test_original_job_time_orders_reused_receipts(self):
        old = self.receipt()
        new = self.receipt('2000000000000000000')
        old['date'], new['date'] = '2030', '2026'
        self.assertGreater(order(new), order(old))

    def test_cohort_must_match_denominator_boundary_slo_and_workload(self):
        base = dict(self.receipt(part='RQ3', model='27b', point='rq3-chat-27b-on-sample20'), metric='slo_attainment', statistic='value', unit='fraction', boundary='due-time SLO')
        baseline = dict(base, point='rq3-mps-priority-27b-sample20')
        self.assertTrue(comparable(base, baseline))
        for change in (dict(requests=dict(offered=600)), dict(boundary='dispatch-only'),
                       dict(slo=dict(scale=.5)), dict(corpus='other.jsonl'),
                       dict(model='flash'), dict(part='RQ5'), dict(partial=True)):
            self.assertFalse(comparable(base, dict(baseline, **change)), change)

    def test_zero_failed_receipts_deduplicate_and_keep_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self.receipt(exitcode=1, censored=True)
            for n in range(2):
                self.write(root, f'{n}.json', dict(time=f'2026-12-0{n+1}', figure_numbers=[row]))
            records, _ = collect(root)
            self.assertEqual(len(records), 1)
            self.assertEqual((records[0]['value'], records[0]['commit']), (0, 'recorded-commit'))
            self.assertEqual(len(records[0]['reports']), 2)
            self.assertTrue(records[0]['censored'])
            row['metrics']['slo_attainment']['n'] = 1
            self.write(root, 'different-n.json', dict(figure_numbers=[row]))
            self.assertEqual(len(collect(root)[0]), 2)
            export(root, root)
            self.assertIn('paper/RQ1 count/rq1-count-2-modelos/slo_attainment/value/latest\\endcsname{0}', (root/'paper-data.tex').read_text())

    def test_strongest_baseline_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ours = self.receipt()
            bad = self.receipt(scene='rq1-count-2-sleep1', point='rq1-count-2-sleep1', requests=dict(offered=600))
            good = self.receipt(scene='rq1-count-2-kvcached', point='rq1-count-2-kvcached')
            good['metrics']['slo_attainment']['value'] = .5
            self.write(root, 'one.json', dict(figure_numbers=[ours], baselines=[bad, good]))
            document, (recorded, complete, total) = render(root)
            row = next(line for line in document.splitlines() if line.startswith('| RQ1 count | rq1-count-2-modelos | slo_attainment:'))
            self.assertIn('0.5 fraction', row)
            self.assertNotIn('rq1-count-2-sleep1', row)
            self.assertEqual((recorded, complete), (1, 1))
            self.assertGreater(total, recorded)
            self.assertIn('| RQ1 count | 1 | 1 | 12 | 1 |', document)

    def test_m1_copied_stage_has_original_commit_and_components_stay_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'eval/bench/evidence/m1-flash-strata-stages-sample20.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(scene=path.stem, commit='instrumentation-commit',
                stages=dict(first_token_s=1.5, weight_load_components_s=[dict(seconds=.2), dict(seconds=.9)]),
                existing_stage_receipts=[dict(commit='original-commit', fields=['first_token_s'],
                    stages=dict(first_token_s=1.5))])))
            self.write(root, 'stages.json', dict(parts={'RQ5-M1': dict(baseline_stages=[dict(
                scene=path.stem, observations=[dict(source='/jobs/instrumentation', commit='instrumentation-commit',
                    stages=dict(first_token_s=1.5)), dict(source='/jobs/new', commit='new-commit',
                    stages=dict(requests=[dict(case_id='ax-1', shape='448/24', first_token_s=2.5, complete=False,
                        source=dict(file='/jobs/new/requests-observed.jsonl', line=1))]))])])}))
            records, _ = collect(root)
            token = [r for r in records if r['metric'] == 'first_token_s' and r['point'] == path.stem]
            self.assertEqual([r['commit'] for r in token], ['original-commit'])
            shape = next(r for r in records if r['point'].endswith('/shape/448/24'))
            self.assertEqual((shape['value'], shape['commit']), (2.5, 'new-commit'))
            self.assertEqual(shape['source'], '/jobs/new/requests-observed.jsonl#1')
            components = next(r for r in records if r['metric'] == 'weight_load_components_s')
            self.assertEqual(components['value'], [dict(seconds=.2), dict(seconds=.9)])
            render(root)  # Components are not summed/ranked as scalar startup times.

    def test_exports_keep_new_receipts_and_empty_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [self.receipt(part=rq, point=point) for rq, point in [('RQ1', 'rq1-count-2-modelos'), ('RQ2', 'cold-start-27b-modelos-sample20'), ('RQ3', 'rq3-chat-27b-on-sample20')]]
            controls = [self.receipt(part='RQ4', scene='agentx-flash-strata-sample20', point=f'w2-flash-{variant}-rate-{rate}', model='flash', metrics=dict(slo_attainment=dict(value=1.0, n=25))) for variant in ('1x', 'in2x', 'out2x') for rate in ('0.125', '0.25', '0.5', '1', '2', '4')]
            self.write(root, 'receipts.json', dict(figure_numbers=rows, baselines=controls))
            export(root, root)
            data, tex = json.loads((root/'paper-data.json').read_text()), (root/'paper-data.tex').read_text()
            self.assertEqual(len(data['points']), len(inventory()))
            for selection, value in [('latest', ''), ('baseline/agentx-flash-strata-sample20', '1.0')]:
                self.assertIn('paper/RQ4 W2/w2-flash-1x-rate-0.125/slo_attainment/value/'+selection+'\\endcsname{'+value+'}', tex)
            self.assertEqual({r['part'] for r in data['receipts']}, {'RQ1', 'RQ2', 'RQ3', 'RQ4'})
            self.assertEqual(len({r['point'] for r in data['receipts'] if r['baseline']}), 18)

    def test_recorded_lab_stage_receipt_enters_summary(self):
        source = '20261204T063009Z-ce0bd8447-modelos-lab.json'
        original = json.loads((Path(__file__).resolve().parents[2]/'results/bench'/source).read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, source, original)
            records, _ = collect(root)
            park = next(r for r in records if r['metric'] == 'park_s' and r['statistic'] == 'p99')
            self.assertEqual(park['value'], .057952823)
            self.assertEqual(park['commit'], original['commit'])
            document, _ = render(root)
            self.assertIn('| RQ2 stage CDF | 12 | 0 | 24 |', document)
            for action in ('park', 'wake'):
                total = next(line for line in document.splitlines()
                    if line.startswith(f'| RQ2 stage CDF | activation-modelos-27b | {action}_s:p99 |'))
                metric = original['figure_numbers'][1]['metrics'][action+'_s']
                self.assertIn(f"{metric['p99']} s; n={metric['n']}; commit="+original['commit'], total)
            fence = next(line for line in document.splitlines()
                if line.startswith('| RQ2 stage CDF | activation-modelos-27b | park_fence_s:p99 |'))
            self.assertIn('0.0 s; n=1; commit='+original['commit'], fence)
            self.assertIn('report=results/bench/'+source, fence)

    def test_rq3_ablation_receipt_preserves_controls_and_matching_conditions(self):
        source = '20261204T073009Z-7121d4fac-modelos-lab.json'
        original = json.loads((Path(__file__).resolve().parents[2]/'results/bench'/source).read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, source, original)
            records, _ = collect(root)
            document, _ = render(root)
            for mechanism in ('copy', 'pages', 'faults', 'counters'):
                point = f'rq3-{mechanism}-27b-on-sample20'
                row = next(line for line in document.splitlines()
                    if line.startswith(f'| RQ3 {mechanism} | {point} | tpot_ms:p50 |'))
                receipt = next(r for r in original['figure_numbers'] if r['point'] == point)
                metric = receipt['metrics']['tpot_ms']
                self.assertIn(f"{metric['p50']} ms; n={metric['n']}; commit="+receipt['commit'], row)
                self.assertIn('report=results/bench/'+source, row)
                control = next(r for r in records if r['point'] == point.replace('-on-', '-off-')
                    and r['metric'] == 'tpot_ms' and r['statistic'] == 'p50')
                self.assertTrue(control['baseline'])
                self.assertTrue(control['partial'])
                if mechanism == 'faults':
                    self.assertTrue(row.endswith('| same-cohort strongest_baseline |'))
                else:
                    self.assertIn(control['point'], row)
                    self.assertTrue(row.endswith('| none |'))
            tlb = next(line for line in document.splitlines()
                if line.startswith('| RQ3 pages | rq3-pages-27b-on-sample20 | weight_tlb_misses:value |'))
            self.assertIn('| missing | missing |', tlb)

    def test_rq1_large_budget_lifecycle_keeps_its_original_coordinate(self):
        source = '20261204T070010Z-7bb5482ed-modelos-g485.json'
        original = json.loads((Path(__file__).resolve().parents[2]/'results/bench'/source).read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, source, original)
            records, _ = collect(root)
            park = next(r for r in records if r['metric'] == 'park_s' and r['statistic'] == 'p99')
            receipt = original['figure_numbers'][0]
            self.assertEqual(park['value'], receipt['metrics']['park_s']['p99'])
            self.assertEqual(park['n'], 2)
            self.assertEqual(park['commit'], receipt['commit'])
            self.assertEqual(park['point'], 'rq3-budget-large-on-sample20')
            document, _ = render(root)
            self.assertIn('| RQ1 large | 0 | 0 | 8 |', document)
            self.assertIn('| RQ1 breakdown | 0 | 0 | 8 |', document)
            self.assertIn('park_s:p99 | 0.418418137 s; n=2; commit='+receipt['commit'], document)

    def test_m3_layout_constants_and_session_fraction_have_distinct_sample_bases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'eval/bench/evidence/m3-agentx-state.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(sessions=393, recording=dict(commit='trace-commit'),
                kv_27b=dict(full_context_bytes=10, instance_state_at_full_context_bytes=20,
                            room_bytes=30, sessions_over_room=.5))))
            self.write(root, 'static.json', dict(cpu=[dict(receipt='lines.json', observation=dict(commit='code-commit',
                by_label={'dense Qwen3 (0.6B and 8B)': dict(rust=10, python=2, rust_tests=99)}))]))
            document, (recorded, complete, _) = render(root)
            self.assertEqual((recorded, complete), (5, 5))
            self.assertIn('0.5 ; n=393; commit=trace-commit', document)
            self.assertIn('n=layout calculation', document)

    def test_m4_recorded_values_do_not_supply_unknown_measurement_commit_or_n(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'results/rq5-m1-host-readiness-20261204.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(M4=dict(source_document_commit='recording-only',
                observation='five-repeat 256/1024/4096 MiB; fault migration 73.0/241.8/1023.9 ms',
                copy_overlap=dict(together_ms=20, separate_ms=31.97)))))
            document, (recorded, complete, _) = render(root)
            self.assertEqual((recorded, complete), (5, 0))
            uvm = next(s for s in document.splitlines() if s.startswith('| M4 UVM | m4-uvm-256MiB | fault'))
            copy = next(s for s in document.splitlines() if s.startswith('| M4 copy | m4-copy | together'))
            self.assertTrue(uvm.endswith('| measurement commit |'))
            self.assertTrue(copy.endswith('| measurement commit, n |'))


if __name__ == '__main__':
    unittest.main()
