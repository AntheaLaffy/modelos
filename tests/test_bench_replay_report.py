"""A failed replay still reports the actual saved per-model measurements."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from eval.bench.bench import report_witness
from eval.bench import suite

class ReplayReportTest(unittest.TestCase):
    def test_outer_failure_keeps_partial_and_zero_completion_rows(self):
        measured = dict(requests=3, complete=1, mismatch_rate_complete=None, models=[
            dict(model_id="native", requests=1, complete=1, slo_requests=1, fraction_slo=1),
            dict(model_id="flash", requests=2, complete=0, slo_requests=0, fraction_slo=0)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "perf-done.json").write_text(json.dumps(dict(pass_=False, measurements=measured)))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False, error="adapter failed"), path)
        text = output.getvalue()
        self.assertIn("FAIL  1/3 requests completed", text)
        self.assertIn("native: completed 1/1; SLO 1/1 (100.00%)", text)
        self.assertIn("flash: completed 0/2; SLO 0/2 (0.00%)", text)
        self.assertIn("mismatch rate: unavailable", text)
        self.assertNotIn("no segment", text)

    def test_all_failed_replay_reports_zero_and_retains_failure(self):
        with tempfile.TemporaryDirectory() as d:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False, measurements=dict(requests=2, complete=0)), Path(d))
        self.assertIn("FAIL  0/2 requests completed", output.getvalue())
        self.assertNotIn("no segment", output.getvalue())

    def test_witness_without_a_finished_segment_keeps_its_existing_report(self):
        with tempfile.TemporaryDirectory() as d:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False), Path(d))
        self.assertIn("no segment finished", output.getvalue())


class SuiteReplayReportTest(unittest.TestCase):
    def test_saved_strata_success_is_reused_without_another_launch(self):
        name = 'strata-sharegpt-1client'
        row = dict(id='original-floor', commit='original', values={
            'pass': True, 'strata_baseline': dict(pass_=True, rows=[dict(output_tok_s=142.9)])})
        with patch.dict('os.environ', RUNNER_NAME='modelos-g485'):
            jobs, reused = suite.plan({name: [row]})
        self.assertNotIn([name], [j['names'] for j in jobs['RQ4']])
        self.assertEqual(next(r['receipt'] for r in reused if r.get('scene') == name), 'original-floor')
        self.assertFalse(suite.passed(name, dict(row, censored=True)))

    def test_baseline_window_lists_keep_each_rate_and_its_metrics(self):
        name = 'w2-27b-vllm-mtp'
        windows = suite.scene(name)['lifecycle']['windows']
        with tempfile.TemporaryDirectory() as root:
            job = Path(root)
            saved = []
            for n, window in enumerate(windows):
                measured = dict(requests=1, complete=1, ttft_p50_ms=n+1, ttft_p99_ms=n+1,
                    tpot_p50_ms=2, tpot_p99_ms=2, scaled_slo=dict(requests=1, attainment=1))
                saved.append(dict(label=window['label'], measurements=measured))
                (job/f'window-{n}.json').write_text(json.dumps(measured))
                (job/f'window-{n}-observed.jsonl').write_text(json.dumps(dict(
                    case_id=str(n), ttft_ms=n+1, tpot_ms=2, cached_input_tokens=n))+'\n')
            (job/'perf-done.json').write_text(json.dumps(dict(windows=saved)))
            report = dict(commit='current', reused=[], parts={'RQ4': dict(
                jobs=[dict(points=[name], job=str(job), exitcode=0, censored=False, missing_outputs=[])],
                planned_jobs=[dict(names=[name], vendor=True)])})
            suite.figure_numbers(report)
        rows = report['figure_numbers']
        self.assertEqual([r['point'] for r in rows], [w['label'] for w in windows])
        self.assertEqual([r['metrics']['ttft_ms']['p50'] for r in rows], list(range(1, 19)))
        self.assertEqual([r['metrics']['cached_input_tokens']['p50'] for r in rows], list(range(18)))
        self.assertTrue(all(r['metrics']['slo_attainment']['value'] == 1 for r in rows))
        self.assertEqual([r['corpus'] for r in report['baselines'] if r['scene'] == name],
                         [f"bench/corpora/sharegpt-{w['label'].split('-')[2]}-27b.jsonl" for w in windows])
    def test_rq4_cites_the_original_rq2_strata_session_control(self):
        baseline = dict(part='RQ2', scene='agentx-flash-strata-sessions20',
            point='agentx-flash-strata-sessions20', model='flash', commit='original',
            job='/original/strata', corpus='bench/corpora/agentx-eval-flash-sessions20.jsonl',
            metrics={'jobs_per_hour_per_gpu': dict(value=2, n=8)})
        with tempfile.TemporaryDirectory() as root:
            job = Path(root)
            (job/'perf-done.json').write_text(json.dumps(dict(windows=[dict(
                label='agentx-flash-modelos-sessions20', measurements=dict(
                    requests=76, complete=76, jobs=dict(jobs_per_hour_per_gpu=3, offered=8)))])))
            report = dict(commit='current', reused=[], parts={'RQ4': dict(
                jobs=[dict(points=['agentx-flash-modelos-sample20'], job=str(job))], planned_jobs=[])})
            suite.figure_numbers(report, [dict(baselines=[baseline])])
        cited = report['figure_numbers'][0]['strongest_baseline']['jobs_per_hour_per_gpu']
        self.assertEqual((cited['job'], cited['commit']), ('/original/strata', 'original'))
        self.assertEqual(next(r['original_part'] for r in report['baselines']
            if r.get('job') == '/original/strata'), 'RQ2')
    def test_rq1_figure_export_keeps_all_six_fields_and_missing_first_token_rank(self):
        with tempfile.TemporaryDirectory() as d:
            job=Path(d)
            measured=dict(requests=2,complete=1,ttft_p50_ms=10,ttft_p99_ms=None,
                tpot_p50_ms=5,tpot_p99_ms=5,scaled_slo=dict(requests=2,attainment=.5,models=2,models_at_90pct=1))
            corpus=job/'corpus.jsonl'
            corpus.write_text(''.join(json.dumps(dict(case_id=str(i),text='one\u2028request'),ensure_ascii=False)+'\n' for i in range(2)))
            (job/'requests-observed.jsonl').write_text(''.join(json.dumps(dict(case_id=str(i),
                input_tokens=1,output_tokens=2,complete=i==0,done_offset_ns=10,
                ttft_ms=10,tpot_ms=5))+'\n' for i in range(2)))
            (job/'requests.json').write_text(json.dumps(measured))
            (job/'perf-done.json').write_text(json.dumps(dict(measurements=measured)))
            self.assertEqual(suite.outputs(dict(corpus=str(corpus),slo=dict(scale=1)),job),['requests.ttft_p99_ms'])
            report=dict(commit='fixture',reused=[],parts={'RQ1':dict(planned_jobs=[],
                jobs=[dict(points=['rq1-count-2-modelos'],job=str(job),exitcode=1,error='Point exited with status 1')])})
            with patch.object(suite,'receipts',return_value={}):suite.figure_numbers(report)
            self.assertEqual(report['figure_numbers'][0]['measurements'],dict(
                ttft_p50_ms=10,ttft_p99_ms=None,tpot_p50_ms=5,tpot_p99_ms=5,
                slo_attainment=.5,slo_models_at_90pct=1))
    def test_rq1_plan_keeps_all_points_and_reuses_the_complete_baseline(self):
        measured=dict(requests=1,complete=1,ttft_p50_ms=1,ttft_p99_ms=1,
            tpot_p50_ms=1,tpot_p99_ms=1,scaled_slo=dict(attainment=1))
        passed=dict(id='fixture',commit='fixture',values={'pass':True,'measurements':measured})
        with patch.dict('os.environ',RUNNER_NAME='modelos-g485'),patch.object(suite,'timing',return_value={}):
            jobs,reused=suite.plan({'rq1-count-2-kvcached':[passed]})
        self.assertEqual([r['scene'] for r in reused],['rq1-count-2-kvcached'])
        native=[j for j in jobs['RQ1'] if not j['vendor']]
        self.assertEqual([len(j['names']) for j in native],[13,13,4])
        self.assertEqual({j['names'][0] for j in jobs['RQ1'] if j['vendor']},
            {'rq1-count-2-'+b for b in ('sleep1','sleep2','sllm-native','mps','resident-timeslice','aegaeon')}
                | {'rq1-count-8-'+b for b in ('kvcached','sleep1','sleep2','sllm-native')})
        self.assertTrue(all(j['limit_s']==1200 for j in jobs['RQ1'] if j['vendor']))
        with tempfile.TemporaryDirectory() as d:
            for n in range(13):
                item=dict(native[0],names=[j['names'][n] for j in native[:2]],window_s=8)
                cfg=suite.prepare(item,Path(d),real_traffic=True)
                for window,name in zip(cfg['scene']['windows'],item['names']):
                    original=suite.scene(name)
                    self.assertEqual(window['slo'],original['scene']['slo'])
                    rows=[json.loads(l) for l in Path(window['corpus']).read_text().split('\n') if l.strip()]
                    source=[json.loads(l) for l in Path(suite.absolute(original['corpus'])).read_text().split('\n') if l.strip()]
                    duration=8/(2*float(name.split('-')[2].replace('_','.'))) if name.startswith('rq1-rate-') else 8
                    self.assertEqual(rows,[r for r in source if r['arrival_ns']<duration*1e9])
