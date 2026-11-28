"""Submission tests without a GPU, build, or writable production job directory."""
import argparse
import json
from pathlib import Path
from tools.paths import receipt_path
import tempfile
import unittest
from unittest.mock import patch

from eval.bench import bench


class BenchSubmission(unittest.TestCase):
    def test_dispatch_freezes_provenance_and_indexes_completed_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene = root / 'bench/experiments/floor/flash.json'
            scene.parent.mkdir(parents=True)
            scene.write_text(json.dumps({'corpus': '{data:corpus}'}))
            (root / 'results').mkdir()
            output = root / 'job'
            output.mkdir()
            receipt = dict(boundary='diagnostic traffic; no quality oracle', date='now',
                           commit='submit-commit', command=[], status='current', setup='test',
                           suite='perf', pass_=True, diagnostic=True,
                           configuration={'build': {'source_identity': {'commit': 'image-commit'}}},
                           measurements={'complete': 5},
                           capabilities=dict(distinct_instances=3, checkpoint_types=1,
                                             requests=6, complete=6, pass_=True, diagnostic=True,
                                             boundary='private native copies; no density claim'))
            (output / 'done.json').write_text(json.dumps(receipt))
            args = argparse.Namespace(experiment='flash', build=root / 'build',
                                      output=output, wait=True)
            def launched(argv, cwd):
                self.assertEqual(argv[:3], [str(root / 'modelos'), 'test', 'perf'])
                self.assertEqual(cwd, root)
                frozen = json.loads(Path(argv[argv.index('--config') + 1]).read_text())
                self.assertEqual(frozen['corpus'], '/data/corpus')
                self.assertEqual(frozen['bench']['scene'], 'bench/experiments/floor/flash.json')
                self.assertIn('--wait', argv)
                self.assertEqual(argv[-2], str(output))
                return 0
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                 patch.object(bench, 'manifest', return_value={'flash': dict(kind='perf', claim='floor', case='flash-case')}), \
                 patch.object(bench, 'data', return_value={'corpus': {'path': '/data/corpus'}}), \
                 patch.object(bench.subprocess, 'call', side_effect=launched):
                self.assertEqual(bench.cmd_run(args), 0)
            row = json.loads((root / 'results/index.jsonl').read_text())
            self.assertEqual(row['case'], 'flash')
            self.assertEqual(row['run'], 'flash-case')
            self.assertEqual(row['values']['measurements']['complete'], 5)
            self.assertTrue(row['values']['diagnostic'])
            self.assertEqual(row['image_source_identity']['commit'], 'image-commit')
            self.assertEqual(row['values']['multi_image']['distinct_instances'], 3)
            self.assertEqual(row['values']['multi_image']['complete'], 6)
            self.assertIn('no density claim', row['boundary'])

    def test_build_and_submission_hold_one_transaction_lock(self):
        import fcntl
        for wait, build_status in ((True, 0), (False, 0), (True, 1)):
            with self.subTest(wait=wait, build_status=build_status), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                scene = root / 'bench/experiments/floor/one.json'
                scene.parent.mkdir(parents=True)
                scene.write_text(json.dumps(dict(inputs='one.json', corpus='/data/corpus')))
                args = argparse.Namespace(experiment='one', build=root / 'build',
                                          output=root / 'job', wait=wait)
                order = []
                def launched(argv, cwd):
                    with (root / 'build.submit.lock').open('a') as rival:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    order.append(argv[1])
                    if argv[1] == 'build':
                        self.assertEqual(argv[argv.index('--inputs')+1], str(root / 'one.json'))
                        return build_status
                    self.assertEqual(order, ['build', 'identity', 'test'])
                    self.assertEqual('--wait' in argv, wait)
                    return 0
                def identity(*_):
                    self.assertEqual(order, ['build'])
                    order.append('identity')
                with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                     patch.object(bench, 'manifest', return_value={'one': dict(kind='perf', claim='floor', case='one')}), \
                     patch.object(bench, 'data', return_value={}), \
                     patch('tools.bench_identity.validate_expected_model', side_effect=identity), \
                     patch.object(bench.subprocess, 'call', side_effect=launched):
                    if build_status:
                        with self.assertRaises(SystemExit):
                            bench.cmd_run(args)
                        self.assertEqual(order, ['build'])
                    else:
                        self.assertEqual(bench.cmd_run(args), 0)
                # Release on ordinary submission, non-wait submission and build failure.
                with (root / 'build.submit.lock').open('a') as rival:
                    fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_unknown_data_never_launches(self):
        with self.assertRaises(KeyError):
            bench.substitute({'nested': ['{data:missing}']}, {})

    def test_headline_row_reads_its_numbers_where_a_perf_job_nests_them(self):
        # The ModelOS many-model row nests its numbers two `measurements` deep
        # (values.measurements holds the perf result; that result's own
        # `measurements` is the loadgen summary). With only dotted paths walking
        # there, headline-real rendered every ModelOS column as "-" -- a blank
        # table that looks like a missing measurement, not like a lookup bug.
        # A vLLM row also holds `measurements.requests` as a list of request
        # rows while `summary.requests` is the count, so a plain column has to
        # prefer the scalar.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'line = ["m", "b"]\n'
                'columns = ["Line", "Requests", "Complete", "TTFT", "Complete p99"]\n'
                'fields = ["requests", "complete", "ttft_p99_ms", "complete_p99_ms|complete_latency_p99_ms"]\n')
            rows = [
                {'case': 'm', 'values': {'measurements': {'measurements': {
                    'requests': 178, 'complete': 178, 'ttft_p99_ms': 38.1184,
                    # Only the SECOND alternative name, as the real row has it: a row that
                    # carried the first would prove nothing about the alternative loop.
                    'complete_latency_p99_ms': 797.84}}}},
                {'case': 'b', 'values': {'measurements': {'requests': [{'case_id': 'x'}] * 178},
                                          'summary': {'requests': 178, 'complete': 178,
                                                      'ttft_p99_ms': 38.48, 'complete_p99_ms': 432.16}}},
            ]
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(
                '\n'.join(json.dumps(row) for row in rows) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            text = '\n'.join(out)
            self.assertIn('| m | 178 | 178 | 38.12 | 797.84 |', text)
            self.assertIn('| b | 178 | 178 | 38.48 | 432.16 |', text)
            self.assertNotIn('not measured', text)

    def test_a_list_of_samples_resolves_to_its_median_not_its_best(self):
        # Measured: the Strata receipt keeps one first-token time per prompt, and `min` reported
        # 186.47 ms -- the fastest prompt -- against a ModelOS median. Five prompts, 0.1865 to
        # 0.2514 s, whose median is 0.2131 s.
        row = {'values': {'strata_baseline': {'rows': {'ttft_p50_s':
               [0.2514, 0.2367, 0.2015, 0.1865, 0.2131]}}}}
        self.assertAlmostEqual(bench.value_of(row, 'values.strata_baseline.rows.ttft_p50_s'), 0.2131)
        self.assertAlmostEqual(bench.value_any(row, ['values.strata_baseline.rows.ttft_p50_s']), 0.2131)
        # An even count is the mean of the two middles, not one of them.
        self.assertEqual(bench.middle([4.0, 1.0, 3.0, 2.0]), 2.5)
        self.assertEqual(bench.middle([9.0]), 9.0)

    def test_a_witness_that_faults_mid_run_keeps_the_ratios_it_already_scored(self):
        # Measured: job bench-smoke-head-128-1794663946031131191 answered both
        # Qwen3-0.6B cases exactly (128/128, 128/128) and then the Flash Step
        # failed, so done.json holds no `segments` and the row read "not
        # measured" -- erasing a real exact answer because a later model broke.
        # The witness saves progress.json after each segment; that is the record.
        stream = dict(case_id="sg5-0", agreement="128/128", common_prefix="128/128",
                      agreement_rate=1.0, common_prefix_fraction=1.0, exact=True)
        progress = dict(segments=[dict(model="Qwen3-0.6B", reference="ref.json", cases=1,
                                       shapes=[dict(shape="128", exact_streams=1,
                                                    expected_streams=1, streams=[stream])])])
        with tempfile.TemporaryDirectory() as temporary:
            client = Path(temporary) / "modelos" / "capabilities"
            client.mkdir(parents=True)
            (client / "progress.json").write_text(json.dumps(progress))
            measured = bench.output_agreement({}, Path(temporary), {})
            self.assertTrue(measured["measured"])
            self.assertEqual(measured["agreement_rate"], 1.0)
            self.assertEqual(measured["cases"], 1)
            # A receipt that closed its segments is read first and is unchanged.
            closed = bench.output_agreement({}, Path(temporary), dict(progress, pass_=True))
            self.assertEqual(closed["segments"][0]["model"], "Qwen3-0.6B")
            # Nothing saved and nothing closed: still an explicit reason.
            empty = Path(temporary) / "empty"
            empty.mkdir()
            self.assertFalse(bench.output_agreement({}, empty, {})["measured"])

    def test_pairs_row_honours_left_select_not_only_field_select(self):
        # The 8B row declares left_select {input_tokens: 128}; the pairs path read field_select for
        # the left side and right_select for the right, so the left took the median of three shapes
        # (150.13 ms) instead of its 128/128 B1 row (19.15 ms).
        import inspect
        source = inspect.getsource(bench.cmd_report)
        self.assertIn('row.get("left_select"', source)

    def test_a_job_holds_the_build_lock_shared_while_it_copies_the_build(self):
        # serve/build.py takes DIR/.build.lock exclusively and replaces the directory in place.
        # prepare copies build-done.json's kernel, gate library and loadgen out of that directory,
        # so without the same lock a rebuild landing mid-copy leaves a newer receipt with older
        # binaries. Shared: many jobs read at once, only a rebuild waits.
        import fcntl, inspect, tempfile
        from eval import job as job_module
        from tools.paths import build_locks
        # The job holds the shared leases through `prepare_submission`, and
        # that is the helper which takes both of the build's locks.
        self.assertIn('build_locks', inspect.getsource(job_module.prepare_submission))
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory) / 'build'
            build.mkdir()
            with build_locks(build):
                for path in [build.with_name('build.lock'), build / '.build.lock']:
                    with path.open('a') as rival:
                        with self.assertRaises(BlockingIOError,
                                msg='a build must wait while a job reads every lock it holds'):
                            fcntl.flock(rival, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Released: a build takes them, so the lease defers rather than
            # deadlocks, and it covers both names rather than one.
            with build_locks(build, exclusive=True):
                pass

    def test_parking_report_reads_completed_requests_not_a_state_field(self):
        # A parked model that reports `ready` and serves nothing is the failure this table exists to
        # catch: the wake column is the traffic's completed count, and a sample with no traffic must
        # not read as a success.
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'mode = "parking"\n'
                'line = ["p"]\n'
                'columns = ["Line", "Cycle", "Park", "Wake", "Complete"]\n'
                'fields = ["line", "sample", "park_ms", "wake_ms", "wake_complete"]\n')
            row = {'case': 'p', 'values': {'measurements': {'parking': {'cases': 4, 'samples': [
                {'sample': 0, 'park_to_retained_ns': 63096417, 'wake_to_ready_ns': 45620000,
                 'traffic': {'complete': 4, 'requests': 4}},
                {'sample': 1, 'park_to_retained_ns': 67773828, 'wake_to_ready_ns': 45540000,
                 'traffic': {'complete': 0, 'requests': 4}}]}}}}
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(json.dumps(row) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            text = '\n'.join(out)
            self.assertIn('| p | 0 | 63.1 | 45.62 | 4/4 |', text)
            self.assertIn('| p | 1 | 67.77 | 45.54 | 0/4 |', text)

    def test_activation_table_separates_disk_activation_from_a_park(self):
        # Activation from disk must not read as a park/wake: the table carries the sample's own
        # activate/first-token times and the served request count, and a load that reports ready
        # with nothing bound must not pass.
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'mode = "activation"\n'
                'line = ["a"]\n'
                'columns = ["Line", "Sample", "Ready", "First", "Complete"]\n'
                'fields = ["line", "sample", "activate_ms", "first_token_ms", "wake_complete"]\n')
            row = {'case': 'a', 'values': {'measurements': {'activation': {'storage': 'disk', 'samples': [
                {'sample': 0, 'activate_to_ready_ns': 314100000, 'activate_to_first_token_ns': 523200000,
                 'traffic': {'complete': 1, 'requests': 1}},
                {'sample': 1, 'activate_to_ready_ns': 298000000, 'activate_to_first_token_ns': 512300000,
                 'traffic': {'complete': 0, 'requests': 1}}]}}}}
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(json.dumps(row) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            text = '\n'.join(out)
            self.assertIn('| a | 0 | 314.1 | 523.2 | 1/1 |', text)
            self.assertIn('| a | 1 | 298.0 | 512.3 | 0/1 |', text)

    def test_images_table_reports_the_bound_key_even_when_forward_failed(self):
        # A copy can load an Image and still fail to serve it. The table must show WHICH Image bound
        # (3, not the default 1) and that forward failed, or "resident" reads as "servable".
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'mode = "images"\n'
                'line = ["p"]\n'
                'columns = ["Line", "Model", "Published", "Image", "Requests", "Complete", "Forward"]\n'
                'fields = ["line", "logical", "published", "image", "requests", "complete", "forward"]\n')
            row = {'case': 'p', 'values': {
                'error': "GuestFault('MODEL_STEP_COMPOSE_ERROR stage=forward status=-95')",
                'measurements': {
                    'copies': {'instances': {'qwen3-8b-half': 2},
                               'published': 'native-copy-2', 'bound_image': 3,
                               'last': {'instance': 2, 'state': 'ready', 'source': 6}},
                    # The default Instance is not a copy, so it is absent from `instances`; it must still
                    # get a row, or a two-Image run reads as a one-model run.
                    'measurements': {'models': [
                        {'model_id': 'qwen3-0.6b-half', 'requests': 2, 'complete': 2},
                        {'model_id': 'qwen3-8b-half', 'requests': 2, 'complete': 2}]}}}}
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(json.dumps(row) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            text = '\n'.join(out)
            self.assertIn('status=-95', text)
            self.assertIn('| p | qwen3-0.6b-half | default | 1 |', text)
            self.assertIn('| p | qwen3-0.6b-half | default | 1 | 2 | 2 |', text)
            self.assertIn('| p | qwen3-8b-half | native-copy-2 | 3 | 2 | 2 |', text)

    def test_per_model_table_states_how_many_models_held_the_slo(self):
        # The design's measure is a COUNT of models at one SLO. A table of per-model p99s alone makes
        # the reader do that counting, and a model that missed the SLO looks like any other row.
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'mode = "per-model"\n'
                'count_line = true\n'
                'line = ["p"]\n'
                'columns = ["Line", "Model", "SLO met", "Fraction at SLO"]\n'
                'fields = ["line", "model_id", "slo_requests", "fraction_slo"]\n')
            row = {'case': 'p', 'values': {'measurements': {'measurements': {'models': [
                {'model_id': 'a', 'slo_requests': 100, 'fraction_slo': 1.0, 'meets_interactive_slo': True},
                {'model_id': 'b', 'slo_requests': 97, 'fraction_slo': 0.97, 'meets_interactive_slo': False},
            ]}}}}
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(json.dumps(row) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            text = '\n'.join(out)
            self.assertIn('| p | b | 97 | 0.97 |', text)
            self.assertIn('**1 of 2 models held at the interactive SLO**', text)

    def test_every_registered_experiment_has_its_scene_and_every_scene_is_registered(self):
        # A scene file with no manifest entry cannot be run (`bench run` says
        # "unknown experiment"), and a manifest entry with no scene file fails
        # only at run time. Both are silent until someone tries to measure.
        import tomllib
        root = Path(bench.__file__).resolve().parent.parent.parent
        experiments = tomllib.loads((root / 'eval/bench/manifest.toml').read_text())['experiment']
        scenes = {path.stem: path for path in (root / 'eval/bench/experiments').glob('*/*.json')}
        self.assertEqual(sorted(set(experiments) - set(scenes)), [],
                         'manifest entries with no scene file')
        self.assertEqual(sorted(set(scenes) - set(experiments)), [],
                         'scene files no manifest entry can run')
        for name, scene in scenes.items():
            self.assertIsInstance(json.loads(scene.read_text()), dict, name)

    def test_a_fields_table_prints_its_note(self):
        # A boundary that lives only in the TOML is invisible to whoever reads the table.
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bench/tables').mkdir(parents=True)
            (root / 'bench/tables/t.toml').write_text(
                'title = "t"\n'
                'line = ["p"]\n'
                'columns = ["Line", "A"]\n'
                'fields = ["requests"]\n'
                'note = "CORPUS MISMATCH: the rows are not one measurement."\n')
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text(
                json.dumps({'case': 'p', 'values': {'requests': 1}}) + '\n')
            out = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: out.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='t'))
            self.assertIn('CORPUS MISMATCH', '\n'.join(out))

    def test_a_marked_job_cannot_enter_a_table(self):
        # 47 Flash jobs measured garbled output and their numbers drove decisions for two days. The mark
        # lives in results/dispositions.json and the report excludes those jobs, so a withdrawn number
        # cannot come back by being the newest line for a case.
        from eval.bench.bench import invalid_jobs, ROOT
        import json
        marked = invalid_jobs()
        self.assertTrue(marked, 'the 47 garbled jobs must be marked')
        self.assertEqual(len(marked), 47)
        rows = [json.loads(line) for line in (ROOT / "results/index.jsonl").read_text().splitlines() if line.strip()]
        seen = {str(path).split("/jobs/")[-1].split("/")[0] for row in rows for path in (row.get("raw_data") or [])}
        unindexed = {row["job"] for row in (json.loads((ROOT / "results/dispositions.json").read_text())
                                            ["rules"][-1].get("unindexed") or [])}
        # A marked job is never deleted: one of the 47 predates the bench index and is named as unindexed
        # rather than invented into a row, and every other must still be findable in the index.
        self.assertFalse((marked - unindexed) - seen)
        for name in marked | unindexed:
            self.assertTrue(receipt_path(Path("/workspaces/modelos/jobs") / name).is_dir(), name + " must still exist")

    TABLE = ('title = "t"\ncolumns = ["Scene", "ModelOS", "Baseline", "Ratio"]\n'
             'mode = "pairs"\n[[rows]]\nlabel = "row"\nleft = "L"\nright = "R"\n'
             'field = ["measurements.measurements.x"]\nratio = "left/right"\n')

    def measured(self, case, date, x):
        return {'case': case, 'date': date, 'values': {'measurements': {'measurements': {'x': x}}}}

    def report_rows(self, index, tables=None):
        """Render a table over a temporary results index and return its data rows."""
        import shutil
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        (root / 'bench/tables').mkdir(parents=True)
        (root / 'bench/tables/t.toml').write_text(tables or self.TABLE)
        (root / 'results').mkdir()
        (root / 'results/index.jsonl').write_text('\n'.join(json.dumps(row) for row in index) + '\n')
        output = []
        with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                patch('builtins.print', lambda *a, **k: output.append(' '.join(map(str, a)))):
            bench.cmd_report(argparse.Namespace(table='t'))
        lines = [line for line in output if line.startswith('| ')]
        return [[cell.strip() for cell in line.strip('|').split('|')] for line in lines[1:]]

    def test_a_recovered_line_does_not_outrank_a_later_measurement(self):
        # results/index.jsonl is append-ordered, not time-ordered: `bench index` recovers a lost row
        # by appending it. Here the 11-12 line sits last in the file, so "last wins" would read it
        # over the 11-14 measurement; the row's own date must decide.
        rows = self.report_rows([self.measured('L', '2026-11-14T04:37:00+00:00', 360.22),
                                 self.measured('L', '2026-11-12T23:15:00+00:00', 809.42),
                                 self.measured('R', '2026-11-14T04:37:00+00:00', 233.29)])
        self.assertEqual(rows[0][1], '360.22', 'the later date must win over the appended line')

    def test_a_row_that_carries_the_field_outranks_its_unbackfilled_twin(self):
        # One case indexed twice from one job leaves two rows with the same date; backfilling the
        # field into one of them must not be undone by the other winning the pick.
        rows = self.report_rows([self.measured('L', '2026-11-14T04:37:00+00:00', 360.22),
                                 {'case': 'L', 'date': '2026-11-14T04:37:00+00:00',
                                  'values': {'measurements': {'measurements': {'other': 1}}}},
                                 self.measured('R', '2026-11-14T04:37:00+00:00', 233.29)])
        self.assertEqual(rows[0][1], '360.22', 'the twin that carries the field must win')

    def test_a_newer_receipt_without_the_field_does_not_blank_the_column(self):
        # The 4-client floor row printed "-" for a throughput a receipt measured: the newest line for
        # that case carries per-request numbers but not the whole-span field the row reads. Each side
        # is resolved from the newest line that carries the field the row names.
        rows = self.report_rows([self.measured('L', '2026-11-14T04:39:00+00:00', 100.83),
                                 {'case': 'L', 'date': '2026-11-21T02:14:00+00:00',
                                  'values': {'measurements': {'measurements': {'other': 1}}}},
                                 self.measured('R', '2026-11-14T04:39:00+00:00', 138.83)])
        self.assertEqual(rows[0][1], '100.83')
        self.assertEqual(rows[0][3], '%.2fx' % (100.83 / 138.83))



    def test_rq1_budget_report_keeps_source_paths_zero_results_and_missing_scenes(self):
        # The numeric-only renderer silently discarded raw_data. Exercise
        # the production template through cmd_report, not a stand-in table.
        table = (bench.BENCH / 'tables/rq1-budget.toml').read_text()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tables = root / 'bench/tables'
            tables.mkdir(parents=True)
            (tables / 'rq1-budget.toml').write_text(table)
            source = '/original/jobs/count-two/done.json'
            failed_source = '/original/jobs/all-timeouts/done.json'
            def row(case, complete, offered, models, met, fraction, receipt):
                return dict(case=case, raw_data=[receipt], values=dict(measurements=dict(
                    measurements=dict(complete=complete, requests=offered, scaled_slo=dict(
                        models=models, models_at_90pct=met, attainment=fraction)))))
            rows = [row('rq1-count-2-modelos', 9, 10, 2, 1, .8, source),
                    row('rq1-rate-0_125-modelos', 0, 600, 8, 0, 0.0, failed_source)]
            (root / 'results').mkdir()
            (root / 'results/index.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            printed = []
            with patch.object(bench, 'ROOT', root), patch.object(bench, 'BENCH', root / 'bench'), \
                    patch('builtins.print', lambda *a, **k: printed.append(' '.join(map(str, a)))):
                bench.cmd_report(argparse.Namespace(table='rq1-budget'))
            text = '\n'.join(printed)
            self.assertIn("| rq1-count-2-modelos | 1 | 2 | 9 | 10 | 0.8 | ['" + source + "'] |", text)
            self.assertIn("| rq1-rate-0_125-modelos | 0 | 8 | 0 | 600 | 0.0 | ['" + failed_source + "'] |", text)
            missing = next(line for line in printed if line.startswith('| rq1-count-2-fixed-modelos |'))
            self.assertIn('not measured', missing)
            self.assertNotIn('| 0 |', missing)


if __name__=="__main__":unittest.main()
