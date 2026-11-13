"""Submission tests without a GPU, build, or writable production job directory."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench import bench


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


if __name__=='__main__':unittest.main()
