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


if __name__ == '__main__':
    unittest.main()
