import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.materialize_closed_reference import materialize


class ClosedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.job = self.root / 'job'
        self.job.mkdir()
        (self.job / 'guest').mkdir()
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        self.write(self.checkpoint / 'config.json', {'hidden_size': 4096})
        (self.job / 'guest/eval-boot.log').write_text(
            "server_args={'model_path': " + repr(str(self.checkpoint)) + '}\n')
        self.case = {'case_id': 'a', 'shape': '2/2', 'text': 'hello',
                     'input_ids': [1, 2], 'references': {}}
        self.corpus = self.root / 'cases.jsonl'
        self.corpus.write_text(json.dumps(self.case) + '\n')
        self.scene = {'corpus': str(self.corpus), 'closed_shapes': [['2/2', 1]],
                      'reference_engine': 'sglang-stock',
                      'expected_model': {'configuration': {'hidden_size': 4096}}}
        self.write(self.job / 'job.json', {'engine': 'sglang-stock', 'corpus': str(self.corpus)})
        self.write(self.job / 'done.json', {'pass_': True})
        self.gate = {'case_id': 'a', 'shape': '2/2', 'actual_ids': [3, 4],
                     'actual_text': 'worker', 'expected_ids': [8, 9], 'expected_text': 'wrong'}
        self.gates([self.gate, dict(self.gate, actual_ids=[5, 6], actual_text='later')])

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def gates(self, values):
        (self.job / 'closed-gates.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))

    def run_materializer(self):
        return materialize(self.scene, self.job, self.checkpoint)

    def test_first_actual_output_and_input_are_preserved(self):
        cases, receipt = self.run_materializer()
        ref = cases[0]['references']['sglang-stock']
        self.assertEqual((ref['output_ids'], ref['output_text']), ([3, 4], 'worker'))
        self.assertEqual(cases[0]['input_ids'], self.case['input_ids'])
        self.assertTrue(receipt['producer_inputs'][0]['frozen_submission'])
        self.assertEqual(json.loads(self.corpus.read_text()), self.case)

    def test_short_outputs_are_skipped_and_missing_actual_fails(self):
        self.gates([dict(self.gate, actual_ids=[3]), self.gate])
        self.assertEqual(self.run_materializer()[0][0]['references']['sglang-stock']['provenance']['closed_gate_record'], 1)
        self.gates([dict(self.gate, actual_ids=None)])
        with self.assertRaisesRegex(ValueError, 'No complete actual'):
            self.run_materializer()

    def test_failed_worker_wrong_checkpoint_and_wrong_input_reject(self):
        self.write(self.job / 'done.json', {'pass_': False})
        with self.assertRaisesRegex(ValueError, 'passing'):
            self.run_materializer()
        self.write(self.job / 'done.json', {'pass_': True})
        self.write(self.checkpoint / 'config.json', {'hidden_size': 1024})
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            self.run_materializer()
        self.write(self.checkpoint / 'config.json', {'hidden_size': 4096})
        different = copy.deepcopy(self.case)
        different['text'] = 'other'
        source = self.root / 'producer.jsonl'
        source.write_text(json.dumps(different)+'\n')
        self.write(self.job / 'job.json', {'engine': 'sglang-stock', 'corpus': str(source)})
        with self.assertRaisesRegex(ValueError, 'input differs'):
            self.run_materializer()

    def test_retained_source_fallback_is_explicit(self):
        self.write(self.job / 'job.json', {'engine': 'sglang-stock', 'corpus': '/missing/snapshot',
                   'artifacts': [{'path': '/missing/snapshot', 'source': str(self.corpus)}]})
        _, receipt = self.run_materializer()
        self.assertFalse(receipt['producer_inputs'][0]['frozen_submission'])

    def test_unicode_text_separators_do_not_split_json_records(self):
        case = dict(self.case, text='hello\u0085world\u2028again\u2029end')
        self.corpus.write_text(json.dumps(case, ensure_ascii=False)+'\n')
        cases, _ = self.run_materializer()
        self.assertEqual(cases[0]['text'], case['text'])


if __name__ == '__main__':
    unittest.main()
