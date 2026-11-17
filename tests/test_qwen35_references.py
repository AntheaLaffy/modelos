"""Original case/output pairing and report-only self spread; no GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from models.qwen3_5.references import extract, difference, json_lines


class Qwen35References(unittest.TestCase):
    def test_original_batch_pairs_unicode_records_and_disagreement_remain_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);short=root/'short.jsonl';long=root/'long.jsonl'
            short.write_text(json.dumps(dict(shape='128/128',case_id='short',input_ids=[11,12],text='a\u2028b'),ensure_ascii=False)+'\n')
            long.write_text(json.dumps(dict(shape='2048/128',case_id='long',input_ids=[13,14,15],text='long'))+'\n')
            config=dict(corpus=str(short),long_corpus=str(long),closed_shapes=[['128/128',1],['2048/128',1],['128/128',16]],closed_repeats=5)
            (root/'inputs.json').write_text(json.dumps(dict(perf=config)))
            observations=[dict(shape='128/128',batch=1,case_id='short',expected_ids=[2,4],actual_ids=[2,3],expected_text='ref'),dict(shape='128/128',batch=16,case_id='short',expected_ids=[2,5],actual_ids=[2,5],expected_text='batch'),dict(shape='2048/128',batch=1,case_id='long',expected_ids=[8],actual_ids=[8],expected_text='long')]
            (root/'closed-gates.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in observations))
            rows,reference,spread=extract(root,'example')
            self.assertEqual(len(json_lines(short)),1)
            self.assertEqual([r['batch']for r in rows],[1,16,1])
            self.assertEqual([r['output_ids']for r in reference['cases']],[[2,4],[8]])
            self.assertEqual((spread['compared_tokens'],spread['token_mismatches'],spread['token_mismatch_rate']),(5,1,0.2))
            self.assertEqual(spread['observations'][0]['first_divergence'],1)
            self.assertEqual(rows[1]['references']['sglang-stock']['output_ids'],[2,5])

    def test_prefix_length_difference_has_a_first_divergence(self):
        self.assertEqual(difference([1,2],[1])['first_divergence'],1)
        self.assertIsNone(difference([1,2],[1,2])['first_divergence'])


if __name__=='__main__':unittest.main()
