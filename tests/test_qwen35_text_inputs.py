"""Same original text, original tokenizer IDs, unchanged reference outputs."""
import copy
import unittest

from models.qwen3_5.text_inputs import bind


class TextInputs(unittest.TestCase):
    def test_corpus_ids_from_another_tokenizer_do_not_replace_actual_text_encoding(self):
        reference=dict(provenance=dict(model='original'),cases=[dict(case_id='case',input_ids=[10,11,12],
            output_ids=[17,18],output_text='23',original_shape='128/128',original_batch=1)])
        original=copy.deepcopy(reference)
        corpus=[dict(case_id='case',text='original\u2028text',input_ids=[10,11,12])]
        seen=[]
        def encode(text): seen.append(text); return [20,21]
        result,observations=bind(reference,corpus,encode,tokenizer='/original/checkpoint')
        self.assertEqual(seen,['original\u2028text'])
        self.assertEqual(reference,original)
        expected=dict(original['cases'][0],input_ids=[20,21])
        self.assertEqual(result['cases'],[expected])
        self.assertEqual(observations[0]['corpus_input_ids'],[10,11,12])
        self.assertEqual(observations[0]['token_mismatches'],3)
        self.assertEqual(observations[0]['first_divergence'],0)
        self.assertEqual(result['provenance']['model'],'original')
        self.assertTrue(result['provenance']['diagnostic'])

    def test_case_selection_preserves_the_original_reference_case_order(self):
        reference=dict(provenance={},cases=[dict(case_id=name,input_ids=[1],output_ids=[2],output_text='x')
            for name in ('first','second')])
        result,_=bind(reference,[dict(case_id='second',text='same')],lambda text:[1],
            tokenizer='/original',cases=['second'])
        self.assertEqual(result['cases'],reference['cases'][1:])


if __name__=='__main__': unittest.main()
