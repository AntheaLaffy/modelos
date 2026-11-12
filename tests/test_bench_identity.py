"""Model identity metadata only; no GPU program fixtures or guest."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.bench_identity import validate_expected_model, validate_closed_references


class BenchmarkIdentity(unittest.TestCase):
    def test_closed_references_must_be_in_selected_cases_not_only_open_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            corpus=root/'cases.jsonl';reference=root/'reference.jsonl'
            case=dict(case_id='one',shape='128/128',text='same prompt')
            corpus.write_text(json.dumps(case)+'\n')
            reference.write_text(json.dumps(dict(case,references={'sglang-stock':dict(output_ids=[1,2],output_text='original')}))+'\n')
            scene=dict(engine='modelos',corpus=str(corpus),long_corpus=None,reference_corpus=str(reference),reference_engine='sglang-stock',closed_shapes=[['128/128',1]])
            with self.assertRaisesRegex(ValueError,'only the open-loop pool'):
                validate_closed_references(scene)
            scene['corpus']=str(reference)
            validate_closed_references(scene)
            scene['closed_shapes']=[['2048/128',1]]
            with self.assertRaisesRegex(ValueError,'Missing closed-loop cases'):
                validate_closed_references(scene)
            scene['engine']='vllm';scene['corpus']='/not-accessed'
            validate_closed_references(scene)
            scene['engine']='modelos';scene['scene']={'cases': 'separate-client'}
            validate_closed_references(scene)

    def test_batch_specific_missing_reference_is_not_hidden_by_other_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'cases.jsonl'
            good=dict(shape='128/128',references={'sglang-stock':dict(output_ids=[1],output_text='one')})
            path.write_text(json.dumps(dict(good,batch=1))+'\n'+json.dumps(dict(good,batch=2))+'\n'+json.dumps(dict(shape='128/128',batch=2,references={}))+'\n')
            with self.assertRaisesRegex(ValueError,'B2'):
                validate_closed_references(dict(engine='modelos',corpus=str(path),reference_engine='sglang-stock',closed_shapes=[['128/128',2]]))

    def test_wrong_checkpoint_dimensions_and_retired_entries_fail_before_a_job(self):
        scene=dict(engine='modelos',expected_model=dict(catalog=dict(key=3,source='Qwen/Qwen3-8B'),configuration=dict(hidden_size=4096,num_hidden_layers=36)))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);model=root/'model';model.mkdir()
            receipt=dict(pass_=True,catalog=dict(key=1,source='Qwen/Qwen3-0.6B'),native_model=dict(directory=str(model)))
            (root/'build-done.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'carrier has'):validate_expected_model(scene,root)
            receipt['catalog']=scene['expected_model']['catalog'];(root/'build-done.json').write_text(json.dumps(receipt))
            data=dict(configuration=dict(hidden_size=1024,num_hidden_layers=28),layout=dict(programs=[]))
            (model/'image.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'dimension'):validate_expected_model(scene,root)
            data['configuration']=scene['expected_model']['configuration'];data['layout']['programs']=[dict(entry='image_rms_norm')]
            (model/'image.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'retired'):validate_expected_model(scene,root)
            data['layout']['programs']=[];(model/'image.json').write_text(json.dumps(data))
            validate_expected_model(scene,root)
        validate_expected_model(dict(engine='vllm'),'/not-accessed')
