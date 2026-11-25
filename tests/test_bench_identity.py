"""Model identity metadata only; no GPU program fixtures or guest."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.bench_identity import validate_expected_model, validate_closed_references


class BenchmarkIdentity(unittest.TestCase):
    def test_current_receipt_uses_attached_disk_and_retained_text_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);directory=root/'model';directory.mkdir()
            catalog=dict(name='native',key=4,source='original')
            model=dict(format='modelos-native-image-v1',catalog=catalog,configuration=dict(hidden_size=5120),payload=dict(file='image.bin',bytes=512),layout=dict(programs=[]))
            (directory/'image.json').write_text(json.dumps(model))
            receipt=dict(pass_=True,native_text_catalog=[dict(catalog=catalog)],model_disks=[dict(path=str(directory/'image.bin'),device='vda',bytes=512)],image_inputs='/changed/or/missing/configuration')
            (root/'build-done.json').write_text(json.dumps(receipt))
            scene=dict(engine='modelos',expected_model=dict(catalog=catalog,configuration=dict(hidden_size=5120)))
            validate_expected_model(scene,root)
            model['catalog']=dict(catalog,key=5);(directory/'image.json').write_text(json.dumps(model))
            with self.assertRaisesRegex(ValueError,'retained text catalogue'):validate_expected_model(scene,root)
            model['catalog']=catalog;model['payload']['bytes']=1024;(directory/'image.json').write_text(json.dumps(model))
            with self.assertRaisesRegex(ValueError,'extent changed'):validate_expected_model(scene,root)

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

    def test_a_source_selected_image_is_validated_against_its_own_disk(self):
        # A scene that selects a second native source is not served by the carrier's default checkpoint,
        # so validating only `catalog`/`native_model` checks the wrong Image. The identity that matters is
        # the one the selected disk carries.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            eight=root/'eight';eight.mkdir()
            (eight/'image.json').write_text(json.dumps(dict(configuration=dict(hidden_size=4096),layout=dict(programs=[]))))
            receipt=dict(pass_=True,
                         catalog=dict(name='Qwen3-0.6B',key=1),
                         native_model=dict(directory=str(eight)),
                         native_catalog=[dict(device='vda',catalog=dict(name='Qwen3-0.6B',key=1),directory=str(eight)),
                                         dict(device='vdb',catalog=dict(name='Qwen3-8B',key=3),directory=str(eight))])
            (root/'build-done.json').write_text(json.dumps(receipt))
            base=dict(engine='modelos',
                      expected_model=dict(catalog=dict(name='Qwen3-0.6B',key=1),configuration=dict(hidden_size=4096)),
                      expected_models=[dict(device='vdb',catalog=dict(name='Qwen3-8B',key=3),
                                            configuration=dict(hidden_size=4096))])
            validate_expected_model(base,root)
            wrong=dict(base,expected_models=[dict(device='vdb',catalog=dict(name='Qwen3-0.6B',key=1))])
            with self.assertRaisesRegex(ValueError,'the disk carries'):validate_expected_model(wrong,root)
            absent=dict(base,expected_models=[dict(device='vdc',catalog=dict(name='Qwen3-8B',key=3))])
            with self.assertRaisesRegex(ValueError,'does not carry'):validate_expected_model(absent,root)
            dims=dict(base,expected_models=[dict(device='vdb',catalog=dict(name='Qwen3-8B',key=3),
                                                configuration=dict(hidden_size=1024))])
            with self.assertRaisesRegex(ValueError,'Selected checkpoint on vdb differs'):validate_expected_model(dims,root)

    def test_a_dry_run_checks_the_carrier_the_scene_inputs_build(self):
        # `bench run` builds the scene's own `inputs` before it validates; a dry run against a
        # build directory that carries another input set reads that set's catalogue instead.
        import tools.bench_identity as identity
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            small=root/'small';small.mkdir()
            (small/'image.json').write_text(json.dumps(dict(configuration=dict(hidden_size=1024),layout=dict(programs=[]))))
            eight=root/'eight';eight.mkdir()
            (eight/'image.json').write_text(json.dumps(dict(configuration=dict(hidden_size=4096),layout=dict(programs=[]))))
            built=dict(pass_=True,image_inputs=str(root/'other.json'),catalog=dict(name='Qwen3-0.6B',key=1),
                       native_model=dict(directory=str(small)),
                       native_catalog=[dict(device='vda',catalog=dict(name='Qwen3-0.6B',key=1),directory=str(small))])
            (root/'build-done.json').write_text(json.dumps(built))
            wanted=root/'two.json';wanted.write_text('{}')
            planned=dict(pass_=True,image_inputs=str(wanted.resolve()),catalog=dict(name='Qwen3-0.6B',key=1),
                         native_model=dict(directory=str(small)),
                         native_catalog=[dict(device='vda',catalog=dict(name='Qwen3-0.6B',key=1),directory=str(small)),
                                         dict(device='vdb',catalog=dict(name='Qwen3-8B',key=3),directory=str(eight))])
            scene=dict(engine='modelos',inputs=str(wanted),
                       expected_model=dict(catalog=dict(name='Qwen3-0.6B',key=1),configuration=dict(hidden_size=1024)),
                       expected_models=[dict(device='vdb',catalog=dict(name='Qwen3-8B',key=3),configuration=dict(hidden_size=4096))])
            with self.assertRaisesRegex(ValueError,'does not carry'):validate_expected_model(scene,root)
            read=[]
            original=identity.planned_receipt
            identity.planned_receipt=lambda inputs:(read.append(Path(inputs)),planned)[1]
            try:
                validate_expected_model(scene,root,planned=True)
                self.assertEqual(read,[wanted])
                built['image_inputs']=str(wanted.resolve());(root/'build-done.json').write_text(json.dumps(built))
                with self.assertRaisesRegex(ValueError,'does not carry'):validate_expected_model(scene,root,planned=True)
                self.assertEqual(len(read),1,'a build of the same input set is checked as built')
            finally:
                identity.planned_receipt=original


if __name__=='__main__':unittest.main()
