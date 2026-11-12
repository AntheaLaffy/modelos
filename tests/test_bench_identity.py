"""Model identity metadata only; no GPU program fixtures or guest."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.bench_identity import validate_expected_model


class BenchmarkIdentity(unittest.TestCase):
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
