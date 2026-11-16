"""Original reference selection and actual completed-Instance evidence only."""
import json
import unittest
from pathlib import Path
from eval.native_request import inputs,ready

ROOT=Path(__file__).resolve().parents[1]
class NativeRequest(unittest.TestCase):
    def test_same_case_ids_keep_the_selected_original_model_reference(self):
        build=json.loads(Path('/workspaces/core/mtp-build/build-done.json').read_text())
        rows=[]
        for model in ('0.6b','8b'):
            path=ROOT/'bench/corpora'/('qwen3-'+model+'-smoke-reference.json')
            row=inputs('sharegpt-5-128-89e199092990',path,build['native_text_catalog'])
            self.assertEqual(row['provenance']['model'],row['model'])
            self.assertNotIn('endpoint',row)
            self.assertEqual(len(row['case']['input_ids']),128)
            rows.append(row)
        self.assertNotEqual(rows[0]['image_key'],rows[1]['image_key'])
        self.assertNotEqual(rows[0]['reference_sha256'],rows[1]['reference_sha256'])
        with self.assertRaises(ValueError):inputs(reference=path,catalog=())
    def test_ready_uses_the_requested_image_and_actual_instance(self):
        config={'image_key':3}
        a='ROLE_NATIVE_ROUNDS work_data_ready instance=0000000000000001 image=0000000000000001 workspace_bytes=01 compute_units=aa; model_execution_pending'
        b='ROLE_NATIVE_ROUNDS work_data_ready instance=0000000000000017 image=0000000000000003 workspace_bytes=02 compute_units=aa; model_execution_pending'
        self.assertIsNone(ready(config,a))
        self.assertIsNone(ready(config,b[:-1]))
        self.assertEqual(ready(config,a+'\n'+b)['instance'],23)
        self.assertEqual(ready(config,b+'\n'+a)['image_key'],3)
if __name__=='__main__':unittest.main()
