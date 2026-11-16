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
        with self.assertRaises(ValueError):inputs(reference=path,catalog=())
    def test_ready_uses_the_requested_image_and_actual_instance(self):
        config={'image_key':3}
        a='ROLE_NATIVE_ROUNDS work_data_ready instance=0000000000000001 image=0000000000000001 workspace_bytes=01 compute_units=aa; model_execution_pending'
        b='ROLE_NATIVE_ROUNDS work_data_ready instance=0000000000000017 image=0000000000000003 workspace_bytes=02 compute_units=aa; model_execution_pending'
        self.assertIsNone(ready(config,a))
        self.assertIsNone(ready(config,b[:-1]))
        self.assertEqual(ready(config,a+'\n'+b)['instance'],23)
        self.assertEqual(ready(config,b+'\n'+a)['image_key'],3)
        for stamp in ('0000000123456789','0000000baeef882e'):
            self.assertEqual(ready(config,'t='+stamp+' '+b)['instance'],23)
            self.assertIsNone(ready(config,'t='+stamp+' '+a))



class RequestConnection(unittest.TestCase):
    def run_client(self, connections, clock=None):
        import tempfile
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from eval import native_request
        with tempfile.TemporaryDirectory() as temporary:
            job=Path(temporary);(job/'guest').mkdir();(job/'guest/eval-boot.log').write_text('original guest')
            config=dict(model='original',reference='retained-reference',case=dict(case_id='original',
                input_ids=[1]*128,output_ids=[2]*128,output_text='reference'),boundary='CPU HTTP client only',endpoint='/generate/17')
            with patch.object(native_request.http.client,'HTTPConnection',side_effect=connections), \
                    patch.object(native_request.time,'sleep'), \
                    patch.object(native_request,'Oracle')as oracle:
                oracle.return_value.check.return_value=dict(token_mismatches=128,exact_tokens=False,exact_text=False)
                if clock is None:
                    result=native_request.run(SimpleNamespace(host='guest'),job,config,time.monotonic()+10)
                else:
                    with patch.object(native_request.time,'monotonic',side_effect=clock):
                        result=native_request.run(SimpleNamespace(host='guest'),job,config,1)
            self.assertEqual(json.loads((job/'native-request.json').read_text())['request_submitted'],result['request_submitted'])
            if (job/'native-request.sse').exists():
                self.assertIn(b'data:',(job/'native-request.sse').read_bytes())
            return result

    def connection(self):
        import io
        from unittest.mock import Mock
        connection=Mock()
        stream=io.BytesIO(b'data: '+json.dumps(dict(text='observed',output_ids=[3]*128,
            meta_info=dict(completion_tokens=128))).encode()+b'\n\ndata: [DONE]\n\n')
        response=Mock(status=200);response.readline.side_effect=stream.readline
        response.getheaders.return_value=[];connection.getresponse.return_value=response
        return connection

    def test_connect_refusal_retries_no_post_then_submits_once(self):
        refused=self.connection();refused.connect.side_effect=OSError(113,'No route to host')
        connected=self.connection()
        result=self.run_client([refused,connected])
        refused.request.assert_not_called();refused.close.assert_called_once()
        connected.request.assert_called_once();connected.getresponse.assert_called_once()
        self.assertTrue(result['complete']);self.assertTrue(result['pass_'])
        self.assertEqual(result['comparison']['token_mismatches'],128)
        self.assertEqual(len(result['connect_attempts']),2)
        self.assertIn('error',result['connect_attempts'][0])
        self.assertTrue(result['connect_attempts'][1]['connected'])

    def test_uncertain_post_is_recorded_and_never_retried(self):
        connected=self.connection();connected.request.side_effect=BrokenPipeError('during original POST')
        result=self.run_client([connected])
        self.assertTrue(result['request_submitted']);self.assertFalse(result['complete'])
        connected.connect.assert_called_once();connected.request.assert_called_once()
        connected.getresponse.assert_not_called()
        self.assertEqual(len(result['connect_attempts']),1)

    def test_connect_failures_use_the_existing_deadline(self):
        refused=self.connection();refused.connect.side_effect=OSError(113,'No route to host')
        result=self.run_client([refused],clock=[0,2])
        refused.request.assert_not_called();self.assertFalse(result['request_submitted'])
        self.assertFalse(result['complete']);self.assertEqual(len(result['connect_attempts']),1)

if __name__=='__main__':unittest.main()
