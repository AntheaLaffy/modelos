# SPDX-License-Identifier: MIT
"""The unified boot pressure client preserves streams and never parks for itself."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from eval import native_pressure


class Connection:
    def __init__(self,failed=False):
        self.calls=[];self.copies=0;self.loaded=False;self.closed=False;self.failed=failed

    def request(self,method,path,headers):
        self.calls.append((method,path))

    def getresponse(self):
        method,path=self.calls[-1]
        if path.endswith('native-images'):value=dict(native_sources=[dict(device=2,source=9)])
        elif '/copies/post/' in path:
            self.copies+=1;value=dict(accepted=True,operation=20+self.copies)
        elif '/loads/' in path:
            value=dict(accepted=True,state='failed' if self.failed else 'ready',instance=2+self.copies)
        elif path.endswith('/stats'):
            value=dict(models=[dict(instance=i,image=3,state='ready') for i in [2,3,4]])
        elif '/load/' in path:
            self.loaded=True;value=dict(accepted=True,instance=2,state=6)
        else:value=dict(accepted=True,instance=2,state=1 if self.loaded else 5)
        return SimpleNamespace(status=200,read=lambda:json.dumps(value).encode())

    def close(self):self.closed=True


class Pressure(unittest.TestCase):
    def test_functional_request_preserves_explicit_copy_count_and_source_device(self):
        from eval.native_request import inputs
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'request.json'
            spec=dict(model='Qwen3-8B',pressure_copies=2,pressure_source_device=2,
                      requests=[dict(case_id='functional',input_ids=[1,2],output_tokens=4)])
            path.write_text(json.dumps(spec))
            catalog=[dict(catalog=dict(name='Qwen3-8B',key=3),
                          comparison='literal bytes equal to boot tokenizer')]
            result=inputs(request_file=path,catalog=catalog)
            self.assertEqual((result['pressure_copies'],result['pressure_source_device']),(2,2))
            self.assertIsNone(result['reference'])
            spec['pressure_copies']=True;path.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):inputs(request_file=path,catalog=catalog)

    def test_original_source_copies_and_reload_keep_all_streams_without_explicit_park(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'guest').mkdir()
            (job/'guest/eval-boot.log').write_text(
                'ROLE_IMAGE parked instance=2 pressure=0000000000000001\n'
                'ROLE_IMAGE ram_evicted instance=2 ram_free=1234\n')
            (job/'native-request.sse').write_bytes(b'first original response')
            config=dict(target=dict(instance=2),image_key=3,pressure_source_device=2,pressure_copies=2)
            connection=Connection();routes=[]
            def request(vm,directory,selected,deadline):
                routes.append(selected['endpoint'])
                (directory/'native-request.sse').write_bytes(b'actual stream '+selected['endpoint'].encode())
                self.assertEqual((directory/'guest').resolve(),job/'guest')
                return dict(status=200,complete=True,comparison=None)
            with patch.object(native_pressure.http.client,'HTTPConnection',return_value=connection),patch.object(native_pressure,'request',side_effect=request):
                result=native_pressure.run(SimpleNamespace(host='guest',poll=lambda:None),job,config,
                    dict(status=200,complete=True),time.monotonic()+10)
            self.assertTrue(result['pass_']);self.assertTrue(connection.closed)
            self.assertEqual(routes,['/generate/3','/generate/4','/generate/2'])
            posts=[path for method,path in connection.calls if method=='POST']
            self.assertEqual(posts,['/modelos/control/copies/post/9']*2+['/modelos/control/load/2'])
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'first original response')
            self.assertTrue((job/'pressure-copy-00/native-request.sse').exists())
            self.assertTrue((job/'pressure-copy-01/native-request.sse').exists())
            self.assertTrue((job/'pressure-reloaded/native-request.sse').exists())

    def test_refused_copy_keeps_original_stream_and_submits_no_request(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'native-request.sse').write_bytes(b'kept')
            connection=Connection(failed=True)
            config=dict(target=dict(instance=2),image_key=3,pressure_source_device=2,pressure_copies=2)
            with patch.object(native_pressure.http.client,'HTTPConnection',return_value=connection),patch.object(native_pressure,'request') as request:
                result=native_pressure.run(SimpleNamespace(host='guest',poll=lambda:None),job,config,
                    dict(status=200,complete=True),time.monotonic()+10)
            self.assertFalse(result['pass_']);request.assert_not_called();self.assertTrue(connection.closed)
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'kept')
            self.assertIn('failed',result['error'])


if __name__=='__main__':unittest.main()
