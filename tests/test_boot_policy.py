"""The existing policy-object HTTP route gets this job's exact retained body."""
import json
import shutil
from pathlib import Path
import tempfile
import subprocess
import types
import unittest
from unittest.mock import patch
from eval.boot import attach_policy,policy_input


class PolicyObject(unittest.TestCase):
    def test_actual_object_is_accepted_by_the_production_policy_loader(self):
        def build(*command,tail=()):
            lines=subprocess.check_output(['cargo',*command,'--manifest-path','models/Cargo.toml','--offline',
                '--message-format=json',*tail],text=True).splitlines()
            return [Path(f) for line in lines for f in json.loads(line).get('filenames',[])]
        with tempfile.TemporaryDirectory() as folder:
            built=build('rustc','--example','flash-window-policy','--release',tail=('--','-C','link-arg=-nostartfiles'))
            policy=Path(shutil.copy([f for f in built if f.name=='libflash_window_policy.so'][0],folder))
            decoder=build('build','--example','flash-image-decoder')
            output=subprocess.check_output([[f for f in decoder if f.name=='flash-image-decoder'][0],'--policy',policy],text=True)
        admitted=json.loads(output)
        self.assertGreater(admitted['version'],0)
        self.assertGreater(admitted['mapped_bytes'],0)

    def test_post_uses_retained_body_and_the_bound_instance(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'policy.so'
            path.write_bytes(b'original-object-body')
            selected=policy_input(path)
            path.write_bytes(b'later-build')
            requests=[]
            class Connection:
                def __init__(self,*args,**kwargs):pass
                def request(self,*args,**kwargs):requests.append((args,kwargs))
                def getresponse(self):return types.SimpleNamespace(status=200,read=lambda:b'{"attached":true}')
                def close(self):pass
            with patch('http.client.HTTPConnection',Connection):
                record=attach_policy(types.SimpleNamespace(host='127.0.0.1'),1000,7,selected)
            self.assertEqual(requests[0][0],('POST','/modelos/control/policy-object/7'))
            self.assertEqual(requests[0][1]['body'],b'original-object-body')
            self.assertEqual(record['instance'],7)
            self.assertEqual(record['bytes'],len(b'original-object-body'))
            self.assertEqual(json.loads(record['body']),dict(attached=True))

    def test_control_refusal_is_evidence_without_replacing_the_object_or_route(self):
        class Connection:
            def __init__(self,*args,**kwargs):pass
            def request(self,*args,**kwargs):pass
            def getresponse(self):return types.SimpleNamespace(status=400,read=lambda:b'{"attached":false}')
            def close(self):pass
        with patch('http.client.HTTPConnection',Connection):
            result=attach_policy(types.SimpleNamespace(host='127.0.0.1'),1000,2,
                dict(source='original',bytes=0,body_base64=''))
        self.assertEqual(result['status'],400)
        self.assertEqual(result['source'],'original')
