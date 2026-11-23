"""The existing policy-object HTTP route gets this job's exact retained body."""
import json
from pathlib import Path
import tempfile
import subprocess
import types
import unittest
from unittest.mock import patch
from eval.boot import attach_policy,policy_input


class PolicyObject(unittest.TestCase):
    def test_actual_object_is_accepted_by_the_production_policy_loader(self):
        subprocess.run(['cargo','rustc','--manifest-path','models/Cargo.toml','--offline',
            '--example','flash-window-policy','--release','--','-C','link-arg=-nostartfiles'],check=True)
        subprocess.run(['cargo','build','--manifest-path','models/Cargo.toml','--offline',
            '--example','flash-image-decoder'],check=True)
        output=subprocess.check_output(['/workspaces/core/mtp-build/cargo/debug/examples/flash-image-decoder',
            '--policy','/workspaces/core/mtp-build/cargo/release/examples/libflash_window_policy.so'],text=True)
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
