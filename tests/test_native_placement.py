# SPDX-License-Identifier: MIT
"""Functional placement client: original raw outputs survive a second request."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from eval import native_placement

class Connection:
    def __init__(self, states):
        self.states=iter(states);self.calls=[];self.closed=False
    def request(self,method,path,headers):self.calls.append((method,path))
    def getresponse(self):
        value=dict(accepted=True,instance=3,state=next(self.states),error=0)
        return SimpleNamespace(status=200,read=lambda:json.dumps(value).encode())
    def close(self):self.closed=True

class Placement(unittest.TestCase):
    def test_completed_requests_and_real_states_keep_comparisons_as_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);first=b'original first SSE bytes'
            (job/'native-request.sse').write_bytes(first)
            (job/'native-request.json').write_text('{"phase":"before"}')
            connection=Connection([1,7,7,5,6,6,1])
            before=dict(complete=True,status=200,pass_=False,comparison=dict(token_mismatches=80))
            config=dict(target=dict(instance=3))
            def after(vm,where,selected,deadline):
                self.assertEqual(where,job);self.assertIs(selected,config)
                self.assertEqual((job/'before-park/native-request.sse').read_bytes(),first)
                self.assertFalse((job/'native-request.sse').exists())
                (job/'native-request.sse').write_bytes(b'original second SSE bytes')
                return dict(complete=True,status=200,pass_=False,comparison=dict(token_mismatches=70))
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement,'request',side_effect=after)as request,patch.object(native_placement.time,'sleep'):
                result=native_placement.run(SimpleNamespace(host='guest'),job,config,before,time.monotonic()+10)
            self.assertTrue(result['pass_']);self.assertEqual(request.call_count,1)
            self.assertEqual(result['before']['comparison']['token_mismatches'],80)
            self.assertEqual(result['after']['comparison']['token_mismatches'],70)
            self.assertEqual([m for m,_ in connection.calls].count('POST'),2)
            self.assertTrue(connection.closed)
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),first)
            self.assertEqual(json.loads((job/'native-placement.json').read_text())['parked']['state'],5)
    def test_failed_placement_retains_first_request_and_submits_no_second(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'native-request.sse').write_bytes(b'kept')
            connection=Connection([1,7,4])
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement,'request')as request:
                result=native_placement.run(SimpleNamespace(host='guest'),job,dict(target=dict(instance=3)),dict(complete=True,status=200),time.monotonic()+10)
            self.assertFalse(result['pass_']);request.assert_not_called()
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'kept')
            self.assertTrue(connection.closed)

    def test_owner_growth_finishes_before_explicit_park_without_repeating_the_request(self):
        with tempfile.TemporaryDirectory()as temp:
            job=Path(temp);(job/'native-request.sse').write_bytes(b'first cohort')
            connection=Connection([2,7,5,6,1,7,5,6,1])
            after=dict(complete=True,status=200,pass_=True)
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement,'request',return_value=after)as request,patch.object(native_placement.time,'sleep'):
                result=native_placement.run(SimpleNamespace(host='guest'),job,dict(target=dict(instance=3)),dict(complete=True,status=200),time.monotonic()+10)
            self.assertTrue(result['pass_']);request.assert_called_once()
            self.assertEqual(result['before_state']['state'],1)
            self.assertEqual(connection.calls[:5],[('GET','/modelos/control/state/3')]*5)
            self.assertEqual(sum(method=='POST'for method,_ in connection.calls),2)
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'first cohort')
