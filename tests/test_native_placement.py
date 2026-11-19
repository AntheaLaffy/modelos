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

    def test_spill_waits_for_a_new_committed_move_before_park_and_reuses_the_original_case(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'guest').mkdir()
            log=job/'guest/eval-boot.log'
            old='ROLE_PREFIX_MOVE committed object=old from=ram to=disk\n'
            log.write_text(old)
            (job/'native-request.sse').write_bytes(b'first raw stream')
            connection=Connection([1,1,7,5,6,1])
            submit=connection.request
            fence='ROLE_PREFIX_MOVE committed object=actual generation=1 from=ram to=disk'
            def command(method,path,headers):
                submit(method,path,headers)
                if path.endswith('/prefix-spill/3'):
                    with log.open('a') as stream:stream.write('ROLE_PREFIX_MOVE pending from=ram to=disk\n')
                if path.endswith('/park/3'):
                    self.assertIn(fence,log.read_text())
            connection.request=command
            def complete_move(_):
                self.assertNotIn(('POST','/modelos/control/park/3'),connection.calls)
                with log.open('a') as stream:stream.write(fence+'\n')
            config=dict(target=dict(instance=3),spill_prefix=True)
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement.time,'sleep',side_effect=complete_move),patch.object(native_placement,'request',return_value=dict(complete=True,status=200)) as request:
                result=native_placement.run(SimpleNamespace(host='guest'),job,config,dict(complete=True,status=200),time.monotonic()+10)
            self.assertTrue(result['pass_'])
            self.assertEqual(result['prefix_spill_fence'],fence)
            self.assertEqual(connection.calls[:3],[('GET','/modelos/control/state/3'),('POST','/modelos/control/prefix-spill/3'),('POST','/modelos/control/park/3')])
            self.assertIs(request.call_args.args[2],config)
            self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'first raw stream')

    def test_spill_acceptance_without_a_completed_move_never_parks_or_repeats_the_request(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'guest').mkdir()
            (job/'guest/eval-boot.log').write_text('ROLE_PREFIX_MOVE committed object=old from=ram to=disk\n')
            (job/'native-request.sse').write_bytes(b'kept')
            connection=Connection([1,1])
            ticks=iter([0,0,0,0,2])
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement.time,'monotonic',side_effect=lambda:next(ticks,2)),patch.object(native_placement,'request') as request:
                result=native_placement.run(SimpleNamespace(host='guest'),job,dict(target=dict(instance=3),spill_prefix=True),dict(complete=True,status=200),1)
            self.assertFalse(result['pass_']);request.assert_not_called()
            self.assertTrue(result['prefix_spill_accept']['accepted'])
            self.assertNotIn('prefix_spill_fence',result)
            self.assertIn('write/flush did not complete',result['error'])
            self.assertEqual(connection.calls,[('GET','/modelos/control/state/3'),('POST','/modelos/control/prefix-spill/3')])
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


    def test_reactivated_original_case_is_one_fresh_b1_and_numeric_differences_do_not_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);(job/'native-request.sse').write_bytes(b'pressure cohort')
            connection=Connection([1,7,5,6,1,1])
            probe=dict(case=dict(case_id='original-case5'),request_count=1,target=dict(instance=3))
            config=dict(target=dict(instance=3),reactivated_probe=probe)
            def after(vm,where,selected,deadline):
                self.assertIs(selected,probe);self.assertEqual(connection.calls[-1],('POST','/modelos/control/prefix-flush/3'))
                self.assertEqual((job/'before-park/native-request.sse').read_bytes(),b'pressure cohort')
                return dict(complete=True,status=200,pass_=False,comparison=dict(token_mismatches=121))
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement,'request',side_effect=after) as request,patch.object(native_placement.time,'sleep'):
                result=native_placement.run(SimpleNamespace(host='guest'),job,config,dict(complete=True,status=200),time.monotonic()+10)
            request.assert_called_once();self.assertTrue(result['pass_'])
            self.assertEqual(result['probe_case'],'original-case5');self.assertEqual(result['after']['comparison']['token_mismatches'],121)
            self.assertEqual(result['prefix_flush']['instance'],3)

    def test_reactivated_observation_failure_is_recorded_beside_the_original_stream(self):
        from eval import observe_logits
        class Observation:
            def __init__(self,*args):self.receipt=dict(observed=False,error='missing optional debugger')
            def __enter__(self):return self
            def __exit__(self,*args):pass
        with tempfile.TemporaryDirectory() as temp:
            job=Path(temp);connection=Connection([1,7,5,6,1,1])
            probe=dict(case=dict(case_id='original-case5',output_ids=[1,2,3]),request_count=1,observe_logits=dict(step=2))
            config=dict(target=dict(instance=3),reactivated_probe=probe)
            after=dict(complete=True,status=200,output_ids=[1,2,4],pass_=False)
            with patch.object(native_placement.http.client,'HTTPConnection',return_value=connection),patch.object(native_placement,'request',return_value=after),patch.object(observe_logits,'Observation',Observation),patch.object(native_placement.time,'sleep'):
                result=native_placement.run(SimpleNamespace(host='guest'),job,config,dict(complete=True,status=200),time.monotonic()+10)
            self.assertTrue(result['pass_']);observation=result['logits_observation']
            self.assertFalse(observation['observed']);self.assertTrue(observation['history_matches_reference'])
            self.assertEqual(observation['output_token_at_step'],4)
