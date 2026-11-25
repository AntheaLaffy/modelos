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
            path=ROOT/'eval/bench/corpora'/('qwen3-'+model+'-smoke-reference.json')
            row=inputs('sharegpt-5-128-89e199092990',path,build['native_text_catalog'])
            self.assertEqual(row['provenance']['model'],row['model'])
            self.assertNotIn('endpoint',row)
            self.assertEqual(len(row['case']['input_ids']),128)
            rows.append(row)
        self.assertNotEqual(rows[0]['image_key'],rows[1]['image_key'])
        with self.assertRaises(ValueError):inputs(reference=path,catalog=())
    def test_reactivated_probe_selects_the_unchanged_original_case_independently_of_the_cohort(self):
        from eval.boot import inputs as boot_inputs
        reference=ROOT/'eval/bench/corpora/qwen3-0.6b-smoke-reference.json'
        original=json.loads(reference.read_text())['cases']
        first,probe=original
        selected=boot_inputs('native-placement',case_id=[first['case_id'],probe['case_id']],
            reference=reference,requests=128,reactivated_case=probe['case_id'])
        self.assertEqual(selected['native_request']['request_count'],128)
        after=selected['reactivated_probe'];self.assertEqual(after['request_count'],1)
        self.assertEqual(after['case'],probe);self.assertEqual(after['reference'],str(reference))
        self.assertEqual(after['image_key'],selected['native_request']['image_key'])
        self.assertEqual(after['model'],selected['native_request']['model'])
        self.assertEqual(len(after['case']['input_ids']),128)

    def test_reactivated_case_survives_real_cli_submission_and_worker_preparation(self):
        import tempfile
        from unittest.mock import patch
        from eval import job
        from tools.test_runtime import main
        reference=ROOT/'eval/bench/corpora/qwen3-0.6b-smoke-reference.json'
        first,probe=json.loads(reference.read_text())['cases']
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);directory=base/'probe'
            # Run the real submission serialization and preparation. Only the
            # memory supervisor and final VM queue are replaced on the host.
            def prepare(command):
                self.assertEqual(command[-2],'supervise')
                return job.prepare(Path(command[-1]))
            with patch.object(job,'BASE',base),patch.object(job,'STOP',base/'absent'), \
                    patch.object(job,'require_disk_headroom'), \
                    patch.object(job,'record',return_value=dict(repo_commit='host-record')), \
                    patch('eval.memory.worker_limit'), \
                    patch.object(job.subprocess,'call',side_effect=prepare), \
                    patch.object(job,'enqueue',return_value=0) as enqueue, \
                    patch.dict(job.os.environ):
                code=main(['boot','--mode','native-placement','--reference',str(reference),
                    '--case',first['case_id'],'--requests','128',
                    '--reactivated-case',probe['case_id'],
                    '--output',str(directory),'--wait'])
            self.assertEqual(code,0)
            submitted=json.loads((directory/'submission.json').read_text())
            self.assertEqual(submitted['reactivated_case'],probe['case_id'])
            found=enqueue.call_args.args[1]
            self.assertEqual(found['native_request']['request_count'],128)
            self.assertEqual(found['reactivated_probe']['request_count'],1)
            self.assertEqual(found['reactivated_probe']['case'],probe)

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
    def run_client(self, connections, clock=None, *, case=None, reference="retained-reference"):
        import tempfile
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from eval import native_request
        with tempfile.TemporaryDirectory() as temporary:
            job=Path(temporary);(job/'guest').mkdir();(job/'guest/eval-boot.log').write_text('original guest')
            config=dict(model='original',reference=reference,case=case or dict(case_id='original',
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

    def test_timeout_retains_received_tokens_and_times_without_completion(self):
        connected=self.connection()
        response=connected.getresponse.return_value
        raw=b'data: '+json.dumps(dict(text='partial',output_ids=[5005],
            meta_info=dict(completion_tokens=1))).encode()+b'\n'
        response.readline.side_effect=[raw,b'\n',TimeoutError('original deadline')]
        result=self.run_client([connected])
        self.assertFalse(result['pass_']);self.assertFalse(result['complete'])
        self.assertIn('TimeoutError',result['error'])
        self.assertEqual(result['output_ids'],[5005]);self.assertEqual(result['completion_tokens'],1)
        self.assertEqual(result['output_text'],'partial')
        self.assertEqual(len(result['sse_events']),2)
        self.assertEqual(result['sse_events'][0]['kind'],'event')
        connected.request.assert_called_once()

    def test_functional_shape_uses_its_budget_without_a_fabricated_reference(self):
        connected=self.connection();response=connected.getresponse.return_value
        raw=b'data: '+json.dumps(dict(text='functional',output_ids=[5005]*4,
            meta_info=dict(completion_tokens=4))).encode()+b'\n'
        response.readline.side_effect=[raw,b'\n',b'']
        case=dict(case_id='functional-3-4',input_ids=[1,2,3],output_tokens=4)
        result=self.run_client([connected],case=case,reference=None)
        self.assertTrue(result['pass_']);self.assertTrue(result['complete'])
        self.assertEqual(result['completion_tokens'],4);self.assertIsNone(result['comparison'])
        body=json.loads(connected.request.call_args.args[2])
        self.assertEqual(body['input_ids'],[1,2,3]);self.assertEqual(body['sampling_params']['max_new_tokens'],4)

    def test_connect_failures_use_the_existing_deadline(self):
        refused=self.connection();refused.connect.side_effect=OSError(113,'No route to host')
        result=self.run_client([refused],clock=[0,2])
        refused.request.assert_not_called();self.assertFalse(result['request_submitted'])
        self.assertFalse(result['complete']);self.assertEqual(len(result['connect_attempts']),1)

    def test_overall_deadline_interrupts_an_http_stream_still_receiving_bytes(self):
        self.run_deadline_stream(dribble=True)

    def test_overall_deadline_interrupts_a_silent_read_after_a_partial_event(self):
        self.run_deadline_stream(dribble=False)

    def run_deadline_stream(self, *, dribble):
        import socket
        import tempfile
        import threading
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from eval import native_request
        stop=threading.Event()
        listener=socket.socket()
        listener.bind(('127.0.0.1',0));listener.listen(1);listener.settimeout(3)
        port=listener.getsockname()[1]
        raw=b'data: '+json.dumps(dict(text='retained prefix',output_ids=[5005],
            meta_info=dict(completion_tokens=1))).encode()+b'\n\n'
        def serve():
            try:
                connection,_=listener.accept()
                with connection:
                    connection.recv(4096)
                    # Leave less of the overall budget than the socket's
                    # original timeout before either form of pending read.
                    if stop.wait(.25):
                        return
                    connection.sendall(b'HTTP/1.1 200 OK\r\nConnection: close\r\n'
                        b'Content-Type: text/event-stream\r\n\r\n'+raw)
                    if dribble:
                        # A never-finished comment keeps individual reads alive.
                        until=time.monotonic()+3
                        while time.monotonic()<until and not stop.wait(.02):
                            connection.sendall(b':')
                    else:
                        # R13 stopped receiving bytes after its partial event.
                        stop.wait(3)
            except OSError:
                pass
        server=threading.Thread(target=serve,daemon=True);server.start()
        original=native_request.http.client.HTTPConnection
        try:
            with tempfile.TemporaryDirectory() as temporary:
                job=Path(temporary);(job/'guest').mkdir()
                (job/'guest/eval-boot.log').write_text('original guest')
                config=dict(model='original',reference=None,case=dict(case_id='stream',
                    input_ids=[1,2,3],output_tokens=2),boundary='CPU HTTP deadline',endpoint='/generate/17')
                with patch.object(native_request.http.client,'HTTPConnection',
                        side_effect=lambda host,unused,**kw:original(host,port,**kw)):
                    started=time.monotonic()
                    result=native_request.run(SimpleNamespace(host='127.0.0.1'),job,
                        config,started+.35)
                    elapsed=time.monotonic()-started
                self.assertLess(elapsed,.5,
                    'The original .35s deadline must interrupt the read, not wait '
                    'for its reset socket timeout or the server three-second close')
                self.assertFalse(result['pass_']);self.assertFalse(result['complete'])
                self.assertIn('Original request deadline',result['error'])
                self.assertTrue(result['request_submitted'])
                self.assertEqual(result['completion_tokens'],1)
                self.assertEqual(result['output_text'],'retained prefix')
                self.assertIn(raw,(job/'native-request.sse').read_bytes())
        finally:
            stop.set();listener.close();server.join(3)

class RequestCohort(unittest.TestCase):
    def cases(self):
        return [dict(case_id='short', input_ids=[1]*3, output_ids=[3]*2, output_text='short reference'),
                dict(case_id='long', input_ids=[2]*5, output_ids=[4]*4, output_text='long reference')]

    def test_original_unequal_cases_cycle_without_changing_their_data(self):
        from unittest.mock import patch
        from eval import native_request
        cases=self.cases();original=json.loads(json.dumps(cases))
        with patch.object(native_request,'Oracle') as oracle:
            oracle.return_value.cases=cases
            oracle.return_value.provenance=dict(model='original')
            row=native_request.inputs(['long','short'],Path('/original-reference'),
                [dict(catalog=dict(name='original',key=7),comparison='literal bytes equal to boot tokenizer')],requests=5)
        self.assertEqual(row['request_count'],5)
        self.assertEqual([c['case_id'] for c in row['cases']],['long','short','long','short','long'])
        self.assertEqual(cases,original)
        self.assertEqual(row['case'],cases[1])

    def cohort(self, fail_first=False, functional=False, count=3, fail_launch=False):
        import io
        import tempfile
        import threading
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from eval import native_request
        state=dict(connected=0,connections=[]);lock=threading.Lock()
        class Connection:
            def __init__(self,*args,**kwargs):
                self.posts=0
                with lock:state['connections'].append(self)
            def connect(self):
                with lock:state['connected']+=1
            def request(self,method,path,body,headers):
                with lock:
                    if state['connected']!=count:raise AssertionError('POST before all connections exist')
                self.posts+=1
                self.body=json.loads(body)
                if fail_first and self.body['input_ids'][0]==2:raise BrokenPipeError('uncertain original POST')
            def getresponse(self):
                n=self.body['sampling_params']['max_new_tokens']
                raw=('data: '+json.dumps(dict(output_ids=[777]*n,text='different',meta_info=dict(completion_tokens=n)))+'\n\ndata: [DONE]\n\n').encode()
                stream=io.BytesIO(raw)
                return SimpleNamespace(status=200,getheaders=lambda:[],readline=stream.readline)
            def close(self):pass
        with tempfile.TemporaryDirectory() as temporary:
            job=Path(temporary);(job/'guest').mkdir();(job/'guest/eval-boot.log').write_text('original guest')
            cases=self.cases()
            if functional:
                cases=[dict(case_id=c['case_id'],input_ids=c['input_ids'],output_tokens=len(c['output_ids']))for c in cases]
            cohort=[cases[i%len(cases)]for i in range(count)]
            config=dict(model='original',reference=None if functional else 'original-reference',case=cases[0],cases=cohort,
                request_count=count,boundary='CPU cohort protocol only',endpoint='/generate/17')
            from concurrent.futures import ThreadPoolExecutor
            class LimitedPool(ThreadPoolExecutor):
                def submit(self,fn,index):
                    if fail_launch and index==1:raise RuntimeError('cannot start client thread')
                    return super().submit(fn,index)
            with patch.object(native_request,'ThreadPoolExecutor',LimitedPool),patch.object(native_request.http.client,'HTTPConnection',Connection),patch.object(native_request,'Oracle') as oracle:
                oracle.return_value.check.return_value=dict(exact_tokens=False,exact_text=False,token_mismatches=2)
                result=native_request.run(SimpleNamespace(host='guest'),job,config,time.monotonic()+10)
            saved=json.loads((job/'native-request.json').read_text())
            self.assertEqual(saved['completed_requests'],result['completed_requests'])
            for index,row in enumerate(result['requests']):
                directory=job/'native-requests'/('request-%04d'%index)
                self.assertTrue((directory/'native-request.json').exists())
                if row.get('client_started') is False:
                    self.assertFalse(row['request_submitted'])
                    self.assertFalse((directory/'native-request-body.json').exists())
                    continue
                self.assertEqual(json.loads((directory/'native-request-body.json').read_text())['input_ids'],cohort[index]['input_ids'])
                saved_input=json.loads((directory/'native-request-inputs.json').read_text())
                self.assertEqual(saved_input['request_count'],1)
                self.assertEqual((saved_input['cohort_index'],saved_input['cohort_size']),(index,count))
                self.assertEqual(row['case_id'],cohort[index]['case_id'])
                self.assertIn('original guest',row['serial_tail'])
            return result,state

    def test_thread_launch_failure_releases_barrier_and_retains_every_request(self):
        result,state=self.cohort(functional=True,fail_launch=True)
        self.assertFalse(result['pass_']);self.assertFalse(result['complete'])
        self.assertEqual(result['submitted_requests'],0)
        self.assertEqual(result['completed_requests'],0)
        self.assertEqual(len(result['requests']),3)
        self.assertIn('BrokenBarrierError',result['requests'][0]['error'])
        self.assertTrue(all(r.get('client_started') is False for r in result['requests'][1:]))
        self.assertTrue(all(c.posts==0 for c in state['connections']))

    def test_functional_cohort_retains_each_length_and_reports_comparison_unavailable(self):
        result,state=self.cohort(functional=True)
        self.assertTrue(result['pass_']);self.assertEqual(result['completion_tokens'],8)
        self.assertEqual([r['completion_tokens']for r in result['requests']],[2,4,2])
        self.assertTrue(all(r['comparison']is None for r in result['requests']))
        self.assertTrue(all(r['available']is False for r in result['comparisons']))
        self.assertEqual([c.posts for c in state['connections']],[1,1,1])

    def test_functional_file_keeps_data_and_does_not_load_an_oracle(self):
        import tempfile
        from unittest.mock import patch
        from eval import native_request
        cases=[dict(case_id='a',input_ids=[7],output_tokens=3),
               dict(case_id='b',input_ids=[8,9,10],output_tokens=5)]
        with tempfile.TemporaryDirectory()as directory:
            p=Path(directory)/'functional.json';spec=dict(model='original',requests=cases,provenance=dict(scope='functional geometry only'))
            p.write_text(json.dumps(spec));original=p.read_bytes()
            with patch.object(native_request,'Oracle')as oracle:
                row=native_request.inputs(request_file=p,catalog=[dict(catalog=dict(name='original',key=7),comparison='literal bytes equal to boot tokenizer')],requests=3)
                oracle.assert_not_called()
            self.assertIsNone(row['reference']);self.assertEqual(row['model'],'original')
            self.assertEqual(row['cases'],[cases[0],cases[1],cases[0]])
            self.assertEqual(p.read_bytes(),original)
            self.assertNotIn('output_ids',row['case'])

    def test_all_connected_before_post_and_each_stream_keeps_its_own_case(self):
        result,state=self.cohort()
        self.assertTrue(result['pass_'])
        self.assertEqual(result['submitted_requests'],3)
        self.assertEqual(result['completed_requests'],3)
        self.assertEqual(result['completion_tokens'],8)
        self.assertEqual([row['completion_tokens'] for row in result['requests']],[2,4,2])
        self.assertTrue(all(row['comparison']['exact_tokens'] is False for row in result['requests']))
        self.assertEqual([c.posts for c in state['connections']],[1,1,1])

    def test_uncertain_client_post_is_not_retried_or_hidden_by_other_streams(self):
        result,state=self.cohort(fail_first=True)
        self.assertFalse(result['pass_'])
        self.assertEqual(result['submitted_requests'],3)
        self.assertEqual(result['completed_requests'],2)
        self.assertIn('BrokenPipeError',result['requests'][1]['error'])
        self.assertEqual([c.posts for c in state['connections']],[1,1,1])


if __name__=='__main__':unittest.main()


class NativeCacheVolume(unittest.TestCase):
    def test_peer_files_bind_their_own_models_and_keep_one_declared_cache_volume(self):
        import tempfile
        catalog=[dict(catalog=dict(name=name,key=key),comparison='literal bytes equal to boot tokenizer') for key,name in [(1,'A'),(2,'B')]]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'cache.raw').write_bytes(bytes(4096))
            (root/'peer.json').write_text(json.dumps(dict(model='B',requests=[dict(case_id='b',input_ids=[5,6],output_tokens=1)])))
            source=root/'requests.json'
            source.write_text(json.dumps(dict(model='A',cache_volume='cache.raw',cache_peers=['peer.json'],spill_prefix=True,requests=[dict(case_id='a',input_ids=[1,2,3],output_tokens=1)])))
            row=inputs(request_file=source,catalog=catalog)
            self.assertEqual(row['model'],'A');self.assertEqual(row['image_key'],1)
            peer=row['cache_peers'][0]
            self.assertEqual(peer['model'],'B');self.assertEqual(peer['image_key'],2)
            self.assertEqual(peer['case']['input_ids'],[5,6]);self.assertEqual(peer['case']['output_tokens'],1)
            self.assertNotIn('cache_volume',peer);self.assertIsNone(peer['reference'])
            self.assertEqual(row['cache_volume']['bytes'],4096)

    def test_functional_cache_volume_uses_the_original_writable_guest_port(self):
        import tempfile
        from eval.boot import inputs as boot_inputs
        build=json.loads(Path('/workspaces/core/mtp-build/build-done.json').read_text())
        entry=build['native_text_catalog'][0]
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);volume=root/'cache.raw';volume.write_bytes(bytes(4096))
            spec=root/'requests.json'
            spec.write_text(json.dumps(dict(model=entry['catalog']['name'],cache_volume='cache.raw',spill_prefix=True,
                requests=[dict(case_id='cache',input_ids=[10,11,12],output_tokens=1)])))
            row=inputs(request_file=spec,catalog=[entry])
            self.assertEqual(row['cache_volume'],dict(path=str(volume.resolve()),bytes=4096))
            self.assertEqual(row['case']['input_ids'],[10,11,12])
            found=boot_inputs('native-placement',request_file=spec)
            self.assertEqual(found['writable_disks'],[row['cache_volume']])
            self.assertEqual(found['native_request']['case']['output_tokens'],1)
            self.assertTrue(row['spill_prefix'])
            self.assertTrue(found['native_request']['spill_prefix'])
            self.assertTrue(found['native_placement'])
            self.assertNotIn('cache_volume',entry)
