"""Lifecycle replay uses real HTTP streams, concurrent leases and exact routes."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import socket
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request

from eval.lifecycle import ReplayPool,replay_server,recorded_together,Backend as LifecycleBackend


class Backend:
    def __init__(self,key,memory):
        self.model=dict(model_id=key);self.memory=memory;self.calls=[];self.base=''
    def start(self):self.memory[0]-=4;self.calls.append('start')
    def park(self,level):self.memory[0]+=4;self.calls.append(('park',level))
    def activate(self,level):self.memory[0]-=4;self.calls.append(('activate',level))


class LifecycleReplay(unittest.TestCase):
    @contextmanager
    def pool(self,count=3):
        with tempfile.TemporaryDirectory() as root:
            memory=[10];backends=[Backend(str(i),memory) for i in range(count)]
            pool=ReplayPool(backends,2,Path(root)/'transitions.jsonl',lambda:memory[0]);pool.prepare()
            self.assertEqual(memory[0],10)
            self.assertTrue(all(e['demand']==4 for e in pool.entries.values()))
            yield pool,backends

    def test_parallel_models_and_same_model_pin_until_last_stream(self):
        with self.pool() as (pool,backends):
            deadline=time.monotonic()+3
            first=pool.lease('0',deadline);first.__enter__()
            same=pool.lease('0',deadline);same.__enter__()
            second=pool.lease('1',deadline);second.__enter__()
            ready=threading.Event();done=threading.Event();errors=[]
            def third():
                try:
                    with pool.lease('2',deadline):ready.set();done.wait(2)
                except Exception as error:errors.append(error)
            worker=threading.Thread(target=third);worker.start()
            try:
                self.assertFalse(ready.wait(.03))
                first.__exit__(None,None,None)
                self.assertFalse(ready.wait(.03))
                same.__exit__(None,None,None)
                self.assertTrue(ready.wait(1))
                self.assertFalse(pool.entries['0']['awake'])
                self.assertTrue(pool.entries['1']['awake'])
                self.assertEqual(pool.entries['1']['users'],1)
            finally:
                done.set();second.__exit__(None,None,None);worker.join(2)
            self.assertFalse(errors)
            self.assertEqual(backends[0].calls,['start',('park',2),('activate',2),('park',2)])

    def test_deadline_does_not_park_busy_model_and_failure_is_not_reused(self):
        with self.pool() as (pool,backends):
            with pool.lease('0',time.monotonic()+1),pool.lease('1',time.monotonic()+1):
                with self.assertRaises(TimeoutError):
                    with pool.lease('2',time.monotonic()+.01):self.fail('admitted without capacity')
            self.assertEqual(pool.entries['2']['users'],0)
            def fail(_):raise RuntimeError('uncertain wake')
            backends[2].activate=fail
            with self.assertRaisesRegex(RuntimeError,'uncertain wake'):
                with pool.lease('2',time.monotonic()+1):pass
            with self.assertRaisesRegex(RuntimeError,'transition failed'):
                with pool.lease('0',time.monotonic()+1):pass

    def test_sse_is_forwarded_before_eof_and_keeps_backend_pinned(self):
        finish=threading.Event();received=[]
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path,self.rfile.read(int(self.headers['Content-Length'])),self.headers['Authorization']))
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(b'data: {"token":1}\n\n');self.wfile.flush()
                finish.wait(2);self.wfile.write(b'data: [DONE]\n\n')
            def log_message(self,*args):pass
        upstream=ThreadingHTTPServer(('127.0.0.1',0),Upstream)
        upstream_thread=threading.Thread(target=upstream.serve_forever);upstream_thread.start()
        try:
            with self.pool(1) as (pool,backends):
                backends[0].base='http://127.0.0.1:'+str(upstream.server_port)
                backends[0].model['headers']={'Authorization':'Bearer test-only'}
                server=replay_server(pool,dict(control_port=0),1)
                worker=threading.Thread(target=server.serve_forever);worker.start()
                try:
                    url='http://127.0.0.1:'+str(server.server_port)+'/model/0/v1/completions'
                    with urllib.request.urlopen(urllib.request.Request(url,data=b'{"stream":true}'),timeout=1) as response:
                        self.assertEqual(response.readline(),b'data: {"token":1}\n')
                        self.assertEqual(pool.entries['0']['users'],1)
                        finish.set();self.assertEqual(response.read(),b'\ndata: [DONE]\n\n')
                    with pool.changed:
                        self.assertTrue(pool.changed.wait_for(lambda:pool.entries['0']['users']==0,1))
                    self.assertEqual(received,[('/v1/completions',b'{"stream":true}','Bearer test-only')])
                finally:finish.set();server.shutdown();server.server_close();worker.join()
        finally:finish.set();upstream.shutdown();upstream.server_close();upstream_thread.join()

    def test_deployment_ipc_namespace_exists_before_real_unix_bind(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);started=[]
            def launch(argv,env,**kwargs):
                path=Path(env['VLLM_RPC_BASE_PATH'])
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:sock.bind(str(path/'request'))
                started.append((path,env['VLLM_PORT'],env['XDG_CACHE_HOME']))
                return type('Child',(),dict(poll=lambda self:None))()
            with patch('eval.lifecycle.subprocess.Popen',side_effect=launch),patch('eval.lifecycle.request',return_value={}):
                for i in range(2):
                    model=dict(engine='vllm',port=8000+i,argv=['unchanged-server'],env=dict(VLLM_RPC_BASE_PATH=str(root/f'ipc{i}'),VLLM_PORT=str(9000+i),XDG_CACHE_HOME=str(root/'shared-cache')))
                    backend=LifecycleBackend(model,root/f'backend{i}',root);backend.start()
                    self.assertIsNone(backend.ipc)
            self.assertNotEqual(started[0][0],started[1][0])
            self.assertEqual([row[1]for row in started],['9000','9001'])
            self.assertEqual(started[0][2],started[1][2])

    def test_recorded_client_carries_the_scene_slo_and_agent_pacing(self):
        # One scheduler endpoint can serve multiple logical models with their own SLOs.
        slo=dict(scale=0.5,targets={'rq1-m00':dict(ttft_ms=2000,tpot_ms=100)})
        for where in ('lifecycle','top'):
            with self.subTest(where=where),tempfile.TemporaryDirectory() as root:
                job=Path(root);(job/'lifecycle').mkdir()
                models=[dict(model_id='rq1-m00',port=8100,served_model='perf',engine='vllm',name='0',served_models={'rq1-m00':'rq1-m00','rq1-m01':'rq1-m01'})]
                mode=dict(models=models,together=True,corpus='original.jsonl',closed_clients=True,think_s=2.0)
                cfg=dict(request_timeout_ms=120000,lifecycle=mode)
                if where=='lifecycle':mode['slo']=slo
                else:cfg['slo']=slo
                def client(*args,**kwargs):
                    (job/'requests.json').write_text(json.dumps(dict(complete=1,requests=1)))
                    return type('Run',(),dict(returncode=0))()
                with patch('eval.lifecycle.subprocess.run',side_effect=client),patch('eval.lifecycle.control',return_value={}):
                    recorded_together(job,cfg,dict(base='http://guest:8000'))
                config=json.loads((job/'requests-config.json').read_text())
                self.assertEqual(config['slo'],slo)
                self.assertEqual({k:(r['url'],r['model']) for k,r in config['model_map'].items()},{k:('http://guest:8100/v1/completions',k) for k in models[0]['served_models']})
                self.assertIs(config['closed_clients'],True)
                self.assertEqual(config['think_s'],2.0)

    def test_recorded_client_keeps_arrivals_and_resident_routes(self):
        for together in (False,True):
            with self.subTest(together=together),tempfile.TemporaryDirectory() as root:
                job=Path(root);(job/'lifecycle').mkdir()
                models=[dict(model_id='copy/'+str(i),port=8100+i,served_model='perf',engine='vllm',name=str(i))for i in range(6)]
                cfg=dict(request_timeout_ms=120000,lifecycle=dict(models=models,together=together,corpus='original.jsonl',replay_time_scale=1/6))
                def client(*args,**kwargs):
                    (job/'requests.json').write_text(json.dumps(dict(complete=246,requests=246)))
                    return type('Run',(),dict(returncode=0))()
                with patch('eval.lifecycle.subprocess.run',side_effect=client),patch('eval.lifecycle.control',return_value={}):
                    recorded_together(job,cfg,dict(base='http://guest:8000'))
                config=json.loads((job/'requests-config.json').read_text())
                self.assertEqual(config['replay'],'original.jsonl');self.assertEqual(config['replay_time_scale'],1/6)
                self.assertEqual(config['timeout_ms'],120000)
                for i,(key,route) in enumerate(config['model_map'].items()):
                    self.assertEqual(route['url'],f'http://guest:{8100+i}/v1/completions' if together else f'http://guest:8002/model/copy%2F{i}/v1/completions')
