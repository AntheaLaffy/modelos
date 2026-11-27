"""Real localhost HTTP plus CPU worker callbacks; no model/device execution."""
import json
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from eval.bench.aegaeon_controller import SingleGPUController
from eval.bench.aegaeon_frontend import RequestService,http_server
from eval.bench.test_aegaeon_controller import CPUClient,costs


class Client(CPUClient):
    def call(self,op,**data):
        if op=='prepare':
            self.events.append((op,data))
            return {'prompt':{'prompt_token_ids':[10,11]},'prompt_tokens':2}
        frames=super().call(op,**data)
        if op=='step':
            for frame in frames:
                for choice in frame['outputs']:
                    choice.update(index=0,text='词\u2028\n',finish_reason='length' if frame['finished'] else None)
        return frames


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.client=Client('a');self.controller=SingleGPUController({'a':self.client},costs(),.1)
        self.service=RequestService(self.controller)
        self.server=http_server(('127.0.0.1',0),self.service)
        self.thread=threading.Thread(target=self.server.serve_forever);self.thread.start()
        self.base='http://127.0.0.1:'+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join();self.service.close()
    def post(self,**values):
        body=dict(model='a',prompt='original\n\u2028',max_tokens=2,temperature=0,seed=42,
                  ignore_eos=True,**values)
        return urlopen(Request(self.base+'/v1/completions',data=json.dumps(body).encode(),
                               headers={'Content-Type':'application/json'}),timeout=10)
    def test_nonstream_aggregates_native_text_and_exact_token_usage(self):
        with self.post() as response:value=json.load(response)
        self.assertEqual(value['choices'][0]['text'],'词\u2028\n'*2)
        self.assertEqual(value['choices'][0]['finish_reason'],'length')
        self.assertEqual(value['usage'],{'prompt_tokens':2,'completion_tokens':2,'total_tokens':4})
        prepare=next(d for op,d in self.client.events if op=='prepare')
        self.assertEqual(prepare['prompt'],'original\n\u2028')
        added=next(d for op,d in self.client.events if op=='add')
        self.assertEqual(added['prompt'],{'prompt_token_ids':[10,11]})
        self.assertEqual(added['params'],{'max_tokens':2,'temperature':0,'seed':42,'ignore_eos':True})
    def test_stream_native_deltas_finish_usage_and_done(self):
        with self.post(stream=True,stream_options={'include_usage':True}) as response:
            frames=[line.removeprefix(b'data: ').strip() for line in response if line.startswith(b'data: ')]
        self.assertEqual(frames[-1],b'[DONE]')
        values=[json.loads(frame) for frame in frames[:-1]]
        self.assertEqual([v['choices'][0]['text'] for v in values],['词\u2028\n']*2)
        self.assertNotIn('usage',values[0]);self.assertEqual(values[-1]['usage']['completion_tokens'],2)
    def test_models_and_unsupported_chat_route(self):
        with urlopen(self.base+'/v1/models',timeout=10) as response:
            self.assertEqual(json.load(response)['data'][0]['id'],'a')
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base+'/v1/chat/completions',data=b'{}'),timeout=10)
        self.assertEqual(error.exception.code,404);error.exception.close()
    def test_invalid_options_are_not_silently_ignored(self):
        with self.assertRaises(HTTPError) as error:self.post(echo=True)
        self.assertEqual(error.exception.code,400);error.exception.close()
        self.assertFalse(self.client.events)
    def test_prepare_failure_replies_without_poisoning_next_request(self):
        call=self.client.call
        def fail(op,**data):
            if op=='prepare':raise ValueError('bad prompt')
            return call(op,**data)
        self.client.call=fail
        with self.assertRaises(HTTPError) as error:self.post()
        self.assertEqual(error.exception.code,500);error.exception.close()
        self.client.call=call
        with self.post() as response:self.assertEqual(response.status,200)
    def test_step_failure_fans_out_and_closes_worker(self):
        call=self.client.call
        def fail(op,**data):
            if op=='step':raise RuntimeError('native failed')
            return call(op,**data)
        self.client.call=fail
        with self.assertRaises(HTTPError) as error:self.post()
        self.assertEqual(error.exception.code,500);error.exception.close()
        self.service.thread.join(timeout=10)
        self.assertFalse(self.service.thread.is_alive());self.assertTrue(self.client.closed)
        with urlopen(self.base+'/v1/models',timeout=10) as response:self.assertEqual(response.status,200)
    def test_pending_cancel_never_reaches_native_add(self):
        started,release=threading.Event(),threading.Event();call=self.client.call
        def prepare(op,**data):
            if op=='prepare':started.set();self.assertTrue(release.wait(10))
            return call(op,**data)
        self.client.call=prepare
        request=self.service.submit(dict(model='a',prompt='p',max_tokens=2))
        self.assertTrue(started.wait(10));self.service.cancel(request);release.set()
        self.service.close()
        self.assertFalse(any(op=='add' for op,d in self.client.events))


if __name__=='__main__':unittest.main()
