# SPDX-License-Identifier: MIT
"""Functional client contract over a real local HTTP/SSE endpoint, no model math."""
import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import traceback
import unittest
from unittest.mock import patch
from eval.result import save


class WitnessProtocol(unittest.TestCase):
    def test_complete_mismatched_and_truncated_streams_keep_actual_receipts(self):
        source = Path(__file__).with_name('owner.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'witness')
        env = dict(json=json, time=time, traceback=traceback, save=save)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(Path(__file__).with_name('owner.py')), 'exec'), env)
        reference = dict(input_ids=[7, 8], output_ids=[11, 12, 13], text='hello', output_text='done')
        # A Strata capture records output ids and no text. Comparing the answer
        # against the missing field made `exact` false for a stream whose ids
        # matched, so three correct Flash cases in dma-head-smoke-r2 read as
        # failures; the plain `reference` above keeps the strict comparison.
        tokenless = dict(reference, output_text=None)
        class Reference:
            # `Oracle(path, library=None)`: the library argument went with
            # b2134a65 and tests/owner.py passes only the path now.
            def __init__(self, path, library=None):
                self.cases = json.loads(Path(path).read_text())['cases']
        for tokens, terminal, exact, prefix, agreement, case in [
            ([11, 12, 13], True, True, '3/3', '3/3', reference),
            ([11, 99, 13], True, False, '1/3', '2/3', reference),
            ([11, 12, 13], False, False, '3/3', '3/3', reference),
            ([11, 12, 13], True, True, '3/3', '3/3', tokenless),
        ]:
            with self.subTest(tokens=tokens, terminal=terminal), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); received = []
                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, *args):
                        pass
                    def respond(self, payload, content_type='application/json'):
                        self.send_response(200)
                        self.send_header('Content-Type', content_type)
                        self.send_header('Content-Length', str(len(payload)))
                        self.end_headers(); self.wfile.write(payload)
                    def do_GET(self):
                        received.append((self.path, None))
                        self.respond(json.dumps(dict(models=[dict(id='fixture', state='ready', instance=2)])).encode())
                    def do_POST(self):
                        payload = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                        received.append((self.path, json.loads(payload) if payload else None))
                        if self.path.startswith('/modelos/control/load/'):
                            self.respond(b'{}'); return
                        line = dict(index=0, output_ids=tokens, text='done',
                                    meta_info=dict(completion_tokens=3, finish_reason=dict(type='length')))
                        wire = b'data: ' + json.dumps(line).encode() + b'\n\n'
                        if terminal: wire += b'data: [DONE]\n\n'
                        self.respond(wire, 'text/event-stream')
                server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
                try:
                    (root/'start.json').write_text(json.dumps(dict(base='http://127.0.0.1:'+str(server.server_port))))
                    (root/'reference.json').write_text(json.dumps(dict(cases=[case])))
                    cfg = dict(text_reference=str(root/'reference.json'), gate_library='reference-fixture', timeout_s=2,
                               witness=dict(model='fixture', activate=dict(model='fixture'), shapes=[[2,3,1]]))
                    with patch('eval.gates.Oracle', Reference):
                        result = env['witness'](root, cfg)
                finally:
                    server.shutdown(); server.server_close(); thread.join()
                self.assertTrue(result['shapes'], result)
                self.assertEqual(result['pass_'], exact, result)
                receipt = json.loads((root/'done.json').read_text())
                stream = receipt['shapes'][0]['streams'][0]
                self.assertEqual(stream['output_ids'], tokens)
                self.assertEqual(stream['common_prefix'], prefix)
                self.assertEqual(stream['agreement'], agreement)
                self.assertEqual(receipt['shapes'][0]['protocol_completed'], terminal)
                self.assertEqual([p for p,_ in received], ['/modelos/control/load/fixture', '/modelos/control/stats', '/generate'])
                self.assertEqual(received[-1][1]['text'], ['hello'])
                self.assertEqual(received[-1][1]['sampling_params']['max_new_tokens'], 3)
                stages = [json.loads(l)['stage'] for l in (root/'client.jsonl').read_text().splitlines()]
                self.assertEqual(stages[-3:], ['generation_start', 'generation_headers', 'generation_complete'])
                self.assertIn(b'data: ', (root/'witness.sse').read_bytes())

    def test_three_models_route_and_park_through_actual_http_receipts(self):
        source = Path(__file__).with_name('owner.py').read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'witness')
        env = dict(json=json, time=time, traceback=traceback, save=save)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(Path(__file__).with_name('owner.py')), 'exec'), env)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);received=[];states={11:1,22:0,33:0}
            class Handler(BaseHTTPRequestHandler):
                def log_message(self,*args): pass
                def respond(self,body,kind='application/json'):
                    data=body if isinstance(body,bytes) else json.dumps(body).encode()
                    self.send_response(200);self.send_header('Content-Type',kind)
                    self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
                def do_GET(self):
                    received.append(self.path)
                    if self.path=='/modelos/control/native-images':
                        self.respond(dict(native_sources=[dict(device=2,source=9)]));return
                    self.respond(dict(models=[dict(id='small',state='ready',default_instance=11),
                                              dict(id='flash',state='ready' if states[22]==1 else 'retained',instance=22)],
                                      instance_profiles=[dict(instance=i,state=v) for i,v in states.items()]))
                def do_POST(self):
                    body=self.rfile.read(int(self.headers.get('Content-Length',0)));received.append(self.path)
                    if self.path=='/modelos/control/load/flash':states[22]=1;self.respond({});return
                    if self.path=='/modelos/control/copies/retain/9':
                        states[33]=5;self.respond(dict(state='retained',status=0,instance=33,image=3));return
                    parks={'/modelos/control/park':11,'/modelos/control/park/flash':22,
                           '/modelos/control/copies/33/park':33}
                    if self.path in parks:states[parks[self.path]]=5;self.respond({});return
                    payload=json.loads(body);tokens={'/generate/11':[11,12,13],'/generate':[21,99,23],
                                                    '/generate/33':[31,32,33]}[self.path]
                    expected={'/generate/11':'small','/generate':'flash','/generate/33':'large'}[self.path]
                    if payload['text']!=[expected]:self.send_error(400);return
                    line=dict(index=0,output_ids=tokens,text='done',meta_info=dict(completion_tokens=3))
                    self.respond(b'data: '+json.dumps(line).encode()+b'\n\ndata: [DONE]\n\n','text/event-stream')
            segments=[]
            for name,tokens in [('small',[11,12,13]),('flash',[21,22,23]),('large',[31,32,33])]:
                ref=root/(name+'.json');ref.write_text(json.dumps(dict(cases=[dict(input_ids=[7,8],
                    output_ids=tokens,text=name,output_text='done')])))
                segment=dict(model=name,reference_corpus=str(ref))
                if name=='flash':segment['activate']=dict(model=name)
                if name=='large':segment['activate']=dict(model=name,device=2)
                segments.append(segment)
            server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                (root/'start.json').write_text(json.dumps(dict(base='http://127.0.0.1:'+str(server.server_port))))
                cfg=dict(text_reference='unused-default-reference',gate_library='',timeout_s=2,
                         witness=dict(segments=segments))
                result=env['witness'](root,cfg)
            finally:server.shutdown();server.server_close();thread.join()
            self.assertTrue(result['pass_'],result)
            self.assertEqual([row['activation']['instance'] for row in result['segments']],[11,22,33])
            self.assertEqual([row['park']['ready']['state'] for row in result['segments']],[5,5,5])
            self.assertEqual(result['segments'][1]['shapes'][0]['streams'][0]['agreement'],'2/3')
            self.assertLess(received.index('/modelos/control/park'),received.index('/modelos/control/load/flash'))
            self.assertLess(received.index('/modelos/control/park/flash'),received.index('/modelos/control/copies/retain/9'))
            self.assertNotIn('/modelos/control/copies/retain/2',received)
            self.assertEqual([p for p in received if p.startswith('/generate')],['/generate/11','/generate','/generate/33'])

    def test_segment_references_are_frozen_with_their_inputs(self):
        from eval.artifacts import freeze_capabilities, verify
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);storage=root/'storage';job=root/'job';storage.mkdir();job.mkdir()
            environment=root/'environment';(environment/'bin').mkdir(parents=True)
            interpreter=environment/'bin/python';interpreter.write_bytes(b'host interpreter fixture')
            refs=[]
            for name in ['first','second']:
                reference=root/(name+'.json');reference.write_text(json.dumps(dict(cases=[dict(text=name,output_ids=[7,8])])))
                refs.append(reference)
            cfg=dict(python=str(interpreter),client_environment=str(environment),
                     witness=dict(segments=[dict(model='first',reference_corpus=str(refs[0])),
                                            dict(model='second',reference_corpus=str(refs[1]))]))
            original=json.loads(json.dumps(cfg))
            frozen=freeze_capabilities(cfg,storage,job);verify(frozen)
            paths=[Path(row['reference_corpus']) for row in frozen['witness']['segments']]
            self.assertEqual(cfg,original)
            self.assertTrue(all(p.is_relative_to(storage) for p in paths))
            self.assertEqual([json.loads(p.read_text())['cases'][0]['text'] for p in paths],['first','second'])
            refs[0].write_text('changed producer file')
            self.assertEqual(json.loads(paths[0].read_text())['cases'][0]['text'],'first')
            receipts={row['path'] for row in frozen['artifacts']}
            self.assertTrue(all(str(p) in receipts for p in paths))


    def test_successful_witness_postlude_uses_actual_streams_without_legacy_cases(self):
        source=(Path(__file__).resolve().parents[1]/'eval/job.py').read_text()
        guest=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='guest')
        launch=next(n for n in ast.walk(guest) if isinstance(n,ast.With) and
                    any(isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Name)
                        and i.context_expr.func.id=='launch' for i in n.items))
        start=next(i for i,n in enumerate(launch.body) if isinstance(n,ast.If) and
                   isinstance(n.test,ast.Name) and n.test.id=='witness')
        code=compile(ast.Module(body=launch.body[start:],type_ignores=[]),'actual-guest-postlude','exec')
        streams=[dict(completion_tokens=2,output_ids=[11,12],reference_ids=[11,12]),
                 dict(completion_tokens=2,output_ids=[31,99],reference_ids=[31,32])]
        for receipt in [
                dict(pass_=True,shapes=[dict(streams=streams)]),
                dict(pass_=True,shapes=[],segments=[
                    dict(shapes=[dict(streams=streams[:1])]),
                    dict(shapes=[dict(streams=streams[1:])])])]:
            result=dict(pass_=False,cases=[],capabilities=receipt)
            env=dict(r=result,witness=True,cpu=False,role=True,cold=False,boot_adapter=False,
                     boot=dict(build=dict(gpu_relocation=True,gpu_placement_steps=True,
                                          training_state=dict(forward=True)),native_kernel=dict(bundle='fixture')))
            with patch('importlib.import_module',side_effect=AssertionError('legacy collector reached')):
                exec(code,env)
            self.assertTrue(result['pass_'])
            self.assertEqual((result['completed_tokens'],result['matched_tokens'],result['token_mismatches']),(4,3,1))
            self.assertEqual(result['token_mismatch_rate'],0.25)
            self.assertEqual(result['cases'],[])

    def test_witness_selects_only_the_serving_guest_without_training_flags(self):
        source=(Path(__file__).resolve().parents[1]/'eval/job.py').read_text()
        tree=ast.parse(source)
        # `run` delegates to `_run` (b7adc096), so find the assignment in whichever
        # top-level function holds it rather than assuming it is `run`'s own body.
        assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id=='sides' for t in n.targets))
        parent=next(n for n in ast.walk(tree) if isinstance(getattr(n,'body',None),list) and assignment in n.body)
        start=parent.body.index(assignment)
        end=next(i for i in range(start,len(parent.body)) if isinstance(parent.body[i],ast.For))
        code=compile(ast.Module(body=parent.body[start:end],type_ignores=[]),'actual-guest-selection','exec')
        for idle in (False,True):
            for training in ({},dict(forward=True)):
                inputs=dict(build=dict(training_state=training),capabilities=dict(witness=dict(segments=[{}])),idle=idle)
                env=dict(inputs=inputs,suite='gpu');exec(code,env)
                self.assertEqual(env['sides'],[('modelos','modelos',False)])
        # A normal suite keeps its CPU control and optional boot-adapter sides.
        for suite,inputs,expected in [
            ('gpu',dict(build={}),[('cpu','cpu',False),('modelos','modelos',False)]),
            ('cpu',dict(build={},uefi=True),[('cpu','cpu',False),('cpu','cpu-boot-adapter',True)]),
        ]:
            env=dict(inputs=inputs,suite=suite);exec(code,env);self.assertEqual(env['sides'],expected)
        guest=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='guest')
        declaration=next(n for n in ast.walk(guest) if isinstance(n,ast.Assign) and
                         any(isinstance(t,ast.Name) and t.id=='witness' for t in n.targets))
        expression=compile(ast.Expression(declaration.value),'actual-witness-admission','eval')
        for cpu,role,expected in [(True,True,False),(False,False,False),(False,True,True)]:
            self.assertEqual(eval(expression,dict(cpu=cpu,role=role,capabilities=dict(witness={'segments':[{}]}))),expected)
