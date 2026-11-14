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
        class Reference:
            def __init__(self, path, library):
                self.cases = json.loads(Path(path).read_text())['cases']
        for tokens, terminal, exact, prefix, agreement in [
            ([11, 12, 13], True, True, '3/3', '3/3'),
            ([11, 99, 13], True, False, '1/3', '2/3'),
            ([11, 12, 13], False, False, '3/3', '3/3'),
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
                    (root/'reference.json').write_text(json.dumps(dict(cases=[reference])))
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
