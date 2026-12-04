"""Missing responses remain failed offers and serialize through the real envelope."""
import json
import tempfile
import unittest
from pathlib import Path
from eval.loadgen.client import Case, Request, request_timings, summarize, sse
from unittest.mock import patch
from eval.result import save

class SummaryTest(unittest.TestCase):
    def test_prefix_cache_usage_keeps_server_counts_and_unreported_values(self):
        case = Case(dict(case_id='one', text='hello', shape='4/2'),
                    reference_engine='sglang', final_text_gate=False, url='http://local', model='m')
        request = Request(case, 0)
        self.assertIsNone(request.cached_input_tokens)
        for protocol, body, expected in (
            ('openai', dict(usage=dict(prompt_tokens_details=dict(cached_tokens=3))), 3),
            ('openai', dict(usage=dict(completion_tokens=2)), 3),
            ('sglang', dict(meta_info=dict(cached_tokens=0)), 0)):
            sse(request, 'data: '+json.dumps(body), protocol, 'sglang-stock')
            self.assertEqual(request.cached_input_tokens, expected)
        self.assertEqual(request_timings([request])[0]['cached_input_tokens'], 0)

    def test_no_first_token_keeps_failed_offers_in_rank_and_slo(self):
        case = Case(dict(case_id="one", text="hello", shape="1/2"),
                    reference_engine="sglang", final_text_gate=False, url="http://local", model="m")
        case.model_id = "m"
        good = Request(case, 0)
        good.due = good.dispatched = good.enqueued = 1_000_000
        good.first, good.last, good.done = 11_000_000, 21_000_000, 22_000_000
        good.complete, good.output_count = True, 2
        missing = Request(case, 0)
        missing.due = missing.dispatched = missing.enqueued = 1_000_000
        missing.done = 120_001_000_000
        missing.error = "timeout"
        result = summarize([good, missing], 120, None, 1,
                           final_text_gate=False, replay=True)
        self.assertEqual(result["ttft_p50_ms"], 10)
        self.assertIsNone(result["ttft_p99_ms"])
        self.assertEqual(result["requests_without_first_token"], 1)
        self.assertEqual(result["failed_or_short"], 1)
        self.assertEqual(result["interactive_slo"]["fraction_slo_without_exact"], .5)
        self.assertEqual(result["models"][0]["fraction_slo"], .5)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "perf-done.json"
            save(path, dict(pass_=False, measurements=result))
            loaded = json.loads(path.read_text(), parse_constant=lambda x: self.fail(x))
        self.assertFalse(loaded["pass_"])
        self.assertEqual(loaded["measurements"]["requests"], 2)
        all_missing = summarize([missing], 120, None, 1, final_text_gate=False, replay=True)
        self.assertIsNone(all_missing["ttft_p50_ms"])
        self.assertEqual(all_missing["complete"], 0)
        self.assertEqual(all_missing["offered_reference_unavailable"], 1)
        self.assertIsNone(all_missing["mismatch_rate_offered"])
        self.assertIsNone(all_missing["interactive_slo"]["goodput_rps_with_exact"])
        self.assertIsNone(all_missing["interactive_slo"]["rate_meets_99pct_with_exact"])
        # A real reference and a timed-out response are different facts:
        # completion remains0, while known-reference offered agreement is0.
        case.has_reference = True
        known = summarize([missing],120,None,1,final_text_gate=False,replay=True)
        self.assertEqual(known["offered_reference_unavailable"],0)
        self.assertEqual(known["mismatch_rate_offered"],0)
        self.assertFalse(known["interactive_slo"]["rate_meets_99pct_with_exact"])
        json.dumps(all_missing, allow_nan=False)


class JobsTest(unittest.TestCase):
    def test_a_job_is_a_session_with_its_tool_delays(self):
        def turn(session, index, due, done, complete=True, tool=None):
            row = dict(case_id=f"{session}-{index}", text="t", shape="4/2", arrival_ns=0,
                       input_tokens=4, output_tokens=2, prefix_group=session)
            if tool is not None:
                row["tool_s"] = tool
            case = Case(row, reference_engine="sglang", final_text_gate=False, url="http://local", model="m")
            case.replay_fields(row)
            r = Request(case, 0)
            r.due, r.first, r.last, r.done = due, due + 1_000_000, due + 2_000_000, done
            r.complete, r.output_count = complete, 2
            return r
        second = turn("a", 1, 7_000_000_000, 9_000_000_000, tool=3.5)
        self.assertEqual(second.case.tool_ns, 3_500_000_000)
        self.assertEqual(turn("a", 0, 0, 1, tool=None).case.tool_ns, -1)
        requests = [turn("a", 0, 1_000_000_000, 3_000_000_000), second,
                    turn("b", 0, 1_000_000_000, 2_000_000_000),
                    turn("b", 1, 4_000_000_000, 5_000_000_000, complete=False)]
        jobs = summarize(requests, 10, None, 1, final_text_gate=False, replay=True, gpus=1)["jobs"]
        self.assertEqual((jobs["offered"], jobs["complete"], jobs["turns"]), (2, 1, 4))
        self.assertEqual(jobs["latency_p50_s"], 8.0)
        self.assertEqual(jobs["jobs_per_hour_per_user"], 450.0)
        self.assertEqual(jobs["jobs_per_hour_per_gpu"], 450.0)
        with self.assertRaises(ValueError):
            row = dict(case_id="x", text="t", shape="4/2", arrival_ns=0, input_tokens=4,
                       output_tokens=2, tool_s=-1)
            Case(row, reference_engine="sglang", final_text_gate=False, url="u", model="m").replay_fields(row)
        plain = Case(dict(case_id="p", text="t", shape="1/2"), reference_engine="sglang",
                     final_text_gate=False, url="u", model="m")
        self.assertIsNone(summarize([Request(plain, 0)], 1, None, 1, final_text_gate=False,
                                    replay=False)["jobs"])


class FollowReplayTest(unittest.TestCase):
    def test_subagents_fan_out_after_a_turn_and_the_next_turn_joins_them(self):
        import subprocess, sys, threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen, lock = [], threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                with lock:
                    seen.append(body['prompt'])
                frames = [dict(choices=[dict(text='a', token_ids=[10])], usage=dict(completion_tokens=1)),
                          dict(choices=[dict(text='b', token_ids=[11], finish_reason='length')],
                               usage=dict(completion_tokens=2))]
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for frame in frames:
                    self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
                    self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                url = f'http://127.0.0.1:{server.server_port}/v1/completions'

                def row(name, after, tool):
                    return dict(case_id=name, model_id='m', text=name, shape='1/2', arrival_ns=0,
                                input_tokens=1, output_tokens=2, prefix_group='ax-0', client='c0',
                                after=after, tool_s=tool)
                rows = [row('a', [], 0.0), row('b', ['a'], 0.05), row('c', ['a'], 0.05),
                        row('d', ['b', 'c'], 0.0)]
                replay = root / 'trace.jsonl'
                replay.write_text(''.join(json.dumps(x) + '\n' for x in rows))
                config = dict(engine='vllm', protocol='openai', model='m', url=url, replay=str(replay),
                              closed_clients=True, allow_missing_reference=True, diagnostic=True,
                              unit_fixture=True, timeout_ms=2000, output=str(root / 'result.json'),
                              raw_output=str(root / 'raw.jsonl'))
                path = root / 'config.json'
                path.write_text(json.dumps(config))
                run = subprocess.run([sys.executable, str(Path('eval/loadgen/client.py').resolve()), str(path)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr[-2000:])
                result = json.loads((root / 'result.json').read_text())
                self.assertEqual((result['requests'], result['complete']), (4, 4))
                self.assertEqual((result['jobs']['offered'], result['jobs']['complete']), (1, 1))
            self.assertEqual(seen[0], 'a')
            self.assertEqual(sorted(seen[1:3]), ['b', 'c'])
            self.assertEqual(seen[3], 'd')
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_after_must_list_case_ids(self):
        row = dict(case_id='x', text='t', shape='4/2', arrival_ns=0, input_tokens=4, output_tokens=2,
                   after='a')
        with self.assertRaises(ValueError):
            Case(row, reference_engine='sglang', final_text_gate=False, url='u', model='m').replay_fields(row)
        row['after'] = ['a', 'b']
        case = Case(row, reference_engine='sglang', final_text_gate=False, url='u', model='m')
        case.replay_fields(row)
        self.assertEqual(case.after, ('a', 'b'))


class MixedReplayTest(unittest.TestCase):
    def test_chat_usage_does_not_move_content_timestamps(self):
        case = Case(dict(case_id="chat", text="hello", shape="1/2"),
                    reference_engine="sglang", final_text_gate=False, url="http://local", model="m")
        case.model_id = "chat"
        r = Request(case, 0)
        r.due = 1_000_000
        frames = [dict(choices=[dict(delta=dict(role="assistant"))]),
                  dict(choices=[dict(delta=dict(content="a"))]),
                  dict(choices=[dict(delta=dict(content="b"))]),
                  dict(choices=[], usage=dict(completion_tokens=2))]
        with patch("eval.loadgen.client.now_ns", side_effect=[2_000_000,11_000_000,21_000_000,31_000_000]):
            for frame in frames:sse(r, "data: "+json.dumps(frame), "openai-chat", "strata")
        self.assertEqual((r.first,r.last,r.output_count,r.text),(11_000_000,21_000_000,2,"ab"))
        self.assertTrue(r.known_count)
        self.assertFalse(r.token_ids)
        self.assertFalse(r.single_events)
        self.assertEqual((r.ttft(),r.tpot()),(10,10))

    def test_mixed_protocol_replay_over_real_http(self):
        import subprocess, sys, threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append((self.path,body,self.headers.get('Authorization')))
                if self.path=='/chat':
                    frames=[dict(choices=[dict(delta=dict(role='assistant'))]),
                            dict(choices=[dict(delta=dict(content='a'))]),
                            dict(choices=[dict(delta=dict(content='b'),finish_reason='length')]),
                            dict(choices=[],usage=dict(completion_tokens=2))]
                else:
                    frames=[dict(choices=[dict(text='a',token_ids=[10])],usage=dict(completion_tokens=1)),
                            dict(choices=[dict(text='b',token_ids=[11],finish_reason='length')],usage=dict(completion_tokens=2))]
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                for frame in frames:
                    raw=('data: '+json.dumps(frame)+'\n\n').encode()
                    self.wfile.write(raw[:7]);self.wfile.flush();self.wfile.write(raw[7:]);self.wfile.flush()
                self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);url=f'http://127.0.0.1:{server.server_port}'
                rows=[dict(case_id=m,model_id=m,text='original '+m,shape='1/2',arrival_ns=0,input_tokens=1,output_tokens=2)for m in ['native','flash']]
                replay=root/'trace.jsonl';replay.write_text(''.join(json.dumps(x)+'\n'for x in rows))
                config=dict(engine='mixed',protocol='openai',model='perf',url=url+'/native',
                            model_map=dict(native=dict(url=url+'/native',model='perf',engine='vllm',protocol='openai'),
                                           flash=dict(url=url+'/chat',model='flash',engine='strata',protocol='openai-chat')),
                            replay=str(replay),replay_time_scale=1/6,allow_missing_reference=True,diagnostic=True,unit_fixture=True,
                            headers={'Authorization':'Bearer fixture'},timeout_ms=1000,output=str(root/'result.json'),raw_output=str(root/'raw.jsonl'))
                path=root/'config.json';path.write_text(json.dumps(config))
                run=subprocess.run([sys.executable,str(Path('eval/loadgen/client.py').resolve()),str(path)],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr[-2000:])
                result=json.loads((root/'result.json').read_text());raw=[json.loads(x)for x in (root/'raw.jsonl').read_text().splitlines()]
                self.assertEqual((result['requests'],result['complete']), (2,2))
                self.assertEqual(len(result['models']),2)
                self.assertTrue(all(x['output_tokens']==2 and x['output_text']=='ab' for x in raw))
                self.assertEqual({x['model_id']:x['token_ids_available']for x in raw},{'native':True,'flash':False})
                self.assertIsNone(result['mismatch_rate_offered'])
            bypath={path:(body,auth)for path,body,auth in seen}
            self.assertEqual(bypath['/native'][0]['prompt'],'original native')
            self.assertEqual(bypath['/chat'][0]['messages'],[dict(role='user',content='original flash')])
            self.assertEqual(bypath['/chat'][0]['max_tokens'],2)
            self.assertEqual(bypath['/chat'][0]['stream_options'],dict(include_usage=True))
            self.assertTrue(all(auth=='Bearer fixture'for _,auth in bypath.values()))
        finally:
            server.shutdown();server.server_close();thread.join()


class ScaledSloTest(unittest.TestCase):
    def test_each_model_is_judged_by_its_own_targets_times_the_scale(self):
        from eval.loadgen.client import model_slo, request_headers

        def made(model, ttft_ms, tpot_ms):
            case = Case(dict(case_id=f"{model}-{ttft_ms}", text="t", shape="1/3"), reference_engine="sglang",
                        final_text_gate=False, url="http://local", model="m")
            case.model_id = model
            r = Request(case, 0)
            r.due = r.dispatched = r.enqueued = 0
            r.first = int(ttft_ms * 1e6)
            r.last = r.done = r.first + int(2 * tpot_ms * 1e6)
            r.complete, r.output_count = True, 3
            return r
        requests = [made("small", 400, 20), made("small", 1200, 20), made("large", 900, 60)]
        targets = dict(ttft_ms=2000, tpot_ms=100)
        config = dict(slo=dict(scale=0.5, models=dict(small=targets, large=targets)))
        self.assertEqual(model_slo([r.case for r in requests], config), 0.5)
        result = summarize(requests, 10, None, 1, final_text_gate=False, replay=True)
        rows = {row["model_id"]: row for row in result["models"]}
        self.assertEqual((rows["small"]["slo_target_ttft_ms"], rows["small"]["slo_target_tpot_ms"]), (1000, 50))
        self.assertEqual((rows["small"]["slo_target_requests"], rows["large"]["slo_target_requests"]), (1, 0))
        self.assertEqual((result["scaled_slo"]["met"], result["scaled_slo"]["requests"]), (1, 3))
        self.assertEqual(result["scaled_slo"]["models_at_90pct"], 0)
        self.assertEqual(request_headers({}, "modelos", requests[0].case.slo[0])["X-Deadline-Ms"], "1000")
        with self.assertRaises(ValueError):
            model_slo([made("other", 1, 1).case], config)
        self.assertIsNone(model_slo([made("small", 1, 1).case], {}))
        plain = summarize([made("small", 400, 20)], 10, None, 1, final_text_gate=False, replay=True)
        self.assertNotIn("scaled_slo", plain)
        self.assertNotIn("slo_target_requests", plain["models"][0])


class DeadlineHeaderTest(unittest.TestCase):
    def test_modelos_requests_carry_the_interactive_first_token_deadline(self):
        from eval.loadgen.client import INTERACTIVE_TTFT_MS, request_headers
        run = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        sent = request_headers(run, "modelos")
        self.assertEqual(sent["X-Deadline-Ms"], str(INTERACTIVE_TTFT_MS))
        self.assertEqual(sent["Content-Type"], "application/json")
        self.assertNotIn("X-Deadline-Ms", run, "the run's headers stay shared and unchanged")
        self.assertIs(request_headers(run, "vllm"), run)
        self.assertIs(request_headers(run, "sglang"), run)
