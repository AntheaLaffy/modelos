"""A ModelOS replay uses actual corpus IDs and independent Instance paths."""
from pathlib import Path
import json
import tempfile
import unittest
from eval.perf import _copy_model_ids, _model_routes, _scene_client, _source_copies
import os
import sys
from unittest.mock import patch


def _stub_client(path, body):
    """A stand-in for perf_client.py that exercises the helper's own ordering."""
    path.write_text("import json,sys,time\nfrom pathlib import Path\n"
                    "job=Path(sys.argv[1])\n(job/'client-ready.json').write_text('{}')\n"
                    "while not (job/'client-start.json').exists(): time.sleep(.01)\n" + body)


class _Reply:
    status = 200
    def __enter__(self): return self
    def __exit__(self, *a): return False


class _Guest:
    pid = 4242
    record = {'vhost_threads': []}
    def __init__(self, run_dir):
        self.run_dir = run_dir
    def poll(self): return None


class SceneCopyRoutes(unittest.TestCase):
    def test_later_graph_source_may_publish_after_the_default_instance_is_ready(self):
        responses=iter([
            dict(native_sources=[dict(device=1,source=9),dict(device=2,source=14)]),
            dict(native_sources=[dict(device=1,source=9),dict(device=2,source=14),dict(device=4,source=27)])])
        calls=[]
        def control(method,path):calls.append((method,path));return next(responses)
        with patch('eval.perf.time.monotonic',side_effect=[100,100.1]),patch('eval.perf.time.sleep')as pause:
            rows=_source_copies(control,{'native':2,'graph':4},None,timeout=600)
        self.assertEqual([(token,model)for token,model,row in rows],[(14,'native'),(27,'graph')])
        self.assertEqual(calls,[('GET','/modelos/control/native-images')]*2)
        pause.assert_called_once_with(.1)

    def test_missing_source_still_reports_the_actual_devices_at_the_readiness_deadline(self):
        def control(method,path):return dict(native_sources=[dict(device=1,source=9)])
        with patch('eval.perf.time.monotonic',side_effect=[100,101]),patch('eval.perf.time.sleep')as pause:
            with self.assertRaisesRegex(RuntimeError,r'device 4.*\[1\].*source readiness'):
                _source_copies(control,{'graph':4},None,timeout=1)
        pause.assert_not_called()

    def test_source_publication_changes_are_retained_beside_the_final_mapping(self):
        replies=iter([dict(native_sources=[]),dict(native_sources=[]),
                      dict(native_sources=[dict(device=4,source=27)])])
        with tempfile.TemporaryDirectory()as directory:
            job=Path(directory)
            with patch('eval.perf.time.monotonic',return_value=100),patch('eval.perf.time.sleep'):
                rows=_source_copies(lambda method,path:next(replies),{'graph':4},job,timeout=600)
            self.assertEqual(rows,[(27,'graph',dict(device=4,source=27))])
            log=[json.loads(line)for line in (job/'source-enumerations.jsonl').read_text().splitlines()]
            self.assertEqual([row['native_sources']for row in log],[[],[dict(device=4,source=27)]])
            final=json.loads((job/'native-sources.json').read_text())
            self.assertEqual(final['enumerated'],[dict(device=4,source=27)])
            self.assertEqual(final['scene'],{'graph':4})

    def test_single_agent_trace_keeps_one_default_route_beside_resident_copies(self):
        corpus=Path('eval/bench/corpora/agent-trace-2k-swesmith.jsonl')
        original=corpus.read_bytes();cases=[json.loads(line) for line in original.splitlines()]
        copies=_copy_model_ids(corpus,3)
        self.assertEqual(copies,['1','2','3'])
        cfg=dict(scene=dict(model='Qwen3-0.6B',copies=3,model_instances=dict(zip(copies,[2,3,4]))))
        self.assertEqual(_model_routes('http://guest:8000',cases,cfg),
            {'':dict(url='http://guest:8000/generate',model='Qwen3-0.6B')})
        self.assertEqual(_model_routes('http://guest:8000',cases,dict(scene=dict(model='Qwen3-0.6B'))),
            {'':dict(url='http://guest:8000/generate',model='Qwen3-0.6B')})
        self.assertEqual(len(cases),16);self.assertTrue(all('model_id' not in row for row in cases))
        self.assertEqual(corpus.read_bytes(),original,"arrivals, text, references and output budgets remain original")

    def test_real_four_model_corpus_maps_each_private_copy_to_its_own_route(self):
        corpus='eval/bench/corpora/qwen4-trace-hour.jsonl'
        cases=[json.loads(line) for line in Path(corpus).read_text().splitlines() if line.strip()]
        ids=_copy_model_ids(corpus,3)
        self.assertEqual(ids,['qwen3-0.6b-copy1','qwen3-0.6b-copy2','qwen3-0.6b-copy3'])
        cfg=dict(scene=dict(model="Qwen3-0.6B",copies=3,model_instances=dict(zip(ids,(19,27,31)))))
        routes=_model_routes('http://guest:8000',cases,cfg)
        self.assertEqual(len(routes),4)
        self.assertEqual(routes['qwen3-0.6b-copy0']['url'],'http://guest:8000/generate')
        self.assertEqual({routes[name]['url'] for name in ids},{'http://guest:8000/generate/19','http://guest:8000/generate/27','http://guest:8000/generate/31'})
        self.assertEqual({row['model'] for row in routes.values()},{'Qwen3-0.6B'})
        self.assertEqual({case['model_id'] for case in cases},set(routes))
        with self.assertRaises(ValueError):_copy_model_ids(corpus,4)

    def test_copies_are_admitted_after_the_default_model_is_ready(self):
        # Measured once, expensively: with the copy loop before the load loop, a copy is accepted and reports
        # `ready` on an engine that has no model bound, and then every Request fails with EINVAL
        # (MODEL_REQUEST_ERROR stage=text status=-22 on all instances, zero prompts served). Assert the source
        # order rather than re-running a 25-minute scene for it.
        import inspect
        from eval import perf
        source = inspect.getsource(perf.scene)
        load = source.index("for identity in [*cfg['scene'].get('load_models',[]),target]")
        copies = source.index("cfg['scene'].get('copies')")
        self.assertLess(load, copies, 'copies must be admitted after the default model reaches ready')

    def test_guest_exit_reaps_its_real_replay_client_subtree(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);marker=root/'pids.json'
            child_code="import time;time.sleep(600)"
            parent_code=("import json,os,subprocess,sys,time;"
                "child=subprocess.Popen([sys.executable,'-c',sys.argv[2]]);"
                "open(sys.argv[1],'w').write(json.dumps([os.getpid(),child.pid]));"
                "time.sleep(600)")
            class Guest:
                def poll(self):
                    try:return 7 if len(json.loads(marker.read_text()))==2 else None
                    except (FileNotFoundError,json.JSONDecodeError):return None
            with (root/'client.log').open('w') as log:
                with self.assertRaisesRegex(RuntimeError,'guest exited7'):
                    _scene_client([sys.executable,'-c',parent_code,str(marker),child_code],Guest(),log)
            for pid in json.loads(marker.read_text()):
                with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    def test_live_guest_preserves_client_return_status(self):
        class Guest:
            def poll(self):return None
        with tempfile.TemporaryFile() as log:
            self.assertEqual(_scene_client([sys.executable,'-c','raise SystemExit(3)'],Guest(),log),3)

    def test_catalogue_names_are_not_assumed_to_be_copy_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus=Path(directory)/'trace.jsonl'
            corpus.write_text('\n'.join(json.dumps(dict(model_id=name)) for name in ('gamma','alpha','beta','alpha'))+'\n')
            self.assertEqual(_copy_model_ids(corpus,2),['beta','gamma'])


    def test_parking_scene_needs_its_own_bounded_corpus(self):
        # Measured defect, not a style preference: `requests(name)` with no corpus reuses the scene's own
        # replay, so a parking sample replayed the whole 178-request hour trace to serve one parked model,
        # and the pass condition compared that sample against the parking corpus's length. `park_samples` was
        # wired to no scene at all, so the whole path had never run.
        import inspect
        from eval import perf
        source = inspect.getsource(perf.parked_cost)
        self.assertIn("requests('parking-'+str(index)+'-wake',corpus)", source)
        self.assertIn("def parked_cost(control, requests, target, samples, job, timeout, corpus)", source)
        scene_source = inspect.getsource(perf.scene)
        self.assertIn("A parking scene needs park_corpus", scene_source)
        self.assertIn("parking['cases']", scene_source)

    def test_parking_corpus_is_small_and_complete(self):
        corpus = Path('eval/bench/corpora/park-wake-128.jsonl')
        cases = [json.loads(line) for line in corpus.read_text().splitlines() if line.strip()]
        self.assertLessEqual(len(cases), 8, 'a wake check is bounded traffic, not a replay')
        self.assertGreaterEqual(len(cases), 1)
        self.assertEqual({case['shape'] for case in cases}, {'128/128'})
        self.assertEqual(len({case['case_id'] for case in cases}), len(cases))
        # The wake must reach the Instance parked_cost parks: the default model. A case with no model_id
        # raises KeyError in _model_routes, and one naming a copy would wake a copy instead.
        self.assertEqual({case['model_id'] for case in cases}, {'qwen3-0.6b-copy0'})
        # The loadgen rejects a case with no arrival_ns ("Nonnegative integer arrival_ns required"),
        # which failed the first parking run after the park and wake were already measured.
        self.assertEqual({type(case.get('arrival_ns')) for case in cases}, {int})
        self.assertEqual([case['arrival_ns'] for case in cases],
                         sorted(case['arrival_ns'] for case in cases))
        routes = _model_routes('http://guest:8000', cases, dict(scene=dict(
            model='Qwen3-0.6B', copies=3,
            model_instances={'qwen3-0.6b-copy1': 19, 'qwen3-0.6b-copy2': 27, 'qwen3-0.6b-copy3': 31})))
        self.assertEqual(set(routes), {'qwen3-0.6b-copy0'})
        self.assertEqual(routes['qwen3-0.6b-copy0']['url'], 'http://guest:8000/generate')
        self.assertEqual(routes['qwen3-0.6b-copy0']['model'], 'Qwen3-0.6B')

    def test_a_heterogeneous_scene_names_each_instance_image(self):
        # One guest, two Images: a 0.6B and an 8B. Each Instance must send ITS OWN actual model name,
        # or the guest serves the wrong weights while the trace believes it asked for the other one.
        cfg = {'scene': {'model': 'Qwen3-0.6B',
                         'model_instances': {'qwen3-0.6b-copy1': 1, 'qwen3-8b-copy1': 2},
                         'model_names': {'qwen3-0.6b-copy1': 'Qwen3-0.6B', 'qwen3-8b-copy1': 'Qwen3-8B'}}}
        cases = [{'model_id': 'qwen3-0.6b-copy1'}, {'model_id': 'qwen3-8b-copy1'}]
        routes = _model_routes('http://10.0.2.15:8000', cases, cfg)
        self.assertEqual(routes['qwen3-0.6b-copy1'], dict(url='http://10.0.2.15:8000/generate/1', model='Qwen3-0.6B'))
        self.assertEqual(routes['qwen3-8b-copy1'], dict(url='http://10.0.2.15:8000/generate/2', model='Qwen3-8B'))

    def test_joint_flash_native_requests_use_enumerated_instances_not_registry_head(self):
        # Actual number7 corpus IDs: the native name matches its registered
        # Image; the Flash quantization label uses the scene's default Image.
        cases = [dict(model_id='qwen3.8-flash-next-iq3_s'), dict(model_id='qwen3-0.6b')]
        cfg = dict(scene=dict(model='Qwen3.8-Flash-Next'))
        for native, graph in [(1, 2), (19, 7)]:
            models = [dict(id='Qwen3.8-Flash-Next', instance=graph), dict(id='Qwen3-0.6B', instance=native)]
            for rows in (models, list(reversed(models))):
                routes = _model_routes('http://guest:8000', cases, cfg, rows)
                self.assertEqual(routes['qwen3-0.6b'], dict(url=f'http://guest:8000/generate/{native}', model='Qwen3-0.6B'))
                self.assertEqual(routes['qwen3.8-flash-next-iq3_s'], dict(url=f'http://guest:8000/generate/{graph}', model='Qwen3.8-Flash-Next'))
        # A single-model request without a logical ID also follows its named
        # scene Image, even when another Image is now first in the registry.
        self.assertEqual(_model_routes('http://guest:8000', [{}], dict(scene=dict(model='Qwen3-0.6B')), models)['']['url'],
                         'http://guest:8000/generate/19')

    def test_explicit_copy_routes_keep_their_identity_with_runtime_enumeration(self):
        cases = [dict(model_id='copy')]
        cfg = dict(scene=dict(model='Qwen3-0.6B', model_instances=dict(copy=31)))
        models = [dict(id='Qwen3-0.6B', instance=1)]
        self.assertEqual(_model_routes('http://guest:8000', cases, cfg, models)['copy']['url'], 'http://guest:8000/generate/31')
        cfg['scene']['model_names'] = dict(copy='Image not loaded')
        cfg['scene']['model_instances'] = {}
        with self.assertRaises(ValueError): _model_routes('http://guest:8000', cases, cfg, models)

    def test_a_source_copy_resolves_its_token_from_the_guest_enumeration(self):
        # `copies/post/<source>` takes the runtime's source token, which is slot+1, NOT the device the
        # scene thinks in. The scene names a device; the token must come from the guest's own
        # `native-images` reply, or a layout change silently activates the wrong Image.
        calls = []
        def control(method, path):
            calls.append((method, path))
            if path == '/modelos/control/native-images':
                return {'native_sources': [{'source': 5, 'slot': 4, 'device': 1, 'bytes': 1381466112},
                                           {'source': 6, 'slot': 5, 'device': 2, 'bytes': 16453160960}],
                        'status': 0}
            if path.startswith('/modelos/control/copies/post/'):
                return {'operation': 7}
            if path.startswith('/modelos/control/loads/'):
                return {'state': 'ready', 'instance': 3}
            if path == '/modelos/control/stats':
                return {'models': [{'id': 'Qwen3-8B', 'state': 'ready', 'instance': 3}]}
            return {}
        row = _source_copies(control, {'qwen3-8b-half': 2}, None)
        self.assertEqual(row, [(6, 'qwen3-8b-half',
                                {'source': 6, 'slot': 5, 'device': 2, 'bytes': 16453160960})],
                         'device 2 must resolve to source token 6, not to 2')

    def test_closed_batch_keeps_its_shapes_and_repeats_and_routes_to_the_selected_instance(self):
        # a lane Turn88: a scene that says `closed_shapes` must execute a closed batch. The replay path issues
        # sequential arrivals and reads neither closed_shapes nor closed_repeats, so a B16 "closed" scene routed
        # through it ran sixteen open arrivals once -- open traffic wearing a closed batch's name.
        import eval.perf as perf
        import urllib.request
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            client = job / 'stub-client.py'
            _stub_client(client, "(job/'client-done.json').write_text(json.dumps({'pass_':True}))\n")
            cfg = dict(python=sys.executable, corpus='bench/corpora/qwen3-8b-closed.jsonl',
                       closed_shapes=[['128/128', 16]], closed_repeats=5,
                       ready_timeout_s=10,
                       scene=dict(model='Qwen3-0.6B', closed_model='qwen3-8b-half'))
            with perf._batch_client(job, cfg, 'closed.log', client=client) as child:
                perf.closed_loop(job, {}, cfg, _Guest(job), {'qwen3-8b-half': 2},
                                 'http://guest:8000', child)
            written = json.loads((job / 'job.json').read_text())
            self.assertEqual(written['closed_shapes'], [['128/128', 16]])
            self.assertEqual(written['closed_repeats'], 5)
            self.assertEqual(written['http_endpoint'], '/generate/2')
            self.assertEqual(written['corpus'], 'bench/corpora/qwen3-8b-closed.jsonl')

    def test_closed_batch_refuses_an_instance_the_scene_did_not_activate(self):
        import eval.perf as perf
        with tempfile.TemporaryDirectory() as directory:
            # A different model was activated, so the scene's closed_model has no Instance to route to.
            cfg = dict(python=sys.executable, corpus='bench/corpora/qwen3-8b-closed.jsonl',
                       closed_shapes=[['128/128', 16]], scene=dict(closed_model='qwen3-8b-half'))
            with self.assertRaisesRegex(ValueError, 'not an Instance this scene activated'):
                perf.closed_loop(Path(directory), {}, cfg, None, {'qwen3-0.6b-half': 1}, 'http://guest:8000', None)
            # Nothing activated at all is a different, earlier error.
            with self.assertRaisesRegex(ValueError, 'needs the Instance'):
                perf.closed_loop(Path(directory), {}, cfg, None, {}, 'http://guest:8000', None)

    def test_the_standard_closed_corpus_holds_the_original_sixteen_inputs(self):
        # The measurement only compares with the standard B16 numbers if it uses the same sixteen inputs
        # and their original references. This is the corpus the standard closed client already uses.
        cases = [json.loads(line) for line in
                 Path('eval/bench/corpora/qwen3-8b-closed.jsonl').read_text().splitlines() if line.strip()]
        short = [c for c in cases if c['shape'] == '128/128']
        self.assertEqual(len(short), 16)
        self.assertTrue(all(len(c['input_ids']) == 128 for c in short))
        self.assertTrue(all('sglang-stock' in c['references'] for c in short))
        scene = json.loads(Path('eval/bench/experiments/headline/qwen3-8b-source-b16.json').read_text())
        self.assertEqual(scene['corpus'], 'bench/corpora/qwen3-8b-closed.jsonl')
        self.assertEqual([list(x) for x in scene['closed_shapes']], [['128/128', 16]])
        self.assertEqual(scene['closed_repeats'], 5)

    def test_closed_helper_writes_the_start_receipt_the_standard_client_waits_for(self):
        # Measured the hard way: job ...1794629599045049751 hung with no error because the helper never
        # wrote client-start.json and the standard client blocks on it (perf_client.py:69). Run the real
        # helper against a fake guest and a client that only reads that file, and assert it completes.
        import eval.perf as perf
        import urllib.request
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            
            client = job / 'fake-client.py'
            client.write_text(
                "import json,sys,time\n"
                "from pathlib import Path\n"
                "job=Path(sys.argv[1])\n"
                "(job/'client-ready.json').write_text('{}')\n"
                "deadline=time.monotonic()+10\n"
                "while not (job/'client-start.json').exists():\n"
                "    if time.monotonic()>deadline: raise SystemExit('no start receipt')\n"
                "    time.sleep(0.01)\n"
                "start=json.loads((job/'client-start.json').read_text())\n"
                "assert start['served_model']=='Qwen3-8B', start\n"
                "assert start['base'].startswith('http://'), start\n"
                "(job/'client-done.json').write_text(json.dumps({'pass_':True,'closed_loops':['B16 x5']}))\n")
            cfg = dict(python=sys.executable, corpus='bench/corpora/qwen3-8b-closed.jsonl',
                       closed_shapes=[['128/128', 16]], closed_repeats=5,
                       reference_corpus='bench/corpora/qwen3-8b-closed.jsonl',
                       ready_timeout_s=10,
                       scene=dict(model='Qwen3-0.6B', closed_model='qwen3-8b-half',
                                  model_names={'qwen3-8b-half': 'Qwen3-8B'}))
            with perf._batch_client(job, cfg, 'closed.log', client=client) as child:
                result = perf.closed_loop(job, {}, cfg, _Guest(job), {'qwen3-8b-half': 2},
                                          'http://guest:8000', child)
            self.assertTrue(result['pass_'])
            written = json.loads((job / 'job.json').read_text())
            self.assertEqual(written['open_rates'], [])
            self.assertEqual(written['open_shapes'], [])
            self.assertEqual(written['reference_corpus'], 'bench/corpora/qwen3-8b-closed.jsonl')
            self.assertEqual(written['http_endpoint'], '/generate/2')
            self.assertEqual(written['model'], 'Qwen3-8B')
            self.assertTrue((job / 'client-start.json').exists())
            self.assertTrue((job / 'closed.json').exists())

    def test_a_failing_closed_child_ends_and_a_stale_result_cannot_pass_it(self):
        # a lane Turn90: the Popen child outlived a readiness or guest exception, and a client-done.json left
        # by an earlier attempt let a child that exited nonzero look successful. Both are closed here: the
        # child runs inside client_group (which stops the group in a finally), the result file is cleared
        # first, and a nonzero exit raises.
        import eval.perf as perf
        import urllib.request
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            
            # The old attempt's success, which must not decide this one.
            (job / 'client-done.json').write_text(json.dumps({'pass_': True}))
            client = job / 'failing-client.py'
            _stub_client(client, "raise SystemExit(3)\n")
            cfg = dict(python=sys.executable, corpus='bench/corpora/qwen3-8b-closed.jsonl',
                       closed_shapes=[['128/128', 16]], closed_repeats=5, ready_timeout_s=10,
                       scene=dict(model='Qwen3-0.6B', closed_model='qwen3-8b-half'))
            with perf._batch_client(job, cfg, 'closed.log', client=client) as child:
                with self.assertRaisesRegex(RuntimeError, 'Benchmark client exited3'):
                    perf.closed_loop(job, {}, cfg, _Guest(job), {'qwen3-8b-half': 2},
                                     'http://guest:8000', child)
            self.assertFalse((job / 'client-done.json').exists(),
                             'the stale result must be cleared before the child runs')


if __name__=='__main__':unittest.main()
