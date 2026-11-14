"""A ModelOS replay uses actual corpus IDs and independent Instance paths."""
from pathlib import Path
import json
import tempfile
import unittest
from serve.eval.perf import _copy_model_ids, _model_routes, _scene_client, _source_copies
import os
import sys


class SceneCopyRoutes(unittest.TestCase):
    def test_real_four_model_corpus_maps_each_private_copy_to_its_own_route(self):
        corpus='bench/corpora/qwen4-trace-hour.jsonl'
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
        from serve.eval import perf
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
        from serve.eval import perf
        source = inspect.getsource(perf.parked_cost)
        self.assertIn("requests('parking-'+str(index)+'-wake',corpus)", source)
        self.assertIn("def parked_cost(control, requests, target, samples, job, timeout, corpus)", source)
        scene_source = inspect.getsource(perf.scene)
        self.assertIn("A parking scene needs park_corpus", scene_source)
        self.assertIn("parking['cases']", scene_source)

    def test_parking_corpus_is_small_and_complete(self):
        corpus = Path('bench/corpora/park-wake-128.jsonl')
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


if __name__=='__main__':unittest.main()
