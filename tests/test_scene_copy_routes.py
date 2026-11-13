"""A ModelOS replay uses actual corpus IDs and independent Instance paths."""
from pathlib import Path
import json
import tempfile
import unittest
from serve.eval.perf import _copy_model_ids, _model_routes, _scene_client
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


if __name__=='__main__':unittest.main()
