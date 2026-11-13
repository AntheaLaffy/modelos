"""A ModelOS replay uses actual corpus IDs and independent Instance paths."""
from pathlib import Path
import json
import tempfile
import unittest
from serve.eval.perf import _copy_model_ids, _model_routes


class SceneCopyRoutes(unittest.TestCase):
    def test_real_four_model_corpus_maps_each_private_copy_to_its_own_route(self):
        corpus='bench/corpora/qwen4-trace-hour.jsonl'
        cases=[json.loads(line) for line in Path(corpus).read_text().splitlines() if line.strip()]
        ids=_copy_model_ids(corpus,3)
        self.assertEqual(ids,['qwen3-0.6b-copy1','qwen3-0.6b-copy2','qwen3-0.6b-copy3'])
        cfg=dict(scene=dict(model_instances=dict(zip(ids,(19,27,31)))))
        routes=_model_routes('http://guest:8000',cases,cfg)
        self.assertEqual(len(routes),4)
        self.assertEqual(routes['qwen3-0.6b-copy0']['url'],'http://guest:8000/generate')
        self.assertEqual({routes[name]['url'] for name in ids},{'http://guest:8000/generate/19','http://guest:8000/generate/27','http://guest:8000/generate/31'})
        self.assertEqual({row['model'] for row in routes.values()},set(routes))
        with self.assertRaises(ValueError):_copy_model_ids(corpus,4)

    def test_catalogue_names_are_not_assumed_to_be_copy_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus=Path(directory)/'trace.jsonl'
            corpus.write_text('\n'.join(json.dumps(dict(model_id=name)) for name in ('gamma','alpha','beta','alpha'))+'\n')
            self.assertEqual(_copy_model_ids(corpus,2),['beta','gamma'])


if __name__=='__main__':unittest.main()
