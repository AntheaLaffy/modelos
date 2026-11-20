"""Trace selection keeps original arrivals, identities and paired LLM lengths."""
import json
from pathlib import Path
import unittest
from eval.traces.headline import select


class HeadlineTrace(unittest.TestCase):
    def test_scene_resolves_three_original_sources_and_routes_all_six_trace_ids(self):
        from eval.perf import _model_routes,_source_copies
        cfg=json.loads(Path('eval/bench/experiments/headline/headline-azure6-modelos.json').read_text())
        cases=[json.loads(line)for line in Path('eval/bench/corpora/headline-azure6.jsonl').read_text().splitlines()]
        def control(method,path):
            self.assertEqual((method,path),('GET','/modelos/control/native-images'))
            return dict(native_sources=[dict(source=9,device=1),dict(source=14,device=2),dict(source=27,device=4)])
        copies=_source_copies(control,cfg['scene']['source_copies'],None)
        self.assertEqual([source for source,model,row in copies],[9,14,27])
        cfg['scene']['model_instances'].update({model:instance for instance,(source,model,row)in enumerate(copies,4)})
        routes=_model_routes('http://guest:8000',cases,cfg)
        self.assertEqual(len(routes),6)
        self.assertEqual({route['url']for route in routes.values()},
                         {'http://guest:8000/generate/'+str(i)for i in range(1,7)})
        self.assertEqual({row['model_id']for row in cases},set(routes))
        self.assertTrue(all(routes[row['model_id']]['model']==row['image_name']for row in cases))
        self.assertTrue(all('input_ids'not in row and row['references']=={}for row in cases))

    def test_busiest_hour_keeps_ties_gaps_and_original_pairs(self):
        functions=[dict(source_row=str(i),app='app',func=str(i),end_timestamp=str(t+2),duration='2')
                   for i,t in enumerate([0,3601,3601,3611,7200])]
        lengths=[dict(ContextTokens=str(n),GeneratedTokens=str(o))
                 for n,o in [(0,3),(8192,1),(17,23),(29,31),(37,41),(43,47)]]
        rows,meta=select(functions,lengths,2)
        self.assertEqual(meta['selected_hour'],1)
        self.assertEqual([r['source_row']for r in rows],[1,2,3])
        self.assertEqual([r['arrival_ns']for r in rows],[0,0,10_000_000_000])
        self.assertEqual([(r['input_tokens'],r['output_tokens'])for r in rows],[(17,23),(29,31),(37,41)])
        self.assertEqual([r['length_source_row']for r in rows],[2,3,4])
        self.assertEqual([r['source_function_id']for r in rows],['app:1','app:2','app:3'])
        self.assertTrue(all(r['references']=={}for r in rows))
        self.assertEqual([r['image_name']for r in rows],['Qwen3-8B','Qwen3.8-Flash-Next','Qwen3-0.6B'])

    def test_selection_and_binding_ignore_input_order(self):
        functions=[dict(source_row=str(i),app='app',func=str(i),end_timestamp=str(t),duration='0')
                   for i,t in enumerate([1,2,3601,3602])]
        lengths=[dict(ContextTokens='11',GeneratedTokens='13')]*4
        rows,meta=select(functions,lengths,2)
        reverse,other=select(list(reversed(functions)),lengths,2)
        self.assertEqual(rows,reverse);self.assertEqual(meta,other)
        self.assertEqual(meta['selected_hour'],0)

    def test_insufficient_pairs_are_refused_without_shortening_trace(self):
        functions=[dict(source_row=str(i),app='app',func=str(i),end_timestamp=str(i),duration='0')for i in range(2)]
        with self.assertRaises(ValueError):select(functions,[dict(ContextTokens='1',GeneratedTokens='2')],2)
