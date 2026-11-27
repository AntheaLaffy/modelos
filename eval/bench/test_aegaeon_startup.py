"""CPU fit arithmetic and startup ownership tests; all cost values are fixtures."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from eval.bench.aegaeon_controller import Ticket,Work
from eval.bench.aegaeon_costs import SuppliedCosts
from eval.bench.aegaeon_server import main,specification,start_service


def fixture():
    source='CPU regression fixture only, not observed device costs'
    return {'prefill':[{'model':'a','source':source,'coefficients':{'constant':1,'prompt_tokens':2}}],
            'decode':[{'model':'a','source':source,'coefficients':{'constant':1,'requests':2,'context_tokens':3}}],
            'transition':[{'kind':kind,'from_model':prev,'to_model':'a','source':source,
                 'coefficients':{'constant':4,'source_tokens':5,'target_tokens':6}}
                 for kind,prev in [('activate',None),('weights','b'),('kv','a')]]}


def ticket(rid='r',model='a',prompt=10,output=2):
    return Ticket(rid,model,'p',{},prompt,lambda f:None,output_tokens=output)


class CostsTests(unittest.TestCase):
    def test_fits_use_actual_prompt_context_batch_and_switch_features(self):
        costs=SuppliedCosts(fixture());one=ticket();work=Work('a',(one,),'decode')
        self.assertEqual(costs.prefill(one),21)
        self.assertEqual(costs.decode(work),39)
        self.assertEqual(costs.transition(None,work),76)
        self.assertEqual(costs.transition(Work('b',(ticket(model='b'),),'decode'),work),136)
        self.assertEqual(costs.transition(Work('a',(ticket(rid='old'),),'decode'),work),136)
        self.assertEqual(costs.transition(work,work),0)
        one.output_tokens+=1;self.assertEqual(costs.decode(work),42)
    def test_missing_fit_or_feature_never_falls_back_to_an_example(self):
        costs=SuppliedCosts(fixture())
        with self.assertRaises(KeyError):costs.prefill(ticket(model='missing'))
        costs.prefills['a']['coefficients'].pop('prompt_tokens')
        with self.assertRaises(ValueError):costs.prefill(ticket())
    def test_invalid_or_duplicate_coefficients_are_reported(self):
        payload=fixture();payload['prefill'].append(dict(payload['prefill'][0]))
        with self.assertRaises(ValueError):SuppliedCosts(payload)
        payload=fixture();payload['decode'][0]['coefficients']['constant']=float('nan')
        with self.assertRaises(ValueError):SuppliedCosts(payload).decode(Work('a',(ticket(),),'decode'))
        payload=fixture();payload['prefill'][0]['coefficients']={'constant':-1,'prompt_tokens':0}
        with self.assertRaises(ValueError):SuppliedCosts(payload).prefill(ticket())
    def test_explicit_zero_switch_observation_is_allowed(self):
        payload=fixture();payload['transition'][0]['coefficients']={k:0 for k in ('constant','source_tokens','target_tokens')}
        self.assertEqual(SuppliedCosts(payload).transition(None,Work('a',(ticket(),),'decode')),0)


class StartupTests(unittest.TestCase):
    def models(self):return [{'model_id':m,'config':m+'.json','log':m+'.log'} for m in ('a','b')]
    def test_startup_is_serial_parked_and_close_releases_all_owned_clients(self):
        events=[]
        def factory(config,log,timeout):
            model=config[0];events.append(('ready',model,timeout))
            return NS(initial_state={'model_id':model,'parked':True,'weights_parked':True},
                      close=lambda:events.append(('close',model)))
        service=start_service({'rpc_timeout_seconds':33,'deadline_seconds':.1},self.models(),SuppliedCosts(fixture()),factory)
        service.close()
        self.assertEqual(events,[('ready','a',33),('ready','b',33),('close','a'),('close','b')])
    def test_second_load_failure_closes_first_without_masking_load_error(self):
        closed=[]
        def factory(config,log,timeout):
            if config=='b.json':raise RuntimeError('load failed')
            def close():closed.append('a');raise RuntimeError('close failed')
            return NS(initial_state={'model_id':'a','parked':True,'weights_parked':True},close=close)
        with self.assertRaisesRegex(RuntimeError,'load failed'):
            start_service({'rpc_timeout_seconds':33,'deadline_seconds':.1},self.models(),SuppliedCosts(fixture()),factory)
        self.assertEqual(closed,['a'])
    def test_bad_park_ack_closes_the_bad_worker_and_does_not_load_next(self):
        closed=[];started=[]
        def factory(config,log,timeout):
            started.append(config)
            return NS(initial_state={'model_id':'a','parked':True,'weights_parked':False},close=lambda:closed.append('a'))
        with self.assertRaisesRegex(RuntimeError,'parked startup'):
            start_service({'rpc_timeout_seconds':33,'deadline_seconds':.1},self.models(),SuppliedCosts(fixture()),factory)
        self.assertEqual(started,['a.json']);self.assertEqual(closed,['a'])
    def test_dry_reads_relative_inputs_without_constructing_service(self):
        with TemporaryDirectory() as raw:
            root=Path(raw)
            (root/'model.json').write_text(json.dumps({'model_id':'a','engine_args':{'model':'/declared/model','max_model_len':8192}}))
            (root/'costs.json').write_text(json.dumps(fixture()))
            config={'models':[{'config':'model.json','log':'model.log'}],'costs':'costs.json',
                    'rpc_timeout_seconds':33,'deadline_seconds':.1,'listen':{'host':'127.0.0.1','port':0}}
            path=root/'server.json';path.write_text(json.dumps(config));output=io.StringIO()
            with patch('sys.argv',['server','--config',str(path),'--dry']),patch('eval.bench.aegaeon_server.start_service') as start,contextlib.redirect_stdout(output):main()
            start.assert_not_called();value=json.loads(output.getvalue())
            self.assertFalse(value['engine_constructed'] or value['gpu_started'])
            self.assertIn('fixture only',value['cost_sources'][0])
            self.assertEqual(value['models'][0]['engine_args']['max_model_len'],8192)
            self.assertEqual(specification(path)[1][0]['config'],root/'model.json')


if __name__=='__main__':unittest.main()
