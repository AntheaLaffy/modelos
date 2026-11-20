"""Original request runner inside the one optional debugger observation."""
from pathlib import Path
import unittest
from unittest.mock import patch
from eval import observe_logits


class ObservedRequest(unittest.TestCase):
    def run_observed(self, selected, result, *, observed=True):
        events=[]
        class Observation:
            def __init__(self,vm,job,config,deadline):
                events.append(('construct',vm,job,config,deadline))
                self.receipt=dict(observed=observed)
            def __enter__(self):events.append('armed');return self
            def __exit__(self,*error):events.append('closed');self.receipt['closed']=True
        vm=object();job=Path('/not-created');config=dict(step=2,boundary='diagnostic')
        def request(*arguments):
            self.assertEqual(arguments,(vm,job,selected,17))
            self.assertEqual(events[-1],'armed')
            events.append('request')
            return result
        with patch.object(observe_logits,'Observation',Observation),patch('eval.native_request.run',side_effect=request) as runner:
            actual,receipt=observe_logits.run_request(vm,job,selected,config,17)
        self.assertIs(actual,result)
        self.assertEqual(runner.call_count,1)
        self.assertEqual(events[-2:],['request','closed'])
        self.assertTrue(receipt['closed'])
        return receipt

    def test_b1_keeps_its_actual_client_prefix_observation(self):
        case=dict(case_id='one',output_ids=[7,8,9])
        result=dict(output_ids=[7,8,10],pass_=True)
        receipt=self.run_observed(dict(case=case,cases=[case],request_count=1),result)
        self.assertTrue(receipt['history_matches_reference'])
        self.assertEqual(receipt['output_token_at_step'],10)
        self.assertNotIn('client_histories',receipt)

    def test_cohort_is_observed_without_inventing_a_program_row_from_client_order(self):
        cases=[dict(case_id='same',output_ids=[7,8,9]),dict(case_id='other',output_ids=[1,2,3])]
        result=dict(requests=[dict(case_id='same',output_ids=[7,8,10]),dict(case_id='other',output_ids=[1,4,5])],pass_=True)
        receipt=self.run_observed(dict(case=cases[0],cases=cases,request_count=2),result)
        self.assertIsNone(receipt['history_matches_reference'])
        self.assertIsNone(receipt['output_token_at_step'])
        self.assertEqual([(r['client_index'],r['case_id'],r['history_matches_reference'],r['output_token_at_step']) for r in receipt['client_histories']],[(0,'same',True,10),(1,'other',False,5)])
        self.assertNotIn('stage_row',receipt)
        self.assertNotIn('batch',receipt)
        self.assertTrue(result['pass_'],'differences remain observations')

    def test_unavailable_debugger_and_reference_do_not_hide_an_incomplete_client(self):
        case=dict(case_id='functional')
        result=dict(requests=[dict(output_ids=[7]),dict(output_ids=[])],pass_=False,complete=False)
        receipt=self.run_observed(dict(case=case,cases=[case,case],request_count=2),result,observed=False)
        self.assertFalse(receipt['observed'])
        self.assertFalse(result['complete'])
        self.assertEqual([r['history_matches_reference'] for r in receipt['client_histories']],[None,None])
        self.assertEqual([r['output_token_at_step'] for r in receipt['client_histories']],[None,None])


if __name__=='__main__':unittest.main()
