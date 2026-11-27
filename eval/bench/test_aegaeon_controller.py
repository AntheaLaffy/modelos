"""Lifecycle/control regressions with explicit CPU callbacks, not a simulator."""
import unittest
from eval.bench.aegaeon_controller import Costs, SingleGPUController


class CPUClient:
    def __init__(self, model, capacity=2, turn_steps=1):
        self.model=model;self.capacity=capacity;self.turn_steps=turn_steps
        self.events=[];self.requests={};self.awake=False;self.closed=False;self.between=None
    def call(self, op, **data):
        self.events.append((op,data))
        if op=='wake':self.awake=True
        elif op=='park':self.awake=False
        elif op=='add':
            assert self.awake
            self.requests[data['request_id']]=dict(data,emitted=0)
            return 'native-'+data['request_id']
        elif op=='batch_fits':return len(data['request_ids'])<=self.capacity
        elif op=='step':
            assert self.awake
            frames=[]
            for request_id in data['request_ids']:
                if request_id not in self.requests:continue
                req=self.requests[request_id];req['emitted']+=1
                finished=req['emitted']>=req['params']['max_tokens']
                frames.append({'request_id':request_id,'finished':finished,
                               'outputs':[{'text':request_id,'token_ids':[req['emitted']]}]})
                if finished:self.requests.pop(request_id)
            return frames
        elif op=='abort':
            for rid in data['request_ids']:self.requests.pop(rid,None)
        else:raise ValueError(op)
    def turn(self, ids, quota):
        # One or two controlled fixture steps, no elapsed-time model/simulation.
        self.events.append(('turn',{'request_ids':tuple(ids),'quota':quota}))
        for i in range(self.turn_steps):
            yield self.call('step',request_ids=list(ids))
            if i==0 and self.between:
                callback,self.between=self.between,None;callback()
    def close(self):self.closed=True


def costs(always_switch=False):
    return Costs(prefill=lambda ticket:ticket.prompt_tokens,
                 decode=lambda work:.01*len(work.tickets),
                 transition=lambda a,b:(.1 if always_switch or a is None or
                                         (a.model,set(a.request_ids))!=(b.model,set(b.request_ids)) else 0))


class ControllerTests(unittest.TestCase):
    def test_one_prefill_then_zero_cost_native_step_finishes_without_fake_quota(self):
        client=CPUClient('a');sink=[]
        c=Costs(lambda t:1,lambda w:self.fail('zero-overhead path needs no invented decode cost'),lambda a,b:0)
        rt=SingleGPUController({'a':client},c,.1)
        prompt='raw\u2028prompt'
        rt.submit('r','a',prompt,{'max_tokens':2},3,sink.append)
        self.assertTrue(rt.tick());self.assertFalse(rt.has_work())
        self.assertEqual([f['outputs'][0]['token_ids'] for f in sink],[[1],[2]])
        self.assertFalse(any(op=='turn' for op,data in client.events))
        added=next(data for op,data in client.events if op=='add')
        self.assertIs(added['prompt'],prompt);self.assertEqual(added['params'],{'max_tokens':2})

    def test_grouped_prefill_order_and_model_switch_use_correct_modes(self):
        a,b=CPUClient('a'),CPUClient('b');rt=SingleGPUController({'a':a,'b':b},costs(),.1)
        for rid,model in [('a1','a'),('b1','b'),('a2','a')]:rt.submit(rid,model,rid,{'max_tokens':4},1,lambda f:None)
        for _ in range(3):self.assertTrue(rt.run_prefill_one())
        self.assertEqual([d['request_id'] for op,d in a.events if op=='add'],['a1','a2'])
        self.assertIn(('park',{'sleep_weights':False}),a.events)
        self.assertIn(('park',{'sleep_weights':True}),a.events)
        self.assertEqual(len(rt.batches),2)
        self.assertEqual([t.request_id for t in rt.batches[0].tickets],['a1','a2'])
        rt.run_decode_round()
        self.assertTrue(all(0<d['quota']<=4 for cli in (a,b) for op,d in cli.events if op=='turn'))

    def test_kv_capacity_splits_batches_without_dropping_singletons(self):
        client=CPUClient('a',capacity=1);sink=[];rt=SingleGPUController({'a':client},costs(),.1)
        for rid in ['r1','r2']:rt.submit(rid,'a',rid,{'max_tokens':3},1,sink.append);rt.run_prefill_one()
        self.assertEqual(len(rt.batches),2)
        while rt.has_work():rt.tick()
        self.assertEqual({f['request_id'] for f in sink if f['finished']},{'r1','r2'})
        self.assertFalse(any(op=='park' and d['sleep_weights'] for op,d in client.events))

    def test_cancel_before_admission_never_adds_a_native_request(self):
        client=CPUClient('a');sink=[];rt=SingleGPUController({'a':client},costs(),.1)
        rt.submit('r','a','p',{'max_tokens':3},1,sink.append)
        self.assertTrue(rt.cancel('r'));self.assertFalse(rt.cancel('r'))
        rt.tick();self.assertFalse(rt.has_work());self.assertFalse(client.events);self.assertFalse(sink)

    def test_cancel_during_turn_suppresses_late_outputs_and_aborts_between_commands(self):
        client=CPUClient('a',turn_steps=2);sink=[];rt=SingleGPUController({'a':client},costs(True),.1)
        rt.submit('r','a','p',{'max_tokens':10},1,sink.append);rt.run_prefill_one()
        client.between=lambda:rt.cancel('r');rt.run_decode_round();rt.tick()
        self.assertEqual([f['outputs'][0]['token_ids'] for f in sink],[[1],[2]])
        self.assertIn(('abort',{'request_ids':['r']}),client.events);self.assertFalse(rt.has_work())

    def test_new_arrival_during_round_stays_in_prefill_until_next_selection(self):
        client=CPUClient('a');rt=SingleGPUController({'a':client},costs(True),.1)
        rt.submit('r','a','p',{'max_tokens':5},1,lambda f:None);rt.run_prefill_one()
        client.between=lambda:rt.submit('new','a','n',{'max_tokens':2},1,lambda f:None)
        rt.run_decode_round()
        self.assertEqual([d['request_id'] for op,d in client.events if op=='add'],['r'])
        rt.run_prefill_one()
        self.assertEqual([d['request_id'] for op,d in client.events if op=='add'],['r','new'])

    def test_invalid_transition_observation_is_not_replaced_by_a_default(self):
        client=CPUClient('a');rt=SingleGPUController({'a':client},costs(),.1)
        rt.submit('r','a','p',{'max_tokens':3},1,lambda f:None);rt.run_prefill_one()
        rt.costs=Costs(lambda t:1,lambda w:.1,lambda a,b:float('nan'))
        with self.assertRaises(ValueError):rt.run_decode_round()

    def test_close_releases_every_worker_even_after_one_close_error(self):
        a,b=CPUClient('a'),CPUClient('b');rt=SingleGPUController({'a':a,'b':b},costs(),.1)
        rt.submit('r','a','p',{'max_tokens':3},1,lambda f:None)
        def fail():a.closed=True;raise RuntimeError('close failed')
        a.close=fail
        with self.assertRaisesRegex(RuntimeError,'close failed'):rt.close()
        self.assertTrue(a.closed and b.closed);self.assertFalse(rt.has_work())


if __name__ == '__main__':unittest.main()
