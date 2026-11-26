"""Queue-ownership and step-boundary regressions, no model execution proof."""
from collections import deque
from types import SimpleNamespace
import unittest
from eval.bench.aegaeon_stepper import InprocBatchStepper


class Queue(deque):
    def remove_requests(self, requests):
        for request in requests:
            self.remove(request)

    def add_request(self, request):
        self.append(request)


def fixture(callback):
    requests = [SimpleNamespace(request_id=str(i), tokens=[i], kv=object()) for i in range(6)]
    scheduler = SimpleNamespace(running=requests[:2], waiting=Queue(requests[2:4]),
                                skipped_waiting=Queue(requests[4:]),
                                requests={r.request_id:r for r in requests})
    core = SimpleNamespace(batch_queue=None, scheduler=scheduler)
    client = SimpleNamespace(engine_core=core, get_output=lambda: callback(scheduler))
    return InprocBatchStepper(client), scheduler, requests


class StepperTests(unittest.TestCase):
    def test_selection_occurs_before_execution_and_retains_other_state(self):
        calls = []
        def execute(s):
            calls.append(([r.request_id for r in s.running],
                          [r.request_id for r in s.waiting],
                          [r.request_id for r in s.skipped_waiting]))
            s.running[0].tokens.append(99)
            return 'native-output'
        stepper, s, requests = fixture(execute)
        caches = [r.kv for r in requests]
        self.assertEqual(stepper.step(['1','3','5']), 'native-output')
        self.assertEqual(calls, [(['1'], ['3'], ['5'])])
        self.assertEqual(s.running, requests[:2])
        self.assertEqual(list(s.waiting), requests[2:4])
        self.assertEqual(list(s.skipped_waiting), requests[4:])
        self.assertEqual([r.kv for r in requests], caches)
        self.assertEqual(requests[0].tokens, [0])
        self.assertEqual(requests[1].tokens, [1, 99])

    def test_native_completion_and_waiting_to_running_transfer_survive(self):
        def execute(s):
            finished = s.running.pop()
            s.requests.pop(finished.request_id)
            admitted = s.waiting.popleft()
            s.running.append(admitted)
        stepper, s, requests = fixture(execute)
        stepper.step(['1','3'])
        self.assertEqual(s.running, [requests[0],requests[3]])
        self.assertEqual(list(s.waiting), [requests[2]])
        self.assertNotIn('1',s.requests)

    def test_native_preemption_stays_in_waiting_not_running(self):
        def execute(s):
            s.waiting.appendleft(s.running.pop())
        stepper, s, requests = fixture(execute)
        stepper.step(['1'])
        self.assertEqual(s.running, [requests[0]])
        self.assertEqual(list(s.waiting), requests[2:4]+[requests[1]])

    def test_exception_restores_held_queues_but_not_aborted_requests(self):
        def execute(s):
            s.requests.pop('0')
            raise RuntimeError('executor failure')
        stepper, s, requests = fixture(execute)
        with self.assertRaisesRegex(RuntimeError,'executor failure'):
            stepper.step(['1'])
        self.assertEqual(s.running,[requests[1]])
        self.assertEqual(list(s.waiting),requests[2:4])
        self.assertEqual(list(s.skipped_waiting),requests[4:])
        stepper.client.get_output=lambda:'recovered'
        self.assertEqual(stepper.step(['1']),'recovered')

    def test_stale_or_empty_batch_does_not_step_another_batch(self):
        stepper, s, requests = fixture(lambda s:self.fail('unexpected step'))
        self.assertIsNone(stepper.step([]))
        self.assertIsNone(stepper.step(['finished']))
        self.assertEqual(s.running,requests[:2])

    def test_overlapping_engine_and_nested_steps_are_rejected(self):
        stepper, s, requests = fixture(lambda s:None)
        stepper.core.batch_queue=[]
        with self.assertRaises(ValueError):InprocBatchStepper(stepper.client)
        stepper.core.batch_queue=None
        stepper.client.get_output=lambda:stepper.step(['0'])
        with self.assertRaisesRegex(RuntimeError,'already in progress'):stepper.step(['0'])
        self.assertEqual(s.running,requests[:2])

    def test_turn_stops_at_step_boundary_and_delivers_last_output(self):
        now = [0.0]
        def execute(s):
            now[0] += .6
            return 'output-'+str(now[0])
        stepper, s, requests = fixture(execute)
        outputs=list(stepper.iter_turn(['0'],1.0,clock=lambda:now[0]))
        self.assertEqual(outputs,['output-0.6','output-1.2'])
        self.assertEqual(s.running,requests[:2])

    def test_finished_turn_does_not_spin_until_deadline(self):
        calls=[]
        def execute(s):
            calls.append(1)
            s.requests.pop(s.running.pop().request_id)
            return 'last-output'
        stepper, s, requests = fixture(execute)
        self.assertEqual(list(stepper.iter_turn(['0'],10,clock=lambda:0)),['last-output'])
        self.assertEqual(calls,[1])
        self.assertEqual(s.running,[requests[1]])


if __name__ == '__main__':
    unittest.main()
