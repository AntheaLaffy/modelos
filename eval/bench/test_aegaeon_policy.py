"""Policy correctness regressions, not synthetic serving measurements."""
import math
import unittest
from eval.bench.aegaeon_policy import DecodeCost, GroupedPrefill, decoding_round


class AegaeonPolicyTests(unittest.TestCase):
    def test_consumption_does_not_reopen_an_old_group(self):
        q = GroupedPrefill(1, lambda i, groups: len(groups))
        requests = [object() for _ in range(9)]
        for r in requests[:7]:
            q.add('a', r)
        other = object()
        q.add('b', other)
        self.assertIs(q.pop(0), requests[0])
        q.add('a', requests[7])
        q.add('a', requests[8])
        self.assertEqual([g.model for g in q.queues[0]], ['a', 'b', 'a'])
        self.assertEqual([g.admitted for g in q.queues[0]], [8, 1, 1])
        self.assertEqual([q.pop(0) for _ in range(9)], requests[1:8]+[other, requests[8]])

    def test_existing_group_precedes_a_less_loaded_queue(self):
        load = [0, 1]
        q = GroupedPrefill(2, lambda i, groups: load[i])
        a, b = object(), object()
        self.assertEqual(q.add('m', a), 0)
        load[:] = [100, 0]
        self.assertEqual(q.add('m', b), 0)
        self.assertEqual(q.add('other', object()), 1)
        self.assertIs(q.pop(0), a)
        self.assertIs(q.pop(0), b)

    def test_paper_arithmetic_example(self):
        # Published example, not local GPU timings; QMAX=3 in that example.
        turns = decoding_round([DecodeCost(i, str(i), .025) for i in range(3)], .1, 3, 3)
        for turn in turns:
            self.assertAlmostEqual(turn.quota_seconds, 3)

    def test_grouping_preserves_batch_identity_and_relative_order(self):
        batches = [object() for _ in range(4)]
        costs = [DecodeCost(b, m, t) for b, m, t in
                 zip(batches, ['a', 'b', 'a', 'c'], [.01, .02, .03, .04])]
        turns = decoding_round(costs, .1, .7)
        self.assertEqual([t.batch for t in turns], [batches[i] for i in [0, 2, 1, 3]])
        quotas = {id(t.batch): t.quota_seconds for t in turns}
        # Every batch gets the same n_i*q_i; no dropped/duplicated batch.
        windows = [quotas[id(c.batch)]*.1/c.step_seconds for c in costs]
        self.assertLess(max(windows)-min(windows), 1e-12)
        self.assertLessEqual(max(t.quota_seconds for t in turns), 4)

    def test_alpha_floor_and_extreme_load_remain_finite(self):
        floor = decoding_round([DecodeCost('a', 'a', .001)], 1, .01)
        self.assertAlmostEqual(floor[0].quota_seconds, .01*.001/(.5-.001))
        turns = decoding_round([DecodeCost(i, str(i), 1e100) for i in range(2)], 1, 1)
        self.assertTrue(all(math.isfinite(t.quota_seconds) for t in turns))
        self.assertEqual([t.quota_seconds for t in turns], [4, 4])

    def test_missing_costs_are_not_replaced_with_profile_defaults(self):
        for cost in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                decoding_round([DecodeCost('x', 'x', .01)], .1, cost)
        self.assertEqual(decoding_round([], .1, 0), ())


if __name__ == '__main__':
    unittest.main()
