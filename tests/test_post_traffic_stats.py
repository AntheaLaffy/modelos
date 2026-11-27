"""The stats read after a scene's traffic is a diagnostic; no guest."""
import unittest
from eval.perf import _post_traffic_stats


class PostTrafficStats(unittest.TestCase):
    def test_both_reads_return_their_replies(self):
        calls = []
        def control(method, path):
            calls.append((method, path))
            return {'path': path}
        stats, management, error = _post_traffic_stats(control)
        self.assertEqual(calls, [('GET', '/modelos_stats'), ('GET', '/modelos/control/stats')])
        self.assertEqual((stats['path'], management['path'], error),
                         ('/modelos_stats', '/modelos/control/stats', None))

    def test_a_timed_out_read_is_recorded_and_the_stats_are_empty(self):
        # RQ1 count-6, count-8 and count-4-fixed on 11-27 lost every measured
        # request to this read: GET /modelos_stats timed out after the traffic
        # and the whole scene raised.
        def control(method, path):
            raise RuntimeError("Scene control GET %s failed: TimeoutError('timed out')" % path)
        stats, management, error = _post_traffic_stats(control)
        self.assertEqual((stats, management), ({}, {}))
        self.assertIn('timed out', error)


if __name__ == '__main__':
    unittest.main()
