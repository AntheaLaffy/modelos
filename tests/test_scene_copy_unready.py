"""A scene copy that is not Ready by the readiness deadline is a model whose requests miss."""
import unittest
from unittest.mock import patch
from eval.perf import _keep_unready, _model_routes, _wait_copy


class SceneCopyUnready(unittest.TestCase):
    def test_a_ready_copy_returns_its_reply(self):
        replies = iter([dict(operation=7, state='loading', instance=10),
                        dict(operation=7, state='ready', instance=10)])
        with patch('eval.perf.time.monotonic', return_value=100), patch('eval.perf.time.sleep'):
            op = _wait_copy(lambda method, path: next(replies), dict(operation=7, state='queued', instance=0), 900)
        self.assertEqual((op['state'], op['instance']), ('ready', 10))

    def test_the_deadline_returns_the_last_loading_reply(self):
        def control(method, path):
            self.assertEqual((method, path), ('GET', '/modelos/control/loads/7'))
            return dict(operation=7, state='loading', status=0, instance=10)
        with patch('eval.perf.time.monotonic', side_effect=[100, 100.5, 1001]), patch('eval.perf.time.sleep'):
            op = _wait_copy(control, dict(operation=7, state='queued', instance=0), 900)
        self.assertEqual((op['state'], op['instance']), ('loading', 10))

    def test_a_refused_post_is_returned_without_polling(self):
        def control(method, path):
            raise AssertionError('a refused post has no operation to poll')
        op = _wait_copy(control, dict(accepted=False, state='failed', status=3), 900)
        self.assertEqual((op['state'], op['status']), ('failed', 3))

    def test_an_unready_copy_keeps_its_own_instance(self):
        cfg = dict(scene={})
        instance_of, unready = {}, []
        _keep_unready(cfg, instance_of, unready, 'rq1-m09', dict(operation=7, state='loading', status=0, instance=10))
        self.assertEqual(instance_of, {'rq1-m09': 10})
        self.assertEqual(unready, [dict(model='rq1-m09', operation=7, state='loading', status=0, instance=10)])
        self.assertNotIn('unregistered_models', cfg['scene'])

    def test_a_copy_without_an_instance_is_never_routed_to_another_model(self):
        cfg = dict(scene=dict(model_names={'rq1-m02': 'Qwen3-8B', 'rq1-m09': 'Qwen3-8B', 'rq1-m10': 'Qwen3-0.6B'}))
        instance_of, unready = {}, []
        for model in ('rq1-m09', 'rq1-m10'):
            _keep_unready(cfg, instance_of, unready, model, dict(operation=8, state='queued', status=0, instance=0))
        self.assertEqual(instance_of, {})
        cfg['scene']['model_instances'] = {'rq1-m02': 2}
        cases = [dict(model_id=model) for model in ('rq1-m02', 'rq1-m09', 'rq1-m10')]
        served = [dict(id='Qwen3-8B', instance=2), dict(id='Qwen3-0.6B', instance=1)]
        routes = _model_routes('http://guest:8000', cases, cfg, served)
        self.assertEqual(routes['rq1-m02'], dict(url='http://guest:8000/generate/2', model='Qwen3-8B'))
        self.assertEqual(routes['rq1-m09'], dict(url='http://guest:8000/generate/unregistered-1', model='Qwen3-8B'))
        self.assertEqual(routes['rq1-m10'], dict(url='http://guest:8000/generate/unregistered-2', model='Qwen3-0.6B'))


if __name__ == '__main__':
    unittest.main()
