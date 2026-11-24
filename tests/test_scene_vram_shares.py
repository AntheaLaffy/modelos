"""Scene placement intent through the actual management/creation paths; no guest."""
import unittest
from eval.perf import _copy_path, _model_vram_shares


class SceneVramShares(unittest.TestCase):
    def test_existing_models_resolve_actual_instance_ids_and_keep_replies(self):
        calls = []
        def control(method, path):
            calls.append((method, path))
            if method == 'GET':
                return dict(models=[dict(id='actual-flash', instance=27), dict(id='actual-qwen', instance=9)])
            return dict(accepted=True, vram_share=int(path.rsplit('/', 1)[1]), applies='placement')
        rows = _model_vram_shares(control, {'flash': 0, 'qwen': 1 << 34}, {'flash': 'actual-flash', 'qwen': 'actual-qwen'})
        self.assertEqual(calls, [('GET', '/modelos/control/stats'), ('POST', '/modelos/control/vram-share/27/0'), ('POST', '/modelos/control/vram-share/9/17179869184')])
        self.assertEqual([(row['model'], row['instance'], row['bytes']) for row in rows], [('flash', 27, 0), ('qwen', 9, 1 << 34)])
        self.assertEqual(rows[1]['reply']['vram_share'], 1 << 34)

    def test_unconfigured_scenes_keep_the_original_controls_and_copy_paths(self):
        self.assertEqual(_model_vram_shares(lambda *_: self.fail('unexpected control'), {}, {}), [])
        self.assertEqual(_copy_path(7, 'flash', {}), '/modelos/control/copies/post/7')
        self.assertEqual(_copy_path(None, 'flash', {}), '/modelos/control/copies/post')

    def test_copy_share_is_queued_before_activation_including_explicit_zero(self):
        self.assertEqual(_copy_path(7, 'flash', {'flash': 0}), '/modelos/control/copies/post/7/latency/0')
        self.assertEqual(_copy_path(None, 'qwen-copy', {'qwen-copy': 1 << 34}), '/modelos/control/copies/post/class/latency/17179869184')
        with self.assertRaises(TypeError):
            _copy_path(7, 'flash', {'flash': 1.5})


if __name__ == '__main__':
    unittest.main()
