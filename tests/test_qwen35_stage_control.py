"""Actual-position selection and original-QMD decoding for component evidence."""
import struct
import unittest

from models.qwen3_5.stage_control import bf16_difference, launch_description, row_view
from tests.support.gpu_observation import stage_views


class StageControl(unittest.TestCase):
    def test_diagnostic_image_is_not_reused_by_normal_build_or_reverse(self):
        import contextlib, io, json, runpy, sys, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from eval.build import metadata
        from tools.paths import paths
        class NeedsBuild(Exception): pass
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); inputs=root/'inputs.json';inputs.write_text('{}')
            output=root/'kernel';output.write_bytes(b'original')
            for before,requested in [(True,False),(False,True),(True,True)]:
                (root/'build-done.json').write_text(json.dumps(dict(pass_=True,reuse_state={'same':True},
                    reuse_outputs=[metadata(output)],runtime=dict(debug_info=True,observe_stages=before))))
                argv=['tools/build.py','--out',str(root),'--inputs',str(inputs),
                      '--observe-stages' if requested else '--debug-info']
                with self.subTest(before=before,requested=requested), \
                     patch.object(sys,'argv',argv),patch('os.sched_setaffinity'), \
                     patch('tools.paths.paths',dict(paths,build=root,sources=root/'sources')), \
                     patch('eval.build.state',return_value={'same':True}), \
                     patch('tools.paths.build_locks',side_effect=NeedsBuild),contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit if before==requested else NeedsBuild):
                        runpy.run_module('tools.build',run_name='__main__')

    def test_native_stage_prefix_has_exact_tail_extents_and_layer_identity(self):
        views = stage_views(0x100000, layers=64, hidden=5120, intermediate=17408, packed=16384, gates=96, value=6144)
        self.assertEqual(len(views),137)
        self.assertEqual(views[4]['bytes'],32768)
        self.assertEqual(views[5]['bytes'],192)
        self.assertEqual(views[-1]['source_name'],'model.layers.63.residual')
        end = 0x100000
        for view in views:
            self.assertGreaterEqual(view['address'],end)
            self.assertEqual(view['address']%256,0)
            end = view['address']+view['bytes']

    def test_actual_position_uses_saved_tail_not_nominal_prefill_length(self):
        capture = dict(rows=125, tensors=[dict(name='hidden', dtype='torch.bfloat16',
            token_axis=0, token_start=123, saved_shape=[2,5120], file='capture-0/0000.bin')])
        view = row_view(capture, 'hidden', 124)
        self.assertEqual((view['offset'], view['bytes']), (10240,10240))
        with self.assertRaisesRegex(ValueError, 'outside saved'):
            row_view(capture, 'hidden', 127)
        capture['tensors'][0]['token_axis'] = None
        with self.assertRaisesRegex(ValueError, 'dense BF16'):
            row_view(capture, 'hidden', 124)

    def test_launch_retains_original_scalar_bank_and_grid_resources(self):
        bits = 0
        for hi,lo,value in [(1279,1248,512), (1295,1280,1), (1327,1312,1),
                (1103,1088,256), (1119,1104,1), (1127,1120,1), (1162,1152,12)]:
            bits |= value << lo
        descriptors = b'\0'*256+bits.to_bytes(384,'little')
        entry = dict(name='original', resources=dict(shared_section_bytes=512))
        raw = struct.pack('<II',125,5120)
        call = launch_description(entry, dict(qmd=0x1100, parameters=raw),
            descriptors, 0x1000, dict(layout=dict(programs=[dict(entry='original',offset=4096,bytes=8192)])))
        self.assertEqual(call['parameters'],raw.hex())
        self.assertEqual((call['grid'],call['block'],call['shared']),([512,1,1],[256,1,1],1024))
        self.assertEqual(call['module'],dict(offset=4096,bytes=8192))

    def test_finite_and_nonfinite_differences_are_numbers(self):
        observed = struct.pack('<3H',0x3f80,0x7fc0,0x4040)  # 1, NaN, 3
        original = struct.pack('<3H',0x4000,0x7fc0,0x4040)  # 2, NaN, 3
        result = bf16_difference(observed,original)
        self.assertEqual(result['nonfinite'],1)
        self.assertEqual(result['element_differences'],2)
        self.assertEqual(result['max_finite_abs'],1)
        self.assertEqual(result['mean_finite_abs'],0.5)
        self.assertNotIn('pass_',result)


if __name__ == '__main__': unittest.main()
