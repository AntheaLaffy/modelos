"""The actual scene adapter forwards its selected Image disks to one guest."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch
from eval import perf


class SceneModelDisks(unittest.TestCase):
    def test_scene_launch_uses_build_model_disks_or_its_explicit_override(self):
        for declared,expected in [(None,['/model/image.bin']),([],[]),([dict(path='/explicit/model.bin')],['/explicit/model.bin'])]:
            with self.subTest(declared=declared), tempfile.TemporaryDirectory() as root:
                job=Path(root);guest=job/'guest';guest.mkdir()
                (guest/'eval-boot.log').write_text('SERVE_READY port=8000\n')
                inputs=dict(build=dict(disk='/boot/image.raw',required_memory_mib=32768,
                    model_disks=[dict(path='/model/image.bin')]))
                cfg=dict(scene=dict(model='Qwen3-0.6B'),ready_timeout_s=1)
                if declared is not None:cfg['data_disks']=declared
                launch=MagicMock();vm=launch.return_value.__enter__.return_value
                vm.run_dir=guest;vm.host='guest'
                connection=MagicMock();connection.request.side_effect=RuntimeError('stop after actual VM launch')
                with patch.object(perf,'launch',launch),patch('http.client.HTTPConnection',return_value=connection):
                    with self.assertRaisesRegex(RuntimeError,'stop after actual VM launch'):
                        perf.scene(job,inputs,cfg)
                self.assertEqual(launch.call_args.kwargs['data_disks'],expected)
                self.assertEqual(launch.call_args.kwargs['timing_disk'],Path('/boot/image.raw'))
                self.assertEqual(launch.call_args.kwargs['firmware_disk'],Path('/boot/image.raw'))
                self.assertTrue(launch.call_args.kwargs['nvme'])
