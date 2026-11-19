"""Boot's actual worker-to-VM attachment boundary; no guest or GPU needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from eval import job


class BootCacheAttachment(unittest.TestCase):
    def test_boot_worker_forwards_optional_cache_without_changing_model_disks(self):
        for cache in ([], [dict(path='/declared/cache.raw',bytes=536870912)]):
            with self.subTest(cache=cache), tempfile.TemporaryDirectory() as folder:
                base=Path(folder);root=base/'run';root.mkdir()
                inputs=dict(suite='boot',boundary='fixture',mode='native-placement',gpu=True,
                    role_memory_mib=32768,owned_storage=None,writable_disks=cache,
                    build=dict(kernel=str(base/'build/arch/x86/boot/bzImage'),disk='/declared/boot.raw',
                        model_disks=[dict(path='/declared/model.raw')]))
                (root/'inputs.json').write_text(json.dumps(inputs))
                launch=MagicMock();vm=launch.return_value.__enter__.return_value
                with patch.object(job,'BASE',base), patch.object(job,'record',return_value=dict(pass_=False,guests=[])), \
                        patch('signal.signal'),patch.object(job.subprocess,'run'), \
                        patch('eval.guest.launch',launch),patch('eval.boot.run') as boot:
                    self.assertEqual(job._run(root),0)
                self.assertEqual(launch.call_args.kwargs['data_disks'],['/declared/model.raw'])
                self.assertEqual(launch.call_args.kwargs['writable_disks'],[r['path'] for r in cache])
                self.assertEqual(launch.call_args.kwargs['firmware_disk'],'/declared/boot.raw')
                self.assertEqual(boot.call_args.args[-1],vm)
                self.assertTrue(json.loads((root/'done.json').read_text())['pass_'])
