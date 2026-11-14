"""Actual functional-guest submission/launch consume declared immutable model disks."""
from pathlib import Path
from unittest.mock import patch
import json
import subprocess
import tempfile
import textwrap
import unittest


class ExternalModelGuest(unittest.TestCase):
    def test_actual_nonperf_submission_block_freezes_model_disks(self):
        from eval.artifacts import freeze_perf, snapshot_file
        source=Path('eval/job.py').read_text()
        begin=source.index('        if system_image and suite != "perf":')
        end=source.index('        if suite == "perf":',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model=root/'model';model.write_bytes(b'MOSNAT01'+bytes(504))
            storage=root/'storage';storage.mkdir();job=root/'job';job.mkdir()
            # The block under test calls snapshot_file, so the exec context must provide the module-level
            # names it uses, not just the ones the test happens to know about.
            context=dict(system_image=True,suite='gpu',build=dict(model_disk=dict(
                device='vda',path=str(model),bytes=512)),inputs={},owned_storage=storage,
                job=job,freeze_perf=freeze_perf,snapshot_file=snapshot_file,workload=None,Path=Path,
                dict=dict,str=str,index=0)
            exec(textwrap.dedent(source[begin:end]),context)
            self.assertEqual(context['inputs']['data_disks'],[dict(path=str(model),model_image=True)])
            self.assertEqual(model.read_bytes()[:8],b'MOSNAT01')
            self.assertEqual(list(storage.iterdir()),[])

    def test_actual_functional_guest_launch_receives_frozen_disks(self):
        from eval import job
        class StopBeforeGuest(Exception):pass
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'modelos';model=root/'model';model.write_bytes(b'MOSNAT01')
            (root/'inputs.json').write_text(json.dumps(dict(suite='gpu',build=dict(
                disk=str(root/'boot'),required_memory_mib=32768),data_disks=[dict(path=str(model))])))
            with patch.object(job,'Oracle',return_value=object()),patch.object(job,'launch',side_effect=StopBeforeGuest) as launch:
                # guest records this controlled pre-launch exception and never
                # starts QEMU. We assert the actual launch boundary, not text.
                result=job.guest(run,'modelos')
            self.assertEqual(launch.call_args.kwargs['data_disks'],[str(model)])
            self.assertEqual(launch.call_args.kwargs['timing_disk'],root/'boot')
            self.assertFalse(result['pass_'])


if __name__=='__main__':unittest.main()
