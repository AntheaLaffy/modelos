"""Original component controls use the common queue without numerical gates."""
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval import source_control
from eval.build import needs_modelos
from models.qwen3_5.head_control import head_summary, plan


class SourceControl(unittest.TestCase):
    def test_actual_guest_command_removes_the_whole_default_device(self):
        from eval import guest
        class BeforeQemu(Exception): pass
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root/'model.raw'; model.write_bytes(b'MOSNAT01')
            for no_disk in (True, False):
                with self.subTest(no_disk=no_disk), \
                     patch.object(guest, 'local_timing_copy', side_effect=Path), \
                     patch.object(guest.os, 'access', return_value=True), \
                     patch.object(guest.os, 'sched_getaffinity', return_value=set(range(24))), \
                     patch.object(guest, 'Admission') as admission, \
                     patch.object(guest.shutil, 'copyfile'), \
                     patch.object(guest.subprocess, 'run') as run, \
                     patch.object(guest.subprocess, 'Popen', side_effect=BeforeQemu) as popen:
                    run.return_value.returncode = 0
                    admission.return_value.acquire.return_value = SimpleNamespace(
                        record={}, fds=(), release=lambda: None)
                    vm = guest.Guest(['qemu-system-x86_64'], root/str(no_disk),
                        profile='cpu-only', gpu=False, timing_disk=model,
                        no_disk=no_disk, data_disks=[model])
                    with self.assertRaises(BeforeQemu): vm.start()
                    argv = popen.call_args.args[0]
                argv = argv[argv.index('qemu-system-x86_64')+1:]
                # Parse the actual Popen argv as QEMU options, not by slicing
                # the implementation: every device must have its -device key.
                options = []
                while argv:
                    key = argv.pop(0)
                    self.assertTrue(key.startswith('-'), 'orphan QEMU argument: '+key)
                    value = None if key in ('-nodefaults', '-no-reboot', '-S') else argv.pop(0)
                    options.append((key,value))
                devices = [json.loads(value) for key,value in options
                           if key=='-device' and value.startswith('{')]
                self.assertEqual([x['drive'] for x in devices],
                    ['eval-data-0'] if no_disk else ['eval-disk','eval-data-0'])
                drives = [value for key,value in options if key=='-drive' and 'if=pflash' not in value]
                self.assertEqual(len(drives), 1 if no_disk else 2)
                self.assertTrue(all('readonly=on' in value and 'format=raw' in value for value in drives))

    def test_component_only_does_not_require_modelos_build(self):
        self.assertFalse(needs_modelos('gpu', {'source_control': {}}))
        self.assertTrue(needs_modelos('gpu', {'source_control': {}, 'native_kernel': {}}))
        self.assertTrue(needs_modelos('cpu', {'source_control': {}}))

    def test_freeze_delegates_model_inputs(self):
        module = SimpleNamespace(freeze=lambda inputs, storage: dict(inputs, boundary='component'))
        with patch.object(source_control.importlib, 'import_module', return_value=module):
            frozen = source_control.freeze(dict(module='original.head', inputs={'image': '/sole/image'}), Path('/storage'))
        self.assertEqual(frozen, dict(module='original.head', inputs={'image': '/sole/image', 'boundary': 'component'}))

    def execute_receipt(self, receipt, exit_code=0):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            config = dict(module='models.qwen3_5.head_control', inputs=dict(
                data_disks=[dict(path='/sole/image', device='vda', readonly=True)]))
            class VM:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def wait(self, timeout):
                    self_timeout.append(timeout)
                    root = job/'source-control'
                    (root/'eval-boot.log').write_text('PERF_JOB_EXIT='+str(exit_code)+'\n')
                    (root/'data').mkdir()
                    (root/'data/done.json').write_text(json.dumps(receipt))
            self_timeout = []
            with patch.object(source_control.stock, 'prepare') as prepare, \
                 patch.object(source_control.stock, 'payload', return_value=['original-stock-boot']), \
                 patch.object(source_control, 'launch', return_value=VM()) as launch:
                result = source_control.execute(job, config)
                prepare.assert_called_once_with(job/'source-control')
                launch.assert_called_once_with(['original-stock-boot'], job/'source-control',
                    profile='small', no_disk=True, data_disks=['/sole/image'])
            self.assertEqual(self_timeout, [600])
            script = (job/'source-control/guest.sh').read_text()
            self.assertIn('modprobe virtio_blk', script)
            self.assertIn('LD_LIBRARY_PATH=/usr/lib', script)
            return result

    def test_numerical_difference_is_a_completed_observation(self):
        receipt = dict(complete=True, head=dict(byte_differences=256, first_byte_difference=0))
        self.assertEqual(self.execute_receipt(receipt), receipt)

    def test_failed_original_worker_is_not_a_complete_control(self):
        with self.assertRaisesRegex(RuntimeError, 'did not complete'):
            self.execute_receipt(dict(complete=True), exit_code=1)
        with self.assertRaisesRegex(RuntimeError, 'no completed receipt'):
            self.execute_receipt(dict(complete=False))

    def test_head_summary_reports_nan_and_finite_divergence(self):
        # BF16 words: 1, NaN, 3. Keep finite maxima ahead of NaNs.
        raw = struct.pack('<HHH', 0x3f80, 0x7fc0, 0x4040)
        reference = struct.pack('<HHH', 0x4000, 0x7fc0, 0x4040)
        result = head_summary(raw, reference)
        self.assertEqual(result['nan_count'], 1)
        self.assertEqual(result['element_differences'], 1)
        self.assertEqual(result['max_finite_abs_difference'], 1)
        self.assertEqual(result['top'], [dict(token=2, value=3), dict(token=0, value=1)])

    @unittest.skipUnless(os.environ.get('MODELOS_HEAD_OBSERVATION'), 'retained native operands not selected')
    def test_actual_image_original_cubin_abi_and_launch(self):
        from kernels.capture.recording.inventory import elf_sections, parameter_layout
        image = Path('/local-nvme/model-disks/qwen3.8-27b-nvfp4/image.bin')
        result = plan(os.environ['MODELOS_HEAD_OBSERVATION'], image)
        self.assertEqual(result['head_patch_offsets'], [128,384,640,896,1320,1664])
        self.assertEqual(result['quantizer']['grid'], [128,1,1])
        self.assertEqual(result['head']['grid'], [170,1,1])
        self.assertEqual(result['head']['block'], [384,1,1])
        self.assertEqual(result['head']['shared'], 83968)
        with image.open('rb') as stream:
            for name in ('quantizer', 'head'):
                entry = result[name]
                stream.seek(entry['module']['offset'])
                raw = stream.read(entry['module']['bytes'])
                sections, _ = elf_sections(SimpleNamespace(read_bytes=lambda: raw))
                fields = parameter_layout(sections, entry['name'])
                size = max(offset+size for _,offset,size in fields)
                self.assertEqual(len(bytes.fromhex(entry['parameters'])), size)
                if name == 'quantizer':
                    self.assertEqual([(offset,size) for _,offset,size in fields],
                        [(0,4),(4,4),(8,4),(12,4),(16,8),(24,8),(32,8),(40,8),(48,4)])
                else:
                    self.assertEqual(fields, [(0,0,2304)])


if __name__ == '__main__': unittest.main()
