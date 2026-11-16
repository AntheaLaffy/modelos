"""Read-only selected Image rebind and directory-policy checks. No GPU work."""
import copy
import json
from pathlib import Path
import unittest
from kernels.capture.image import native_descriptor, native_image, rebind


class NativeRebind(unittest.TestCase):
    image = Path('/workspaces/modelos/assets/qwen3-8b-native-image-runtime-v3-r1')
    programs = Path('/workspaces/core/mtp-build/capture/qwen-native-8b/programs')

    def setUp(self):
        if not (self.image/'image.json').exists() or not (self.programs/'programs.json').exists():
            self.skipTest('selected original Image/compiled Program inputs absent')

    def test_plan_retains_learned_intervals_reference_and_single_body(self):
        old = json.loads((self.image/'image.json').read_text())
        disk = self.image/old['payload']['file']
        before = disk.stat()
        target, receipt = rebind.plan(self.image, self.programs, 8)
        self.assertEqual(old['numerical'], target['numerical'])
        self.assertEqual(old['catalog'], target['catalog'])
        self.assertEqual(old['serving'], target['serving'])
        tensors = lambda m: [t for t in m['layout']['tensors'] if t['name'] != 'rotary.cos_sin']
        self.assertEqual(tensors(old), tensors(target))
        self.assertEqual(receipt['rewrite_from'], old['layout']['weights_offset']+old['layout']['weights_bytes'])
        after = disk.stat()
        self.assertEqual((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns),
                         (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns))

    def test_runtime_policy_directory_does_not_relabel_reference_record(self):
        target, _ = rebind.plan(self.image, self.programs, 8)
        original = copy.deepcopy(target['numerical'])
        raw = native_descriptor.encode(target)
        values = native_descriptor.HEADER.unpack_from(raw)
        fields = dict(zip(native_descriptor.FIELDS,values[5:]))
        self.assertEqual((fields['family'],fields['attention_backend'],fields['attention_maximum']),(0,1,8))
        page, _, _ = native_descriptor.publication(target,native_image.transport_header(target))
        header = native_image.HEADER.unpack_from(page)
        self.assertEqual(header[15:17],(1,8))
        self.assertEqual(target['numerical'],original)


class NativeRebindWriter(unittest.TestCase):
    """Inert host records exercise real file writes, never CUDA instructions."""
    def fixture(self, root):
        layout = dict(weights_offset=4096, weights_bytes=4096,
            rope_offset=8192, rope_bytes=256, programs_offset=12288,
            programs_bytes=4096, bytes=16384,
            tensors=[dict(name='host_record',offset=4096,bytes=4096,shape=[2048],dtype='BF16'),
                dict(name='rotary.cos_sin',offset=8192,bytes=256,shape=[8,8],dtype='F32')],
            programs=[dict(role='host_metadata',entry='not_executable',offset=12288,bytes=4096)])
        model = dict(layout=layout,payload=dict(file='image.bin',bytes=16384),
            configuration=dict(vocab_size=16,max_position_embeddings=8,
                num_hidden_layers=1,hidden_size=16,intermediate_size=32,
                num_attention_heads=2,num_key_value_heads=1,head_dim=8,rope_theta=10000),
            serving=dict(context=8,batch=1,kv_tokens=16,prefill_rows=8),
            catalog=dict(key=1,name='host metadata'),
            numerical=dict(backend='retained_reference',max_kv_splits=32),
            execution=dict(backend='triton',max_kv_splits=2))
        disk = root/'image.bin'
        learned = bytes(range(256))*16
        with disk.open('w+b') as stream:
            stream.write(native_image.transport_header(model).ljust(4096,b'\0'))
            stream.write(learned)
            stream.write(b'old opaque host metadata'.ljust(8192,b'\0'))
            old = native_descriptor.append_to_unpublished(stream,model)
        target = dict(model,execution=dict(backend='triton',max_kv_splits=8))
        source = root/'host-records.bin'
        source.write_bytes(b'\x7fELFHOST METADATA ONLY; NO GPU INSTRUCTIONS'.ljust(4096,b'\0'))
        receipt = dict(disk=str(disk),program_source=str(source),program_offset=0,
            program_bytes=4096,rewrite_from=8192)
        return old,target,receipt,learned

    def test_actual_writer_consumes_string_receipt_without_copying_weight_bank(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            old,target,receipt,learned=self.fixture(root)
            inode=(root/'image.bin').stat().st_ino
            with patch.object(rebind,'plan',return_value=(target,receipt)), \
                 patch.object(rebind,'rotary_rows',return_value=[b'R'*256]):
                result=rebind.replace(root,root,8)
            self.assertTrue(result['published'])
            self.assertEqual((root/'image.bin').stat().st_ino,inode)
            with (root/'image.bin').open('rb') as stream:
                published=json.loads((root/'image.json').read_text())
                native_descriptor.read_published(published,stream)
                stream.seek(4096)
                self.assertEqual(stream.read(4096),learned)
                stream.seek(12288)
                self.assertEqual(stream.read(4096),(root/'host-records.bin').read_bytes())
            self.assertEqual(published['numerical'],old['numerical'])
            self.assertEqual(len(list(root.glob('image*.bin'))),1)

    def test_failed_write_leaves_only_exact_interrupted_header_resumable(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            old,target,receipt,learned=self.fixture(root)
            with patch.object(rebind,'plan',return_value=(target,receipt)), \
                 patch.object(rebind,'rotary_rows',return_value=[b'R'*256]), \
                 patch.object(rebind,'copy_input',side_effect=OSError('injected host write failure')):
                with self.assertRaisesRegex(OSError,'injected'):
                    rebind.replace(root,root,8)
            with (root/'image.bin').open('r+b') as stream:
                self.assertEqual(stream.read(8),bytes(8))
                rebind.interrupted_header(old,stream)
                stream.seek(4096)
                self.assertEqual(stream.read(4096),learned)
                stream.seek(24)
                stream.write(b'X')
                with self.assertRaisesRegex(ValueError,'exact invalidated'):
                    rebind.interrupted_header(old,stream)
