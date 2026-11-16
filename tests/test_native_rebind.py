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
