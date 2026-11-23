"""CPU metadata/opaque byte fixtures only; no GPU instructions."""
import json
from pathlib import Path
import tempfile
import unittest

from kernels.capture.image.native_image import HEADER, PAGE
from kernels.capture.image.native_admission import reject_retired_programs
from tools.retire_native_tail import ROLES, retire


class RetireNativeTail(unittest.TestCase):
    def fixture(self, root):
        kept = dict(role='gemm', entry='original-entry', offset=PAGE, bytes=PAGE)
        removed = [dict(role=r, entry='unsplit', offset=(i+2)*PAGE, bytes=PAGE)
                   for i, r in enumerate(sorted(ROLES))]
        size = 6*PAGE
        layout = dict(bytes=size, programs_offset=PAGE, programs_bytes=size-PAGE,
                      tensors=[], programs=[kept, *removed])
        manifest = dict(layout=layout, payload=dict(file='image.bin', bytes=size))
        header = HEADER.pack(b'MOSNAT01', 2, PAGE, size, PAGE, 0, PAGE, 0,
                             PAGE, size-PAGE, bytes(32), bytes(32), bytes(32),
                             0, 5, 1, 32, bytes(32))
        payload = header + bytes((i % 251 for i in range(size-len(header))))
        (root/'image.bin').write_bytes(payload)
        (root/'image.json').write_text(json.dumps(manifest))
        return payload, manifest

    def test_retained_bytes_offsets_and_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before, original = self.fixture(root)
            # a0241823 retired the compiled model headers, so `emit_header` is
            # gone; its refusal of a manifest that still carries a retired
            # program is now reject_retired_programs', which a native build and
            # a run both call (tools/bench_identity.py).
            with self.assertRaisesRegex(ValueError, 'retired'):
                reject_retired_programs(original)
            evidence = root/'evidence'
            result = retire(root, evidence)
            after = (root/'image.bin').read_bytes()
            self.assertEqual(after[HEADER.size:], before[HEADER.size:2*PAGE])
            self.assertEqual((evidence/'retired-tail.bin').read_bytes(), before[2*PAGE:])
            manifest = json.loads((root/'image.json').read_text())
            self.assertEqual(manifest['layout']['programs'], original['layout']['programs'][:1])
            self.assertEqual(HEADER.unpack(after[:HEADER.size])[14], 1)
            self.assertEqual(result['status'], 'retired')
            with self.assertRaisesRegex(ValueError, 'exactly'):
                retire(root, root/'second-evidence')

    def test_non_suffix_is_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before, manifest = self.fixture(root)
            manifest['layout']['programs'][1]['offset'] = PAGE
            (root/'image.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'suffix'):
                retire(root, root/'evidence')
            self.assertEqual((root/'image.bin').read_bytes(), before)
            self.assertFalse((root/'evidence').exists())
