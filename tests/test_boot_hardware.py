"""Typed hardware publication from unchanged original named parameters/PCI rows."""
import io
import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.program import DEFAULTS, emit, operations

class BootHardware(unittest.TestCase):
    def bundle(self, root, bdfs):
        (root / 'data.bin').write_bytes(b'')
        with gzip.open(root / 'instructions.jsonl.gz', 'wt') as stream:
            for bdf in bdfs:
                stream.write(json.dumps(['pci', 0xac, 4,
                    ['hex', struct.pack('<QQ', bdf, 7).hex()]]) + '\n')
        manifest=dict(version=2, parameters=DEFAULTS, rm_commit='original-fixture',
            catalog=dict(pci=dict(kind=11, explained=True, phase='pci')),
            counts=dict(pci=len(bdfs)), files=[dict(file=n, bytes=(root/n).stat().st_size)
                for n in ('data.bin','instructions.jsonl.gz')])
        (root/'program.json').write_text(json.dumps(manifest))
    def test_identity_is_one_typed_prefix_and_original_operations_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.bundle(root,[24,24]);output=root/'emitted.bin'
            report=emit(root,output);ops=list(operations(output))
            self.assertEqual(ops[0],(33,0,0,struct.pack('<7Q',1,0x10de,
                DEFAULTS['gpu_id'],24,DEFAULTS['bar0'],DEFAULTS['bar2'],DEFAULTS['vram_bytes'])))
            self.assertEqual(ops[1:],[(11,0xac,4,struct.pack('<QQ',24,7))]*2)
            self.assertEqual((report['operations'],report['explained'],report['unexplained']),(3,3,0))
            self.assertEqual(report['parameters'],DEFAULTS)
            self.assertEqual(report['bytes'],80+2*(24+16))
    def test_memory_and_file_outputs_preserve_every_named_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.bundle(root,[24,24])
            names=['program.json','instructions.jsonl.gz','data.bin']
            before={n:(root/n).read_bytes() for n in names}
            with io.BytesIO() as output:
                memory=emit(root,output)
                contents=output.getvalue()
            destination=root/'emitted.bin'
            file=emit(root,destination)
            self.assertEqual(contents,destination.read_bytes())
            self.assertEqual(memory,file)
            self.assertEqual(before,{n:(root/n).read_bytes() for n in names})
    def test_missing_mixed_or_out_of_domain_pci_identity_is_refused(self):
        for bdfs in ([],[24,25],[0x10000]):
            with self.subTest(bdfs=bdfs), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);self.bundle(root,bdfs)
                with self.assertRaisesRegex(ValueError,'PCI function'):
                    emit(root,root/'emitted.bin')
    def test_invalid_bar_identity_is_refused_before_emission(self):
        for bars in (dict(bar0=0),dict(bar2=7),dict(bar2=DEFAULTS['bar0'])):
            with self.subTest(bars=bars), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);self.bundle(root,[24]);output=root/'emitted.bin'
                with self.assertRaisesRegex(ValueError,'BAR'):emit(root,output,bars)
                self.assertFalse(output.exists())
if __name__=='__main__':unittest.main()
