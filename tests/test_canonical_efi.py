"""Only one bootable output is published; transient raw input is not retained."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from kernels.capture.image.disk import prepare

class CanonicalEfi(unittest.TestCase):
    def test_wrapping_reuse_and_kernel_replacement_keep_one_published_boot_disk(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'build';out.mkdir();images=root/'images';images.mkdir()
            kernel=root/'bzImage';kernel.write_bytes(b'MZkernel-one')
            payload=root/'payload';payload.write_bytes(b'original payload')
            calls=[]
            def wrap(kernel,output,image,*,metadata):
                calls.append(Path(image).read_bytes());Path(output).write_bytes(b'GPT-wrap'+calls[-1]);metadata.update(boot_format='uefi-gpt',payload_offset=8,payload_bytes=len(calls[-1]),firmware_disk_bytes=len(calls[-1])+8)
            with patch('kernels.capture.image.esp.prepare',wrap):
                disk=prepare(out,images,[(4,0x200000000,payload)],[],external_graphs=[],kernel=kernel)
                self.assertEqual(len(calls),1);self.assertEqual(disk.read_bytes()[:8],b'GPT-wrap')
                self.assertEqual(list(images.glob('.building-*')),[])
                self.assertEqual(list(images.glob('*.efi-building')),[])
                self.assertEqual(json.loads((out/'image.json').read_text())['payload_offset'],8)
                same=prepare(out,images,[(4,0x200000000,payload)],[],external_graphs=[],kernel=kernel)
                self.assertEqual(same,disk);self.assertEqual(len(calls),1)
                kernel.write_bytes(b'MZkernel-two-new-size')
                changed=prepare(out,images,[(4,0x200000000,payload)],[],external_graphs=[],kernel=kernel)
                self.assertNotEqual(changed,disk);self.assertEqual(len(calls),2)
                record=json.loads((out/'image.json').read_text());self.assertEqual(record['superseded'],[str(disk)])
                self.assertEqual((out/'image.raw').resolve(),changed)
                self.assertEqual(list(images.glob('.building-*')),[])
    def test_failed_wrapper_never_publishes_raw_or_retains_an_incomplete_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'build';out.mkdir();images=root/'images';images.mkdir()
            kernel=root/'bzImage';kernel.write_bytes(b'MZkernel');payload=root/'data';payload.write_bytes(b'data')
            def fail(kernel,output,image,*,metadata):Path(output).write_bytes(b'partial');raise RuntimeError('wrapper failure')
            with patch('kernels.capture.image.esp.prepare',fail),self.assertRaisesRegex(RuntimeError,'wrapper failure'):
                prepare(out,images,[(4,0x200000000,payload)],[],external_graphs=[],kernel=kernel)
            self.assertEqual(list(images.iterdir()),[]);self.assertFalse((out/'image.json').exists())
if __name__=='__main__':unittest.main()
