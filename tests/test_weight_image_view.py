"""Borrow a model-data file extent; no weights/GPU instructions are fabricated."""
import io
from pathlib import Path
import tempfile
import unittest
from kernels.capture.image.native_image import HEADER, PAGE, input_view, copy_input


class WeightImageView(unittest.TestCase):
    def test_only_weights_are_streamed_from_existing_model_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'model-data';weights=b'opaque CPU range fixture'
            header=HEADER.pack(b'MOSNAT01',2,PAGE,PAGE+len(weights)+512,PAGE,len(weights),
                PAGE+len(weights),0,PAGE+len(weights),512,bytes(32),bytes(32),bytes(32),1,1,1,2,bytes(32))
            path.write_bytes(header+bytes(PAGE-len(header))+weights+bytes(512))
            manifest=dict(payload=dict(file='missing-weights.bin',bytes=len(weights),source_image=str(path)))
            selected,offset,count=input_view(root,manifest,weights=True)
            out=io.BytesIO();copy_input(selected,out,offset=offset,count=count)
            self.assertEqual(out.getvalue(),weights)
            self.assertEqual(offset,PAGE)
            with self.assertRaises(FileNotFoundError):input_view(root,manifest)
            manifest['payload']['bytes']+=1
            with self.assertRaisesRegex(ValueError,'extent'):input_view(root,manifest,weights=True)
            with self.assertRaisesRegex(ValueError,'Truncated'):copy_input(path,out,offset=path.stat().st_size,count=1)
            path.write_bytes(b'not a model header')
            with self.assertRaisesRegex(ValueError,'header'):input_view(root,manifest,weights=True)


if __name__=='__main__':unittest.main()
