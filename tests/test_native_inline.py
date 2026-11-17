"""Generic native-directory readonly RAW inputs, using inert host records."""
import copy
import struct
import tempfile
from pathlib import Path
import unittest
from tests import test_native_rebind
from kernels.capture.image import native_descriptor,native_image

class NativeInline(unittest.TestCase):
    def test_raw_view_keeps_bank_extent_and_adds_only_declared_directory_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            old,_,_,_=test_native_rebind.NativeRebindWriter().fixture(Path(temp));m=copy.deepcopy(old)
            row=m['layout']['tensors'][0];row['dtype']='RAW';payload=(b'\x00HOST\xffOPAQUE\x00'*400)[:row['bytes']]
            row['inline_bytes']=payload.hex();raw=native_descriptor.encode(m)
            at=native_descriptor.HEADER.size;record=native_descriptor.TENSOR.unpack_from(raw,at);inline=struct.unpack_from('<I',raw,at+36)[0]
            self.assertEqual(record[1],1);self.assertEqual(record[2:4],(row['offset'],row['bytes']))
            self.assertEqual(raw[inline:inline+row['bytes']],payload)
            base=copy.deepcopy(m);del base['layout']['tensors'][0]['inline_bytes']
            legacy=native_descriptor.encode(base);self.assertEqual(len(raw)-len(legacy),len(payload));self.assertEqual(inline,len(legacy))
            body=native_image.align(m['layout']['programs_offset']+m['layout']['programs_bytes']);base=dict(m,layout=dict(m['layout'],bytes=body))
            page,data,info=native_descriptor.publication(base,native_image.transport_header(base));self.assertEqual(data,raw)
            self.assertEqual(native_image.HEADER.unpack_from(page)[4:10],tuple(m['layout'][k] for k in ['weights_offset','weights_bytes','rope_offset','rope_bytes','programs_offset','programs_bytes']))
            self.assertEqual(info['image_bytes'],native_image.align(info['offset']+len(raw)))

    def test_arithmetic_or_truncated_inline_view_is_not_a_raw_metadata_input(self):
        with tempfile.TemporaryDirectory() as temp:
            m,_,_,_=test_native_rebind.NativeRebindWriter().fixture(Path(temp));m['layout']['tensors'][0]['inline_bytes']='00'*4096
            with self.assertRaises(ValueError):native_descriptor.encode(m)
            m['layout']['tensors'][0]['dtype']='RAW';m['layout']['tensors'][0]['inline_bytes']='00'
            with self.assertRaises(ValueError):native_descriptor.encode(m)

if __name__=='__main__':unittest.main()
