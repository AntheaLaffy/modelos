# SPDX-License-Identifier: MIT
"""Original sparse CUDA argument layout; no CUDA imports or device work."""
import copy
import struct
import unittest
from pathlib import Path
from models.qwen3_5.quantization import tma_packet,tma_template


def node(columns=5120):
    fields=[(i,i*4,struct.pack('<I',v)) for i,v in enumerate((1,2048,columns,columns))]
    fields += [(i,16+(i-4)*8,struct.pack('<Q',v)) for i,v in enumerate((0x400000000,0x500000000,0x600000000,0x700000000),4)]
    fields += [(8,48,struct.pack('<I',0)),(9,128,struct.pack('<Q',0x400000000)+bytes(120))]
    return dict(parameters=[dict(index=i,offset=at,size=len(v),hex=v.hex()) for i,at,v in fields])


class TmaPacketTests(unittest.TestCase):
    def test_compiler_offsets_preserve_grid_constant_alignment(self):
        for k in (5120,17408):
            raw,shape,views=tma_packet(node(k))
            self.assertEqual((len(raw),sum(p['size'] for p in node(k)['parameters'])),(256,180))
            self.assertEqual(raw[52:128],bytes(76))
            self.assertEqual(shape,(1,2048,k,k,0))
            self.assertEqual(views[0],(0x400000000,2048*k*2))
            self.assertEqual(views[2][1],2048*k//2)
            self.assertEqual(views[3][1],2048*k//16)

    def test_concatenating_semantic_fields_loses_the_declared_abi(self):
        bad=node();bad['parameters'][-1]['offset']=52
        with self.assertRaisesRegex(ValueError,'compiler parameter layout'):tma_packet(bad)

    def test_descriptor_identity_and_unwitnessed_geometry_are_explicit(self):
        bad=copy.deepcopy(node());bad['parameters'][-1]['hex']=bytes(128).hex()
        with self.assertRaisesRegex(ValueError,'input argument differ'):tma_packet(bad)
        bad=node();bad['parameters'][1]['hex']=struct.pack('<I',128).hex()
        with self.assertRaisesRegex(ValueError,'witnessed shape/layout'):tma_packet(bad)

    def test_original_prototypes_clear_declared_addresses_and_preserve_descriptor_geometry(self):
        raw=Path('tests/fixtures/qwen35-tma-quantization.bin').read_bytes();count=struct.unpack_from('<I',raw,8)[0];at=12
        for _ in range(count):
            n=struct.unpack_from('<I',raw,at)[0];at+=4;source=raw[at:at+n];at+=n
            prototype=tma_template(source);self.assertEqual((prototype[:8],len(prototype)),(b'MOSTMQ01',320))
            self.assertEqual(prototype[64+136:],source[128+136:])
            self.assertEqual(prototype[64+52:64+128],bytes(76))
            for offset in (16,24,32,40,128):self.assertEqual(prototype[64+offset:64+offset+8],bytes(8))
            bad=bytearray(source);bad[128+128]^=1
            with self.assertRaisesRegex(ValueError,'descriptor/input identity'):tma_template(bad)

    def test_image_template_reader_keeps_both_original_shapes(self):
        from models.qwen3_5.image import template_inputs
        rows=template_inputs('tests/fixtures/qwen35-tma-quantization.bin',4)
        self.assertEqual([struct.unpack_from('<3I',r['frame'],16) for r in rows],[(2048,5120,5120),(2048,17408,17408)])
        self.assertTrue(all(r['kind']==4 and 'quantize_with_block_size_tma' in r['entry'] for r in rows))


if __name__=='__main__':unittest.main()
