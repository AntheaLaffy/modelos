"""Exact source graph fields and original workspace ownership, without CUDA."""
import copy,struct,unittest
from models.qwen3_5.fp8_graph import frame
from models.qwen3_5.fp8_matrix import HEADER,SITES

class FullGraphFrame(unittest.TestCase):
    def source(self):
        p=bytearray(736);m,n,k=16,16384,5120
        for at,value in [(0,0x10000),(8,0x20000),(16,0x30000),(48,0x30000),(72,0x40000),(80,0x50000),(376,0x100000),(392,0x101000),(400,0x101100)]:struct.pack_into('<Q',p,at,value)
        struct.pack_into('<3I',p,156,m,n,k)
        for at,stride in [(168,k),(176,k),(184,n),(192,n)]:struct.pack_into('<Q',p,at,stride)
        node=dict(parameters=[dict(offset=0,size=736,hex=p.hex())],grid=[1,256,3],block=[128,1,1],dynamic_shared=30720)
        reset=dict(memset=dict(value=0,height=1,destination=0x101000,span_bytes=3072,payload_bytes=3072,allocation=dict(status=0,base=0x100000,bytes=1<<20)))
        return node,reset,bytearray([1]*736)
    def test_exact_shape_grid_and_reset_survive_without_captured_operand_addresses(self):
        node,reset,mask=self.source();data=frame(node,reset,mask);h=HEADER.unpack_from(data);at=h[5]
        self.assertEqual(h[7:10],(16,16384,5120))
        self.assertEqual(h[10:13],(1,256,3))
        self.assertEqual(h[-3:],(3072,1<<20,4096))
        for offset,_ in SITES:self.assertEqual(data[at+offset:at+offset+8],bytes(8))
        self.assertEqual(struct.unpack_from('<3I',data,at+156),(16,16384,5120))
    def test_missing_live_operands_or_reset_owner_is_not_serialized(self):
        node,reset,mask=self.source();mask[72]=0
        with self.assertRaisesRegex(ValueError,'live field'):frame(node,reset,mask)
        node,reset,mask=self.source();reset['memset']['allocation']['bytes']=4096
        with self.assertRaises(ValueError):frame(node,reset,mask)
        node,reset,mask=self.source();reset['memset']['value']=1
        with self.assertRaisesRegex(ValueError,'reset'):frame(node,reset,mask)
if __name__=='__main__':unittest.main()
