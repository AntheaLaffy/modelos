"""Address-bearing source calls emit only explicit scalar/constexpr words."""
import struct
import unittest
from models.qwen3_5.specializations import facts,pack_record,RECORD,OPS

class Specializations(unittest.TestCase):
    def test_source_quant_pointers_do_not_enter_compiled_facts(self):
        a=dict(BLOCK=8192,fp8_min=-448.,fp8_max=448.,REPEAT_SCALE=False,USE_PDL=True)
        result=[]
        for pointer in [0x123456789abcdef0,0xfedcba9876543210]:
            raw=struct.pack('<3Q',pointer,pointer+16,pointer+32)
            node=dict(name='_static_quant_fp8',parameters=[dict(offset=0,size=len(raw),hex=raw.hex())])
            op,constants=facts(node,a,[]);result.append(pack_record(3,op,[16,1,1,256,1,1,0],constants))
        self.assertEqual(result[0],result[1]);self.assertEqual(len(result[0]),72)
        record=RECORD.unpack(result[0]);self.assertEqual(record[:2],(OPS.index('Fp8Quant'),3));self.assertEqual(record[9],8192)
        with self.assertRaises(ValueError):pack_record(3,'Fp8Quant',[16,1,1,256,1,1,0],[1<<64])

if __name__=='__main__':unittest.main()
