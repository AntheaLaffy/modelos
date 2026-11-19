"""Address-bearing source calls emit only explicit scalar/constexpr words."""
import struct
import unittest
from models.qwen3_5.specializations import facts,pack_record,RECORD,OPS

class Specializations(unittest.TestCase):
    def test_causal_prefill_is_a_different_typed_factory_from_decode(self):
        from unittest.mock import patch
        for mask,tile,expected in [(0,16,'PagedAttention'),(1,64,'PrefillAttention')]:
            name='flashinfer::KernelTraits<(flashinfer::MaskMode)%d, %du, 1u, 4u, 16u, 16u>'%(mask,tile)
            raw=bytes(384);node=dict(name='BatchPrefillWithPagedKVCacheKernel',parameters=[dict(offset=0,size=384,hex=raw.hex())])
            with patch('models.qwen3_5.specializations.signature',return_value=name):
                op,constants=facts(node,None,[])
            self.assertEqual(op,expected);self.assertEqual(constants[:2],[256,256])
        self.assertEqual(OPS.index('PrefillAttention'),39)

    def test_gate_entry_shape_and_factory_are_retained_not_decode_constants(self):
        entries=[('cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8',16,16,0,'GateMatrix'),
                 ('cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8',128,8,1,'GateMatrix'),
                 ('cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8',2048,5,0,'GateTensor')]
        for name,rows,splits,factory,op in entries:
            raw=bytearray(440);struct.pack_into('<3I',raw,0,rows,96,5120)
            struct.pack_into('<I',raw,20,splits);struct.pack_into('<I',raw,32,splits)
            node=dict(name=name,parameters=[dict(offset=0,size=len(raw),hex=raw.hex())])
            self.assertEqual(facts(node,None,[]),(op,[96,5120,splits,splits,rows,factory]))
        self.assertEqual(OPS.index('GateTensor'),38)

    def test_materialization_facts_do_not_retain_runtime_pointers_or_strides(self):
        a=dict(H_QK=16,H_V=48,D=128,BT=16,BD=128,q_stride_d=1,k_stride_d=1,v_stride_d=1)
        records=[]
        for pointer,stride in ((0x123456780000,10240),(0x876543210000,16384)):
            a.update(q=dict(pointer=pointer),q_stride_t=stride,T=2048)
            node=dict(name='gdn_prefill_qkv_prepare_kernel',parameters=[dict(offset=0,size=96,hex=bytes(96).hex())])
            op,constants=facts(node,a,[]);records.append(pack_record(3,op,[128,64,1,128,1,1,0],constants))
        self.assertEqual(records[0],records[1]);self.assertEqual(op,'PrefillQkv');self.assertEqual(OPS.index(op),35)

    def test_prefill_norm_keeps_a_distinct_original_variant_from_decode(self):
        node=dict(name='_layer_norm_fwd_1pass_kernel',parameters=[dict(offset=0,size=88,hex=bytes(88).hex())])
        a=dict(BLOCK_N=128,ROWS_PER_BLOCK=1,eps=1e-6,N=128,Z_HEADS=1,
               HAS_BIAS=False,HAS_Z=True,Z_IS_3D=False,NORM_BEFORE_GATE=True,IS_RMS_NORM=True,QUANT=False)
        decode=facts(node,a,[])
        a.update(ROWS_PER_BLOCK=4,Z_IS_3D=True,Z_HEADS=48,stride_z_token=16384,stride_z_head=128,stride_z_row=0)
        prefill=facts(node,a,[])
        self.assertEqual((decode[0],decode[1][5]),('GatedNorm',26))
        self.assertEqual((prefill[0],prefill[1][5:]),('PrefillNorm',[30,16384,128,0]))
        self.assertNotEqual(OPS.index(decode[0]),OPS.index(prefill[0]))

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
