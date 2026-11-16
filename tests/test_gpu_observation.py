"""CPU checks for the read-only debugger decoder, not GPU math or MMU proof."""
import struct
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock
from eval.observe_logits import gpu_bar0,Observation as GuestObservation
from tests.support.gpu_observation import top_values,translate


class Observation(unittest.TestCase):
    def test_equal_maxima_and_unequal_candidates_are_reported(self):
        data=struct.pack('<5f',-2,4,1,4,3)
        result=top_values(data,3,[1,3])
        self.assertEqual(result['top_two'],[dict(token=1,value=4),dict(token=3,value=4)])
        self.assertEqual(result['first_maximal'],1)
        self.assertEqual(result['sampled_token'],3)
        self.assertEqual(result['gap'],0)
        result=top_values(struct.pack('<3f',2,3,3.125),2,[1,2])
        self.assertEqual(result['gap'],.125)
        self.assertEqual(result['first_maximal'],2)

    def test_original_large_and_small_leaf_mapping_decode(self):
        va=0x1000000000
        words={}
        table=0x1000
        for depth,shift in enumerate((56,47,38,29)):
            slot=table+((va>>shift)&(1 if depth==0 else 511))*8
            child=0x2000+depth*4096
            words[slot]=child|4|0x10
            table=child
        pd0=table+((va>>21)&255)*16
        mapping=dict(va=va,bytes=2<<20,granule=2<<20,root_tier=0,root_address=0x1000)
        words[pd0]=0x800000|1;words[pd0+8]=0
        self.assertEqual(translate(va+8197,mapping,lambda tier,at:words[at]),(1,0x802005,2<<20))
        words[pd0]=0;words[pd0+8]=0x6000|4|0x10
        words[0x6000+2*8]=0x900000|1|4|8
        mapping['granule']=4096
        self.assertEqual(translate(va+8197,mapping,lambda tier,at:words[at]),(0,0x900005,4096))
        with self.assertRaises(ValueError):translate(va-1,mapping,lambda *_:self.fail('out-of-range read'))

    def test_actual_pci_gpu_resource_is_distinct_from_audio_and_bar1(self):
        gpu=dict(id=dict(vendor=0x10de),regions=[dict(bar=0,type='memory',address=0x80000000,size=0x4000000),
            dict(bar=1,type='memory',address=0x380000000000,size=32<<30)])
        audio=dict(id=dict(vendor=0x10de),regions=[dict(bar=0,type='memory',address=0x90000000,size=16384)])
        self.assertEqual(gpu_bar0([dict(devices=[gpu,audio])]),0x80000000)
        with self.assertRaises(ValueError):gpu_bar0([audio])

    def test_unavailable_debugger_is_a_record_not_a_request_gate(self):
        vm=SimpleNamespace(qmp=Mock(side_effect=OSError('debugger unavailable')))
        with tempfile.TemporaryDirectory() as temporary:
            called=False
            with GuestObservation(vm,Path(temporary),dict(boundary='host only'),100) as observation:
                called=True
            self.assertTrue(called)
            self.assertFalse(observation.receipt['observed'])
            self.assertIn('debugger unavailable',observation.receipt['error'])
            self.assertTrue((Path(temporary)/'logits-observation/result.json').exists())


if __name__=='__main__':unittest.main()
