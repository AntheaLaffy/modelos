"""Expert tables occupy disjoint owner storage sized by the selected Image."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from models.flash.test_live import source

ABI_NAMES=('residency','entry','layer','object','backing','move_item',
           'placement_pair','copy','policy_pair','observation','policy_row','format')
FIELDS=(('residency','count','residency'),('selected','count',4),
        ('entries','count','entry'),('layers','layers','layer'),
        ('expert_ram','count','object'),('expert_backing','count','backing'),
        ('expert_spare','layers','backing'),('expert_keys','count',4),
        ('expert_targets','count',4),('expert_layers','count',4),
        ('expert_profile','count',4),('expert_offsets','count',8),
        ('gpu_layer_slots','layers',4),('placement_items','twice','move_item'),
        ('placement_pairs','layers','placement_pair'),('placement_copies','twice','copy'),
        ('priorities','count',8),('strata_candidates','count',4),
        ('strata_candidate_indices','count',4),('strata_victims','count',4),
        ('strata_order','count',4),('strata_pairs','count','policy_pair'),
        ('strata_chosen','count','policy_pair'),('observations','count','observation'),
        ('policy_rows','layers','policy_row'),('formats','layers','format'))

class Abi(c.Structure):
    _fields_=[(n,c.c_uint32) for n in ABI_NAMES]

class Workspace(c.Structure):
    _fields_=[('bytes',c.c_uint64),('count',c.c_uint32),('layer_count',c.c_uint32)]+[
        (n,c.c_uint64) for n,_,_ in FIELDS]

class ExpertStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        lib=Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib',
                        'models/flash/mod.rs','-Awarnings','-Cpanic=abort','-o',str(lib)],check=True)
        cls.lib=c.CDLL(str(lib));cls.call=cls.lib.mos_model_flash_expert_layout
        cls.call.argtypes=[c.c_void_p,c.c_uint64,c.c_uint64,c.POINTER(Abi),c.POINTER(Workspace)]
        cls.call.restype=c.c_int

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def data(self,layers,experts):
        data=bytearray(source())
        struct.pack_into('<QII',data,568,layers*experts*4,layers,experts)
        return c.create_string_buffer(bytes(data))

    def abi(self):return Abi(96,72,88,80,40,112,16,32,24,40,16,88)

    def test_two_images_charge_complete_nonoverlapping_tables_and_keep_owners(self):
        owners=[]
        for layers,experts,base in [(3,7,131),(48,512,4096)]:
            raw=self.data(layers,experts);a=self.abi();w=Workspace()
            self.assertEqual(self.call(raw,len(raw)-1,base,c.byref(a),c.byref(w)),0)
            self.assertEqual((w.count,w.layer_count),(layers*experts,layers))
            counts=dict(count=layers*experts,layers=layers,twice=2*layers)
            previous=base
            for name,n,stride in FIELDS:
                at=getattr(w,name)
                self.assertGreaterEqual(at,previous);self.assertEqual(at&7,0)
                previous=at+counts[n]*(stride if isinstance(stride,int) else getattr(a,stride))
            self.assertEqual(w.bytes,previous)
            # Write every complete range through the returned offsets. Canary
            # bytes around the allocation and alignment gaps must survive.
            owner=(c.c_ubyte*(w.bytes+16))();c.memset(owner,0xa5,c.sizeof(owner))
            wanted=bytearray(bytes(owner))
            for i,(name,n,stride) in enumerate(FIELDS):
                at=getattr(w,name);size=counts[n]*(stride if isinstance(stride,int) else getattr(a,stride))
                c.memset(c.addressof(owner)+at,i+1,size);wanted[at:at+size]=bytes([i+1])*size
            self.assertEqual(bytes(owner),bytes(wanted));owners.append((owner,bytes(owner)))
        self.assertEqual(bytes(owners[0][0]),owners[0][1])

    def test_bad_stride_shape_or_extent_never_publishes_partial_layout(self):
        raw=self.data(3,7)
        for change in ('stride-zero','stride-misaligned','base-overflow','count-overflow','foreign-live'):
            data=raw;a=self.abi();base=0
            if change=='stride-zero':a.entry=0
            elif change=='stride-misaligned':a.copy=7
            elif change=='base-overflow':base=(1<<64)-128
            elif change=='count-overflow':data=self.data(1<<16,1<<16)
            else:
                data=self.data(3,7);c.memset(data,0,8)
            out=Workspace();c.memset(c.byref(out),0xa5,c.sizeof(out));before=bytes(out)
            self.assertLess(self.call(data,len(data)-1,base,c.byref(a),c.byref(out)),0,change)
            self.assertEqual(bytes(out),before)
