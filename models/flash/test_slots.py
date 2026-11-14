"""Actual Image slot admission, charged arrays and per-range projections."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from models.flash.test_live import source, Workspace


class Abi(c.Structure):
    _fields_=[(name,c.c_uint32) for name in ('version','commit','sequence','copy')]


class SlotWorkspace(c.Structure):
    _fields_=[(name,c.c_uint64) for name in
        ('bytes','banks','versions','commits','copies','counts','histories','sequences','ple_counts','ple_histories')]


def slots(count):
    return dict(count=count,port_va=0x40000000,port_bytes=count*8,ranges=[
        (0x10000000,4096,[0x10000000-k*0x100000 for k in range(1,count)]),
        (0x30000000,8192,[0x30000000+k*0x210000 for k in range(1,count)])])


class SlotBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();so=Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib','models/flash/mod.rs',
                        '-Awarnings','-Cpanic=abort','-o',str(so)],check=True)
        cls.lib=c.CDLL(str(so));cls.call=cls.lib.mos_model_flash_slots_layout
        cls.call.argtypes=[c.c_void_p,c.c_uint64,c.c_uint64,c.POINTER(Abi),c.POINTER(SlotWorkspace)]
        cls.live=cls.lib.mos_model_flash_live_layout
        cls.live.argtypes=[c.c_void_p,c.c_uint64,c.c_uint64,c.POINTER(Workspace)]
        cls.address=cls.lib.mos_model_flash_slot_address
        cls.address.argtypes=[c.c_void_p,c.c_uint32,c.c_uint64,c.POINTER(c.c_uint64)]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_two_images_charge_every_array_without_a_four_slot_limit(self):
        self.assertEqual(c.sizeof(SlotWorkspace),80)
        for count in (2,7):
            data=source(tokens=16,slots=slots(count));raw=c.create_string_buffer(data)
            live=Workspace();self.assertEqual(self.live(raw,len(data),131,c.byref(live)),0)
            out=SlotWorkspace();abi=Abi(80,32,20,32)
            self.assertEqual(self.call(raw,len(data),live.bytes,c.byref(abi),c.byref(out)),0)
            fields=('banks','versions','commits','copies','counts','histories','sequences','ple_counts','ple_histories')
            sizes=(2*count*4,count*80,count*32,2*(count-1)*32,count*4,count*8,count*20,count*4,count*8)
            end=live.bytes
            for name,size in zip(fields,sizes):
                at=getattr(out,name);self.assertEqual(at%8,0);self.assertGreaterEqual(at,end);end=at+size
            self.assertEqual(out.bytes,end)
            for base,size,targets in slots(count)['ranges']:
                for bank,target in enumerate([base,*targets]):
                    value=c.c_uint64(91)
                    self.assertEqual(self.address(raw,bank,base+123,c.byref(value)),0)
                    self.assertEqual(value.value,target+123)
            value=c.c_uint64(91)
            self.assertEqual(self.address(raw,1,0x12345,c.byref(value)),-2)
            self.assertEqual(value.value,91)

    def test_invalid_extents_aliases_port_capacity_and_overflow_preserve_outputs(self):
        for at,fmt,value in [(720,'<I',0),(724,'<I',0),(728,'<Q',1),(736,'<Q',(1<<64)-1),
                             (744,'<I',0),(748,'<I',1),(752,'<Q',4097),
                             (760,'<Q',0),(768,'<Q',0x10000000)]:
            data=bytearray(source(tokens=16,slots=slots(2)));struct.pack_into(fmt,data,at,value)
            raw=c.create_string_buffer(bytes(data));out=SlotWorkspace();abi=Abi(80,32,20,32)
            c.memset(c.byref(out),0xa5,c.sizeof(out));before=bytes(out)
            self.assertLess(self.call(raw,len(data),0,c.byref(abi),c.byref(out)),0,at)
            self.assertEqual(bytes(out),before)
        data=source(tokens=16,slots=slots(2));raw=c.create_string_buffer(data);out=SlotWorkspace()
        c.memset(c.byref(out),0xa5,c.sizeof(out));before=bytes(out)
        for abi,base in [(Abi(0,32,20,32),0),(Abi(80,31,20,32),0),(Abi(80,32,20,32),(1<<64)-1)]:
            self.assertLess(self.call(raw,len(data),base,c.byref(abi),c.byref(out)),0)
            self.assertEqual(bytes(out),before)
