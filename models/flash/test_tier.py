"""The actual Rust Expert source retains each Image's immutable geometry."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from models.flash.tier import HEADER, FORMAT, INITIAL

class Format(c.Structure):
    _fields_=[(n,c.c_uint32) for n in ('n','ff','gu_type','down_type')]+[
        (n,c.c_uint64) for n in ('gu_row','down_row','up','down','tail','bytes','act','hidden')]+[
        ('hadamard',c.c_uint32),('reserved',c.c_uint32)]
class Initial(c.Structure):
    _fields_=[('flags',c.c_uint32),('ram_allocation',c.c_uint32),('gpu_allocation',c.c_uint32),('slot',c.c_int32)]+[
        (n,c.c_uint64) for n in ('ram_offset','gpu_offset','gpu_va','ram_gpu_va','last_used','bytes','cpu','epoch')]+[
        (n,c.c_uint32) for n in ('readers','moving','preferred','observed')]
class Image(c.Structure):
    _fields_=[('layers',c.c_uint32),('experts',c.c_uint32),('formats',c.POINTER(Format)),
              ('pcie',c.POINTER(c.c_uint32)),('initial',c.POINTER(Initial))]
class Source(c.Structure):
    _fields_=[('image',Image),('keys',c.c_void_p),('ple',c.c_void_p)]

def fixture(layers=3,experts=7,number=1):
    formats=FORMAT.pack(128,64,18,20,49,36,3136,6272,0,10880,256,128,0,0)*layers
    pcie=struct.pack('<'+'I'*layers,*([141]*layers))
    initial=INITIAL.pack(1,2,0,-1,0,0,0,0x100000,0,10880,0,0,0,0,0,0)*(layers*experts)
    initial_at=(64+len(formats)+len(pcie)+7)&~7;keys_at=initial_at+len(initial)
    keys=bytes([number])*48*layers
    return HEADER.pack(b'MOSEXPR1',1,64,keys_at+len(keys),layers,experts,64,64+len(formats),initial_at,keys_at,bytes([number])*16)+formats+pcie+bytes(initial_at-64-len(formats)-len(pcie))+initial+keys

class ExpertSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();lib=Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib','models/flash/mod.rs',
                        '-Awarnings','-Cpanic=abort','-o',str(lib)],check=True)
        cls.lib=c.CDLL(str(lib));cls.call=cls.lib.mos_model_flash_expert_source
        cls.call.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(Source)];cls.call.restype=c.c_int
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_two_images_borrow_their_own_complete_tables(self):
        self.assertEqual((c.sizeof(Format),c.sizeof(Initial),c.sizeof(Source)),(88,96,48))
        holders=[]
        for layers,experts,number in ((3,7,1),(2,11,2)):
            raw=c.create_string_buffer(fixture(layers,experts,number));s=Source()
            self.assertEqual(self.call(raw,len(raw)-1,c.byref(s)),0)
            self.assertEqual((s.image.layers,s.image.experts),(layers,experts))
            self.assertEqual(c.addressof(s.image.formats.contents),c.addressof(raw)+64)
            self.assertEqual([s.image.pcie[i] for i in range(layers)],[141]*layers)
            self.assertEqual(s.image.initial[layers*experts-1].slot,-1)
            self.assertEqual(c.string_at(s.keys,layers*48),bytes([number])*layers*48)
            self.assertEqual(c.string_at(s.ple,16),bytes([number])*16);holders.append((raw,s))
        self.assertEqual(c.string_at(holders[0][1].ple,16),bytes([1])*16)

    def test_host_binding_rejects_unsupported_or_overlapping_storage_without_publication(self):
        callback=c.CFUNCTYPE(c.c_uint64,c.c_uint32,c.c_uint32)
        bind=self.lib.mos_model_flash_expert_cpu_bind
        bind.argtypes=[c.POINTER(Source),c.c_void_p,c.c_uint64,callback]
        @callback
        def unsupported(kind,ff):return 0
        raw=c.create_string_buffer(fixture());s=Source()
        self.assertEqual(self.call(raw,len(raw)-1,c.byref(s)),0)
        out=c.create_string_buffer(c.sizeof(Format)*s.image.layers)
        c.memset(out,0xa5,c.sizeof(out));before=bytes(out);original=bytes(s)
        self.assertLess(bind(c.byref(s),out,c.sizeof(out),unsupported),0)
        self.assertEqual(bytes(s),original);self.assertEqual(bytes(out),before)
        @callback
        def supported(kind,ff):return 7424
        self.assertLess(bind(c.byref(s),s.image.formats,c.sizeof(out),supported),0)
        self.assertEqual(bytes(s),original)
        self.assertLess(bind(c.byref(s),out,c.sizeof(out)-1,supported),0)
        self.assertEqual(bytes(out),before);self.assertEqual(bytes(s),original)

    def test_bad_schema_extent_format_initial_or_key_preserves_output(self):
        original=fixture();h=HEADER.unpack_from(original);initial_at,keys_at=h[-3:-1]
        for at,fmt,value in [(8,'<I',0),(16,'<Q',len(original)+1),(24,'<I',0),
                             (28,'<I',0xffffffff),(40,'<I',initial_at+8),
                             (64+32,'<Q',1),(initial_at,'<I',0),
                             (initial_at+12,'<i',1),(initial_at+56,'<Q',1),
                             (keys_at,'<16s',bytes(16)),(48,'<16s',bytes(16))]:
            data=bytearray(original);struct.pack_into(fmt,data,at,value)
            raw=c.create_string_buffer(bytes(data));s=Source();c.memset(c.byref(s),0xa5,c.sizeof(s));before=bytes(s)
            self.assertLess(self.call(raw,len(data),c.byref(s)),0,at);self.assertEqual(bytes(s),before)
