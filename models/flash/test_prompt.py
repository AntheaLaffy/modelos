"""Real Flash encoder -> Rust catalogue ABI, without submitting device work."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from models.flash.prompt import encode, HEADER

class Source(c.Structure):
    _fields_=[('raw',c.c_void_p),('bytes',c.c_uint64),
        ('module',c.c_void_p),('entry',c.c_void_p),('mmq',c.c_void_p),('quantize',c.c_void_p)]+[
        (name,c.c_uint32) for name in ('modules','kernels','mmq_rows','quantize_rows','nv_module','nv_asm','chunk','flags')]
class Entry(c.Structure):
    _fields_=[('module',c.c_uint32),('reserved',c.c_uint32),('name',c.c_char_p)]

class Prompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        so=Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib','models/flash/mod.rs',
            '-Awarnings','-Cpanic=abort','-o',str(so)],check=True)
        cls.lib=c.CDLL(str(so))
        cls.lib.mos_model_flash_prompt_parse.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(Source)]
        cls.lib.mos_model_flash_prompt_entry.argtypes=[c.POINTER(Source),c.c_uint32,c.POINTER(Entry)]
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
    def data(self,chunk=128,extra=False):
        modules=[b'original-module-one',b'original-module-two']
        entries=[(0,'base'),(0xffffffff,None),(1,'mmq'),(1,'fixup'),(0,'quantize')]
        if extra:modules.append(b'original-module-three');entries.append((2,'other'))
        return encode(modules,entries,[(42,0,64,128,256,1,16384,0,2,3)],[(4,4)],
            nv_module=0,nv_asm=1,chunk=chunk,parallel=False)
    def test_two_catalogues_bind_their_own_counts_names_and_bytes(self):
        self.assertEqual(HEADER.size,80)
        self.assertEqual(c.sizeof(Source),80)
        self.assertEqual(c.sizeof(Entry),16)
        for chunk,extra in ((128,False),(2048,True)):
            data=self.data(chunk,extra);raw=c.create_string_buffer(data);out=Source()
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(out)),0)
            self.assertEqual((out.chunk,out.modules,out.kernels),(chunk,3 if extra else 2,6 if extra else 5))
            for index,name in ((0,b'base'),(1,None),(2,b'mmq')):
                entry=Entry()
                self.assertEqual(self.lib.mos_model_flash_prompt_entry(c.byref(out),index,c.byref(entry)),0)
                self.assertEqual(entry.name,name)
            for i in range(out.modules):
                offset,size=struct.unpack_from('<QQ',data,HEADER.size+i*16)
                self.assertEqual(c.string_at(out.raw+offset,size),data[offset:offset+size])
            entry=Entry();entry.reserved=91
            self.assertEqual(self.lib.mos_model_flash_prompt_entry(c.byref(out),out.kernels,c.byref(entry)),-22)
            self.assertEqual(entry.reserved,91)
    def test_bad_extents_roles_and_rows_preserve_output(self):
        data=self.data()
        header=HEADER.unpack_from(data)
        for at,value in ((8,2),(12,79),(24,0xffffffff),(28,0xffffffff),(40,0),
                (60,len(data)+8),(64,2),(76,2),(HEADER.size,0xffffffff),
                (header[9]+4,0xffffffff),(header[10]+32,1)):
            damaged=bytearray(data);struct.pack_into('<I',damaged,at,value)
            raw=c.create_string_buffer(bytes(damaged));out=Source();out.chunk=91
            self.assertEqual(self.lib.mos_model_flash_prompt_parse(raw,len(data),c.byref(out)),-22,(at,value))
            self.assertEqual(out.chunk,91)
        raw=c.create_string_buffer(data)
        out=Source();out.chunk=91
        self.assertEqual(self.lib.mos_model_flash_prompt_parse(c.addressof(raw)+1,len(data)-1,c.byref(out)),-22)
        self.assertEqual(out.chunk,91)
