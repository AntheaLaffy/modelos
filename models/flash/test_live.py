"""The live Image producer and actual Rust owner-workspace ABI."""
import ctypes as c
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from models.flash.live import encode, NAMES


class Role(c.Structure):
    _fields_ = [('va', c.c_uint64), ('bytes', c.c_uint64)]


class Plan(c.Structure):
    _fields_ = [('arrays', c.c_uint64*8), ('sizes', c.c_uint64*8)] + [
        (name, c.c_uint64) for name in ('staging', 'cache_base', 'cache_blob')] + [
        (name, c.c_uint32) for name in ('staging_cap', 'cap', 'pcie_mode', 'pcie_num')]


class Residency(c.Structure):
    _fields_=[(name,c.c_uint64) for name in ('va','bytes')]+[(name,c.c_uint32) for name in ('layers','experts')]


class Draft(c.Structure):
    _fields_=[('ports',Role*6)]+[(name,c.c_uint64) for name in ('context','window')]+[
        (name,c.c_uint32) for name in ('heads','max_rows','max_drafts','min_p_bits','hc','embedding')]


class Slots(c.Structure):
    _fields_=[('count',c.c_uint32),('ranges',c.c_uint32),('port_offset',c.c_uint64),('port_bytes',c.c_uint64),('rows',c.c_uint32),('reserved',c.c_uint32)]


class Live(c.Structure):
    _fields_ = [('magic', c.c_char*8), ('version', c.c_uint32), ('header', c.c_uint32),
               ('bytes', c.c_uint64), ('max_tokens', c.c_uint32), ('top_k', c.c_uint32),
               ('shape', c.c_uint64*9), ('plan', Plan), ('roles', Role*18), ('residency',Residency), ('draft',Draft),('slots',Slots)]


class Workspace(c.Structure):
    _fields_ = [('source', c.POINTER(Live))] + [
        (name, c.c_uint64) for name in ('window', 'positions', 'bytes', 'draft_tokens', 'draft_out')]


def draft_data(rows=3):
    names=('tokens','steps','positions','row','drafts','probabilities')
    sizes=(rows*4,rows*16,rows*(4*2+2)*4,rows*4,rows*4,rows*4)
    return dict(**{k:0x70000000+i*65536 for i,k in enumerate(names)},bytes=dict(zip(names,sizes)),
                context=8192,window=0x80000000,heads=4,max_rows=rows,max_drafts=rows-1,min_p=0.7,hc=4,embedding=2560)


def source(tokens=2, base=0x100000, draft=None, slots=None):
    shape = (24, 2, 256, 64, 4, 128, 4, 2048, 4)
    roles = {name: dict(va=base+i*65536, bytes=64) for i, name in enumerate(NAMES)}
    for name, size in [('tok', tokens*4), ('step', tokens*16), ('pos', tokens*30*4),
                       ('commit', (tokens+2)*4), ('ids', tokens*3*4), ('plan', 4096)]:
        roles[name]['bytes'] = size
    cap, staging = 7, 3
    sizes = (16, (cap+1)*4, cap*4, cap*4, cap*8, cap*8, (cap+1)*4, staging*8)
    at = roles['plan']['va']; arrays = []
    for size in sizes:
        arrays.append(at); at += size
    plan = (*arrays, base+0x200000, staging, cap, 2, base+0x300000, 4096, 141)
    return encode(roles, shape, tokens, plan,dict(va=base+0x400000,bytes=24*8*4,layers=24,experts=8),draft,slots)


class LiveBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        so = Path(cls.temp.name)/'flash.so'
        subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib',
                        'models/flash/mod.rs', '-Awarnings', '-Cpanic=abort', '-o', str(so)], check=True)
        cls.lib = c.CDLL(str(so))
        cls.call = cls.lib.mos_model_flash_live_layout
        cls.call.argtypes = [c.c_void_p, c.c_uint64, c.c_uint64, c.POINTER(Workspace)]
        cls.call.restype = c.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_two_images_keep_their_own_ports_and_charge_exact_windows(self):
        self.assertEqual(c.sizeof(Live), 752)
        self.assertEqual(c.sizeof(Workspace), 48)
        held = []
        for tokens, base in [(2, 0x100000), (9, 0x900000)]:
            raw = c.create_string_buffer(source(tokens, base)); out = Workspace()
            self.assertEqual(self.call(raw, 752, 131, c.byref(out)), 0)
            self.assertEqual(c.addressof(out.source.contents), c.addressof(raw))
            self.assertEqual((out.window, out.positions, out.bytes),
                             (136, (136+tokens*4+7)&~7, ((136+tokens*4+7)&~7)+tokens*8))
            self.assertEqual(out.source.contents.roles[0].va, base)
            self.assertEqual((out.source.contents.residency.va,out.source.contents.residency.bytes), (base+0x400000,24*8*4))
            self.assertEqual((out.source.contents.max_tokens, out.source.contents.top_k), (tokens, 3))
            held.append((raw, out))
        self.assertEqual(held[0][1].source.contents.roles[0].va, 0x100000)

    def test_draft_ports_and_buffers_follow_each_image(self):
        for rows in (3,9):
            raw=c.create_string_buffer(source(draft=draft_data(rows)));out=Workspace()
            self.assertEqual(self.call(raw,752,131,c.byref(out)),0)
            self.assertEqual(out.source.contents.draft.max_rows,rows)
            self.assertEqual((out.draft_out-out.draft_tokens,out.bytes-out.draft_out),(rows*4,rows*4))
        for at,fmt,value in [(696,'<I',0),(700,'<I',1),(704,'<I',0),(708,'<I',0x40000000),
                             (712,'<I',0),(584,'<Q',0),(688,'<Q',0)]:
            b=bytearray(source(draft=draft_data()));struct.pack_into(fmt,b,at,value)
            raw=c.create_string_buffer(bytes(b));out=Workspace();c.memset(c.byref(out),0xa5,c.sizeof(out));before=bytes(out)
            self.assertLess(self.call(raw,752,0,c.byref(out)),0)
            self.assertEqual(bytes(out),before)

    def test_invalid_geometry_bounds_and_overflow_preserve_output(self):
        # Mutate the actual wire fields, including plan arrays and role intervals.
        for at, fmt, value in [(8, '<I', 0), (16, '<Q', 751), (24, '<I', 0),
                               (28, '<I', 4), (104, '<Q', 0), (168, '<Q', 17),
                               (264, '<I', 3), (272, '<Q', (1 << 64)-4),
                               (280, '<Q', (1 << 64)-1), (288, '<Q', 0x100000), (560,'<Q',0),
                               (568,'<Q',24*8*4+4),(576,'<I',0),(580,'<I',2),(8,'<I',1)]:
            data = bytearray(source()); struct.pack_into(fmt, data, at, value)
            raw = c.create_string_buffer(bytes(data)); out = Workspace()
            c.memset(c.byref(out), 0xA5, c.sizeof(out)); before = bytes(out)
            self.assertLess(self.call(raw, 752, 0, c.byref(out)), 0, at)
            self.assertEqual(bytes(out), before)
        raw = c.create_string_buffer(source()); out = Workspace()
        c.memset(c.byref(out), 0xA5, c.sizeof(out)); before = bytes(out)
        for address, size, base in [(c.addressof(raw), 751, 0),
                                     (c.addressof(raw)+1, 752, 0),
                                     (c.addressof(raw), 752, (1 << 64)-1)]:
            self.assertLess(self.call(address, size, base, c.byref(out)), 0)
            self.assertEqual(bytes(out), before)
