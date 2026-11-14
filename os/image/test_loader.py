"""Rust Image loader lifetime checks with explicit host-only port fences."""
import ctypes as c
from pathlib import Path
import subprocess
import tempfile
import unittest

from serve.image.test_flash_descriptor import encode
from serve.image.test_flash_descriptor import DataSource,programs,tensors


class ObjectId(c.Structure):
    _fields_=[('namespace',c.c_uint64),('slot',c.c_uint32),('generation',c.c_uint32)]
class Resident(c.Structure):
    _fields_=[('object',ObjectId),('allocated',c.c_uint32),('tier',c.c_uint32)]
class Mapping(c.Structure):
    _fields_=[('lease',c.c_uint64),('ticket',c.c_uint64)]
class Extent(c.Structure):
    _fields_=[('logical',c.c_uint64),('physical',c.c_uint64),('bytes',c.c_uint64)]

U32=c.c_uint32;U64=c.c_uint64;V=c.c_void_p;I=c.c_int
FIND=c.CFUNCTYPE(I,c.POINTER(U32))
LOCATION=c.CFUNCTYPE(I,U32,c.POINTER(U64),c.POINTER(U64))
SOURCE=c.CFUNCTYPE(I,U32)
ACQUIRE=c.CFUNCTYPE(I,U32,c.POINTER(ObjectId),c.POINTER(U64))
ALLOCATE=c.CFUNCTYPE(I,U32,U64,U64,c.POINTER(ObjectId))
ADDRESS=c.CFUNCTYPE(V,ObjectId,U64)
FREE=c.CFUNCTYPE(I,ObjectId)
OBJECT_LOCATION=c.CFUNCTYPE(I,ObjectId,c.POINTER(U64),c.POINTER(U64),c.POINTER(U32))
NAME=c.CFUNCTYPE(V,U32)
VIEW=c.CFUNCTYPE(I,V,U64,c.POINTER(U64),c.POINTER(U64),c.POINTER(V),c.POINTER(U32))
OPEN=c.CFUNCTYPE(I,V,c.POINTER(V))
DISK_BYTES=c.CFUNCTYPE(U64,V)
CLOSE=c.CFUNCTYPE(None,V)
BIND=c.CFUNCTYPE(I,V,U32,V,U32)
START=c.CFUNCTYPE(I,V,c.POINTER(DataSource),V,U64,U32,c.POINTER(Resident),U32,c.POINTER(Mapping),U32)
POLL=c.CFUNCTYPE(I,V)


class Ports(c.Structure):
    _fields_=[('source_find',FIND),('source_location',LOCATION),
              ('restore_post',SOURCE),('restore_poll',SOURCE),('acquire',ACQUIRE),
              ('put',SOURCE),('release',SOURCE),('allocate',ALLOCATE),('address',ADDRESS),
              ('free',FREE),('object_location',OBJECT_LOCATION),('source_name',NAME),('source_view',VIEW),
              ('disk_open',OPEN),('disk_bytes',DISK_BYTES),('disk_close',CLOSE),
              ('bind_view',BIND),('unbind_view',SOURCE),('data_start',START),('data_poll',POLL),('data_retire',POLL),
              ('data_bytes',U64),('bank_stride',U32),('map_stride',U32),('source_index',U32),('scratch_slot',U32)]


def raw_image():
    return b'original'+encode(payload_bytes=8,name='image-protocol-fixture',context=8192,vocab=151936,
        programs=programs(),data=tensors(0x7000000000),controls=tensors(0x7100000000,1))


class HostPorts:
    """A RAM table and explicit simulated component fences, no GPU arithmetic."""
    def __init__(self,raw):
        self.objects={};self.next=1;self.events=[];self.failures=[];self.callbacks=[]
        self.raw_bytes=len(raw);self.raw=self.new(len(raw))
        c.memmove(c.addressof(self.objects[self.raw.slot][0]),raw,len(raw))
        self.resident=False;self.restore_ticks=0;self.programs_fenced=False
        self.borrows=0;self.bound=False;self.opened=False
        self.data_ticks=0;self.retire_ticks=0;self.bank_ids=[];self.metadata=0;self.fail_metadata_free=False
        self.name=c.create_string_buffer(b'vda')
        self.extent=Extent(0,0,100)
        def callback(typ,fn):
            def checked(*args):
                try:return fn(*args)
                except BaseException as error:
                    self.failures.append(repr(error))
                    if typ._restype_ is None or typ._restype_ is V:return None
                    return 0 if typ._restype_ is U64 else -5
            cb=typ(checked);self.callbacks.append(cb);return cb
        values=dict(source_find=(FIND,self.find),source_location=(LOCATION,self.location),
            restore_post=(SOURCE,self.restore_post),restore_poll=(SOURCE,self.restore_poll),
            acquire=(ACQUIRE,self.acquire),put=(SOURCE,self.put),release=(SOURCE,self.release),
            allocate=(ALLOCATE,self.allocate),address=(ADDRESS,self.address),free=(FREE,self.free),
            object_location=(OBJECT_LOCATION,self.object_location),source_name=(NAME,self.source_name),
            source_view=(VIEW,self.source_view),disk_open=(OPEN,self.open),disk_bytes=(DISK_BYTES,self.disk_bytes),
            disk_close=(CLOSE,self.close),bind_view=(BIND,self.bind),unbind_view=(SOURCE,self.unbind),
            data_start=(START,self.start),data_poll=(POLL,self.poll),data_retire=(POLL,self.retire))
        self.ports=Ports(**{name:callback(*value) for name,value in values.items()},
            data_bytes=64,bank_stride=c.sizeof(Resident),map_stride=c.sizeof(Mapping),source_index=1,scratch_slot=8)

    def new(self,n):
        slot=self.next;self.next+=1
        allocation=c.create_string_buffer(n+63)
        offset=(-c.addressof(allocation))&63
        buffer=(c.c_char*n).from_buffer(allocation,offset)
        c.memset(c.addressof(buffer),0xa5,n)
        self.objects[slot]=(buffer,n,0)
        return ObjectId(0xdeadbeef,slot,1)
    def key(self,oid):
        assert oid.namespace==0xdeadbeef and oid.generation==1 and oid.slot in self.objects
        return oid.slot
    def find(self,out):
        out[0]=7;self.events.append('find');return 0
    def location(self,slot,physical,n):
        assert slot==7
        if not self.resident:return -2
        physical[0]=c.addressof(self.objects[self.raw.slot][0]);n[0]=self.raw_bytes;return 0
    def restore_post(self,slot):
        assert slot==7;self.events.append('restore-post');return 0
    def restore_poll(self,slot):
        assert slot==7;self.restore_ticks+=1
        if self.restore_ticks==1:return 0
        self.resident=True;self.events.append('restore-fence');return 1
    def acquire(self,slot,out,n):
        assert slot==7 and self.resident
        out[0]=self.raw;n[0]=self.raw_bytes;self.borrows+=1;self.events.append('acquire');return 0
    def put(self,slot):
        assert slot==7 and self.borrows==1
        self.borrows=0;self.events.append('put');return 0
    def release(self,slot):
        assert slot==7 and not self.borrows
        self.events.append('release');return self.free(self.raw)
    def allocate(self,kind,n,alignment,out):
        assert kind==4 and n>0 and alignment==64
        out[0]=self.new(n);self.events.append('allocate');return 0
    def address(self,oid,n):
        slot=self.key(oid);buffer,size,_=self.objects[slot];assert n<=size
        return c.addressof(buffer)
    def free(self,oid):
        slot=self.key(oid)
        if slot==self.metadata and self.fail_metadata_free:
            self.fail_metadata_free=False;self.events.append('free-failed');return -5
        self.events.append('free:'+str(slot));del self.objects[slot];return 0
    def object_location(self,oid,physical,n,tier):
        buffer,size,where=self.objects[self.key(oid)]
        physical[0]=c.addressof(buffer);n[0]=size;tier[0]=where;return 0
    def source_name(self,slot):
        assert slot==7 and self.programs_fenced
        return c.addressof(self.name)
    def source_view(self,raw,n,capacity,logical,extents,count):
        assert raw==c.addressof(self.objects[self.raw.slot][0]) and n==self.raw_bytes
        self.events.append('source-view-own-image')
        capacity[0]=1000;logical[0]=100;extents[0]=c.addressof(self.extent);count[0]=1;return 0
    def open(self,name,out):
        assert self.programs_fenced and c.string_at(name)==b'vda' and not self.opened
        self.opened=True;self.events.append('open-experts');out[0]=0xabc;return 0
    def disk_bytes(self,disk):
        assert disk==0xabc and self.opened;return 1000
    def close(self,disk):
        assert disk==0xabc and not self.bound
        self.opened=False;self.events.append('close')
    def bind(self,disk,source,extents,count):
        assert disk==0xabc and source==1 and count==1 and self.opened
        self.bound=True;self.events.append('bind');return 0
    def unbind(self,source):
        assert source==1 and self.bound
        self.bound=False;self.events.append('unbind');return 0
    def start(self,data,source,raw,n,slot,banks,count,maps,map_count):
        assert self.bound and slot==8 and n==self.raw_bytes and count==1 and map_count==1
        src=source.contents
        assert src.raw_bytes==n and src.count==count and src.maps==map_count
        assert not banks[0].allocated and not maps[0].lease and not maps[0].ticket
        self.metadata=next(k for k,(buffer,size,tier) in self.objects.items() if c.addressof(buffer)==data)
        self.bank_ids=[self.new(src.banks[0].bytes)]
        banks[0].object=self.bank_ids[0];banks[0].allocated=1;banks[0].tier=0
        maps[0].lease=10;maps[0].ticket=20
        self.events.append('data-start');return 0
    def poll(self,data):
        self.data_ticks+=1
        if self.data_ticks==1:return 0
        self.events.append('data-fence');return 1
    def retire(self,data):
        self.retire_ticks+=1
        if self.retire_ticks==1:return 0
        for bank in self.bank_ids:self.free(bank)
        self.bank_ids=[];self.events.append('data-retired');return 1


class ImageLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();root=Path(cls.temp.name)
        subprocess.run(['rustc','--edition=2021','--crate-type=cdylib','os/image/tests/image_host.rs',
                        '-Cpanic=abort','-Copt-level=1','-o',str(root/'image.so')],check=True)
        cls.native=c.CDLL(str(root/'image.so'))
        cls.native.mos_image_activation_post.argtypes=[c.POINTER(Ports),c.POINTER(V)]
        cls.native.mos_image_activation_poll.argtypes=[V]
        cls.native.mos_image_activation_view.argtypes=[V,c.POINTER(V),c.POINTER(V),c.POINTER(U64)]
        cls.native.mos_image_activation_memory.argtypes=[V,c.POINTER(U64)]
        cls.native.mos_image_activation_retire.argtypes=[V]
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def post(self,host):
        image=V()
        self.assertEqual(self.native.mos_image_activation_post(c.byref(host.ports),c.byref(image)),0)
        self.assertTrue(image.value);return image
    def raw_ready(self,host,image):
        for _ in range(10):
            self.assertEqual(self.native.mos_image_activation_poll(image),0)
            data,raw,n=V(123),V(456),U64(999)
            rc=self.native.mos_image_activation_view(image,c.byref(data),c.byref(raw),c.byref(n))
            if rc==0:
                self.assertIsNone(data.value);self.assertEqual(n.value,host.raw_bytes)
                self.assertEqual(raw.value,c.addressof(host.objects[host.raw.slot][0]))
                self.assertNotIn('open-experts',host.events);return
            self.assertEqual((rc,data.value,raw.value,n.value),(-16,123,456,999))
        self.fail('raw source did not reach its explicit fence')

    def test_pending_restore_and_retirement_keep_exact_owners(self):
        self.assertEqual((c.sizeof(ObjectId),c.sizeof(Resident),c.sizeof(Ports)),(16,24,192))
        host=HostPorts(raw_image());image=self.post(host)
        self.assertEqual(self.native.mos_image_activation_poll(image),0)
        self.assertEqual(self.native.mos_image_activation_retire(image),-16)
        self.assertEqual(len(host.objects),2)
        self.raw_ready(host,image);host.programs_fenced=True
        for _ in range(10):
            rc=self.native.mos_image_activation_poll(image)
            if rc:break
        self.assertEqual(rc,1)
        data,raw,n=V(),V(),U64()
        self.assertEqual(self.native.mos_image_activation_view(image,c.byref(data),c.byref(raw),c.byref(n)),0)
        self.assertTrue(data.value)
        physical=(U64*2)(999,888)
        self.assertEqual(self.native.mos_image_activation_memory(image,physical),0)
        self.assertEqual(list(physical),[sum(value[1] for value in host.objects.values()),0])
        self.assertEqual(self.native.mos_image_activation_retire(image),0)
        data,raw,n=V(123),V(456),U64(999)
        self.assertEqual(self.native.mos_image_activation_view(image,c.byref(data),c.byref(raw),c.byref(n)),-16)
        self.assertEqual((data.value,raw.value,n.value),(123,456,999))
        host.fail_metadata_free=True
        self.assertEqual(self.native.mos_image_activation_retire(image),-5)
        self.assertEqual(host.borrows,1);self.assertNotIn('put',host.events)
        self.assertEqual(self.native.mos_image_activation_retire(image),1)
        self.assertEqual(host.objects,{})
        self.assertEqual((host.events.count('put'),host.events.count('release'),host.events.count('data-retired')),(1,1,1))
        self.assertFalse(host.failures,host.failures)

    def test_unused_source_is_not_evicted_by_cancelling_an_unstarted_image(self):
        host=HostPorts(raw_image());image=self.post(host)
        self.assertEqual(self.native.mos_image_activation_retire(image),1)
        self.assertEqual(list(host.objects),[host.raw.slot])
        self.assertNotIn('release',host.events)
        host.free(host.raw)
        self.assertFalse(host.failures,host.failures)

    def test_bad_directory_retains_raw_until_explicit_retirement(self):
        raw=bytearray(raw_image());raw[-32]=0
        host=HostPorts(bytes(raw));image=self.post(host)
        self.raw_ready(host,image);host.programs_fenced=True
        self.assertEqual(self.native.mos_image_activation_poll(image),-22)
        before=list(host.events)
        self.assertEqual(self.native.mos_image_activation_poll(image),-22)
        self.assertEqual(host.events,before)
        self.assertNotIn('open-experts',host.events);self.assertEqual(host.borrows,1)
        self.assertEqual(self.native.mos_image_activation_retire(image),1)
        self.assertEqual(host.objects,{})
        self.assertFalse(host.failures,host.failures)


if __name__=='__main__':
    unittest.main()
